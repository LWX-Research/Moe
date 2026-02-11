from typing import List  # 导入类型注解中的 List（当前文件中暂未使用）

import os  # 导入操作系统相关工具，用于路径拼接等
import pathlib  # 导入 pathlib，用于跨平台路径与目录创建
import numpy as np  # 导入 numpy（当前文件中暂未使用）
import torch  # 导入 PyTorch 主包，用于指标计算

from tqdm import tqdm  # 导入进度条工具 tqdm（当前文件中暂未使用）
from datetime import datetime  # 导入 datetime，用于生成时间戳

import torch.nn as nn  # 导入 PyTorch 神经网络模块
import torch.optim as optim  # 导入 PyTorch 优化器模块
import lightning.pytorch as pl  # 导入 PyTorch Lightning 主模块
from torch.utils.data import DataLoader  # 导入数据加载器
from lightning.pytorch.callbacks import ModelCheckpoint  # 导入模型保存回调
from lightning.pytorch.loggers import WandbLogger,TensorBoardLogger  # 导入 WandB 与 TensorBoard 日志器

from net.moce_ir import MoCEIR  # 导入模型主体 MoCEIR

from options import train_options  # 导入训练参数解析函数
from utils.schedulers import LinearWarmupCosineAnnealingLR  # 导入预热+余弦退火学习率调度器
from data.dataset_utils import CDD11  # 导入训练数据集 (仅保留 CDD11)
from utils.loss_utils import FFTLoss  # 导入频域辅助损失
from utils.pytorch_ssim import ssim as torch_ssim  # 训练阶段验证用 SSIM



class PLTrainModel(pl.LightningModule):  # 定义 Lightning 训练模块
    def __init__(self, opt):  # 构造函数，接收训练参数
        super().__init__()  # 调用父类初始化
        
        self.opt = opt  # 保存配置对象
        self.balance_loss_weight = opt.balance_loss_weight  # 保存平衡损失权重

        self.net = MoCEIR(  # 初始化 MoCEIR 网络
            dim=opt.dim,  # 特征维度
            num_blocks=opt.num_blocks,  # 各层编码块数量
            num_dec_blocks=opt.num_dec_blocks,  # 各层解码块数量
            levels=len(opt.num_blocks),  # 网络层级数
            heads=opt.heads,  # 注意力头数
            num_refinement_blocks=opt.num_refinement_blocks,  # 细化模块块数
            topk=opt.topk,  # 路由/选择的 top-k
            num_experts=opt.num_exp_blocks,  # 专家块数量
            rank=opt.latent_dim,  # 低秩维度
            with_complexity=opt.with_complexity,  # 是否启用复杂度相关机制
            depth_type=opt.depth_type,  # 深度类型设置
            stage_depth=opt.stage_depth,  # 每个 stage 的深度设置
            rank_type=opt.rank_type,  # rank 类型设置
            complexity_scale=opt.complexity_scale,)  # 复杂度缩放系数
        
             
        if opt.loss_type == "fft":  # 若选择 fft 复合损失
            self.loss_fn = nn.L1Loss()  # 主损失为 L1 损失
            self.aux_fn = FFTLoss(loss_weight=self.opt.fft_loss_weight)  # 额外频域损失
        else:  # 否则
            self.loss_fn = nn.L1Loss()  # 仅使用 L1 损失
    
    def forward(self,x):  # 前向接口（推理时调用）
        return self.net(x)  # 调用底层网络
    
    def training_step(self, batch, batch_idx):  # 定义单步训练逻辑
        ([clean_name, de_id], degrad_patch, clean_patch) = batch  # 解包 batch：名称/退化类型、退化图块、干净图块
        restored = self.net(degrad_patch, de_id)  # 网络输出复原结果
        balance_loss = self.net.total_loss  # 读取网络内部平衡损失

        if self.opt.loss_type == "fft":  # 若启用 fft 复合损失
            loss = self.loss_fn(restored,clean_patch)  # 计算像素域 L1 损失
            aux_loss = self.aux_fn(restored,clean_patch)  # 计算频域辅助损失
            loss += aux_loss  # 将辅助损失累加到总损失
        else:  # 若未启用 fft
            loss = self.loss_fn(restored,clean_patch)  # 仅计算 L1 损失
            
        loss += self.balance_loss_weight * balance_loss  # 加入平衡损失项
        self.log("Train_Loss", loss, sync_dist=True)  # 记录训练总损失（多卡同步）
        self.log("Balance", balance_loss, sync_dist=True)  # 记录平衡损失（多卡同步）
        lr = self.trainer.optimizers[0].param_groups[0]["lr"]  # 从优化器读取当前学习率
        self.log("LR Schedule", lr, sync_dist=True)  # 记录学习率（多卡同步）

        return loss  # 返回当前 step 的损失给 Lightning
        
    def validation_step(self, batch, batch_idx):
        ([clean_name, de_id], degrad_patch, clean_patch) = batch
        restored = self.net(degrad_patch, de_id)

        if self.opt.loss_type == "fft":
            loss = self.loss_fn(restored, clean_patch)
            aux_loss = self.aux_fn(restored, clean_patch)
            loss += aux_loss
        else:
            loss = self.loss_fn(restored, clean_patch)
        
        balance_loss = self.net.total_loss
        loss += self.balance_loss_weight * balance_loss

        # Validation metrics
        restored_clamped = torch.clamp(restored, 0, 1)
        clean_clamped = torch.clamp(clean_patch, 0, 1)
        mse = torch.mean((restored_clamped - clean_clamped) ** 2, dim=(1, 2, 3))
        psnr = (10.0 * torch.log10(1.0 / torch.clamp(mse, min=1e-10))).mean()
        ssim = torch_ssim(restored_clamped, clean_clamped)

        self.log('Val_Loss', loss, sync_dist=True, prog_bar=True)
        self.log('Val_Balance', balance_loss, sync_dist=True)
        self.log('Val_PSNR', psnr, sync_dist=True, prog_bar=True)
        self.log('Val_SSIM', ssim, sync_dist=True, prog_bar=True)

        return loss
    
    def lr_scheduler_step(self,scheduler,metric):  # 自定义调度器步进接口
        scheduler.step()  # 每个 epoch/step 调用一次调度器更新
    
    def configure_optimizers(self):  # 配置优化器与学习率调度器
        optimizer = optim.AdamW(self.parameters(), lr=self.opt.lr)  # 使用命令行 --lr 作为 AdamW 初始学习率
        scheduler = LinearWarmupCosineAnnealingLR(optimizer=optimizer,warmup_epochs=15,max_epochs=150)  # 默认调度策略
        
        if self.opt.fine_tune_from:  # 若为微调模式
            scheduler = LinearWarmupCosineAnnealingLR(optimizer=optimizer,warmup_epochs=1,max_epochs=self.opt.epochs)      # 微调时缩短预热并按总 epoch 设置
        return [optimizer],[scheduler]  # 按 Lightning 约定返回列表
                        


def main(opt):  # 训练主函数
    print("Options")  # 打印参数标题
    print(opt)  # 打印完整参数
    
    # DDP 下多个进程各自调用 datetime.now() 可能得到不同时间戳，
    # 导致创建多套 logs/ 和 checkpoints/ 目录。
    # 解决：rank 0 生成时间戳并写入环境变量，其他 rank 读取同一个值。
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if local_rank == 0:
        time_stamp = datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
        os.environ["TRAIN_TIMESTAMP"] = time_stamp
    else:
        time_stamp = os.environ.get("TRAIN_TIMESTAMP", datetime.now().strftime('%Y_%m_%d_%H_%M_%S'))
        
    log_dir = os.path.join("logs/", time_stamp)  # 构造日志目录路径
    checkpoint_path = os.path.join(opt.ckpt_dir, time_stamp)  # 构造当前实验的 checkpoint 输出目录
    
    if local_rank == 0:  # 只在主进程创建目录
        pathlib.Path(log_dir).mkdir(parents=True, exist_ok=True)
        pathlib.Path(checkpoint_path).mkdir(parents=True, exist_ok=True)
    
    if opt.wblogger:  # 若启用 WandB 日志
        name = opt.model + "_" + time_stamp  # 组合实验名称
        logger  = WandbLogger(name=name, save_dir=log_dir, config=opt)  # 初始化 WandB 日志器
        
    else:  # 否则
        logger = TensorBoardLogger(save_dir=log_dir)  # 使用 TensorBoard 日志器

    # Create model  # 创建模型
    if opt.fine_tune_from:  # 若指定从已有 checkpoint 微调
        model = PLTrainModel.load_from_checkpoint(  # 从 checkpoint 加载模型权重
            os.path.join(opt.ckpt_dir, opt.fine_tune_from, "last.ckpt"), opt=opt)  # 指向目标目录中的 last.ckpt
    else:  # 否则
        model = PLTrainModel(opt)  # 从头初始化模型

    print(model)  # 打印模型结构
    
    # Create datasets and dataloaders  # 创建数据集与数据加载器 (仅支持 CDD11_all)
    _, subset = opt.trainset.split("_") if "_" in opt.trainset else (None, "all")
    train_data = CDD11(opt, split="train", subset="all")
    trainloader = DataLoader(train_data, batch_size=opt.batch_size, shuffle=True, num_workers=opt.num_workers, pin_memory=True)

    val_data = CDD11(opt, split="valid", subset="all")
    valloader = DataLoader(val_data, batch_size=1, shuffle=False, num_workers=opt.num_workers, pin_memory=True)

    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_path,
        filename='{epoch}-{Val_Loss:.4f}',
        save_top_k=5,
        monitor='Val_Loss',
        mode='min',
        save_last=True,
    )

    log_every_n_steps = max(1, min(50, len(trainloader)))  # 小数据集时避免 log 间隔大于 batch 数

    # Create trainer  # 创建 Lightning Trainer
    trainer_kwargs = dict(
        max_epochs=opt.epochs,  # 训练总轮数
        accelerator="gpu",  # 使用 GPU 加速
        devices=opt.num_gpus,  # 使用 GPU 数量
        logger=logger,  # 配置日志器
        callbacks=[checkpoint_callback],  # 注册 checkpoint 回调
        accumulate_grad_batches=opt.accum_grad,  # 梯度累积步数
        log_every_n_steps=log_every_n_steps,  # 记录日志步长
        deterministic=False,  # 关闭确定性模式以提速
        precision=opt.precision,  # 训练精度：32 / 16-mixed
        check_val_every_n_epoch=opt.val_every_n_epochs,
    )
    if opt.num_gpus > 1:
        trainer_kwargs["strategy"] = "ddp_find_unused_parameters_true" if opt.find_unused_parameters else "ddp"
    trainer = pl.Trainer(**trainer_kwargs)
    
    # Optionally resume from a checkpoint  # 可选：从中断点继续训练
    if opt.resume_from:  # 若指定恢复训练目录
        checkpoint_path = os.path.join(opt.ckpt_dir, opt.resume_from, "last.ckpt")  # 读取该目录的 last.ckpt
    else:  # 否则
        checkpoint_path = None  # 不使用恢复点

    # Train model  # 开始训练
    trainer.fit(  # 调用 Lightning 训练入口
        model=model,  # 指定模型
        train_dataloaders=trainloader,  # 指定训练数据加载器
        ckpt_path=checkpoint_path  # 指定用于恢复的 checkpoint 路径
    )
    


if __name__ == '__main__':  # 脚本直接运行时执行
    train_opt = train_options()  # 解析训练参数
    main(train_opt)  # 启动训练主流程
