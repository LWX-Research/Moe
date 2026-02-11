import os
import pathlib
import warnings
from datetime import datetime
import torch
from torch.utils.data import DataLoader
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger, TensorBoardLogger

warnings.filterwarnings(
    "ignore",
    message=r"You are using `torch\.load` with `weights_only=False`.*",
    category=FutureWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"You are using `torch\.load` with `weights_only=False`.*",
    category=UserWarning,
)

# 导入现有模块
from options import train_options
from train import PLTrainModel
from test import PLTestModel, run_cdd11, run_lolv1, run_gopro, run_derain, run_dehaze, run_denoise_15, run_denoise_25, run_denoise_50
from data.dataset_utils import CDD11

def main(opt):
    # ========== Phase 1: Training Setup ==========
    print("========== Start Phase 1: Training ==========")
    
    # DDP 时间戳同步逻辑（保持与 train.py 一致）
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if local_rank == 0:
        time_stamp = datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
        os.environ["TRAIN_TIMESTAMP"] = time_stamp
    else:
        time_stamp = os.environ.get("TRAIN_TIMESTAMP", datetime.now().strftime('%Y_%m_%d_%H_%M_%S'))
        
    run_dir = os.path.join("result", time_stamp)
    log_dir = os.path.join(run_dir, "logs")
    checkpoint_path = os.path.join(run_dir, "checkpoints")
    png_dir = os.path.join(run_dir, "png")
    # 让测试阶段复用同一次运行的目录
    opt.output_path = png_dir
    opt.checkpoint_id = time_stamp
    
    if local_rank == 0:
        pathlib.Path(log_dir).mkdir(parents=True, exist_ok=True)
        pathlib.Path(checkpoint_path).mkdir(parents=True, exist_ok=True)
        pathlib.Path(png_dir).mkdir(parents=True, exist_ok=True)
    
    if opt.wblogger:
        name = opt.model + "_" + time_stamp
        logger = WandbLogger(name=name, save_dir=log_dir, config=opt)
    else:
        logger = TensorBoardLogger(save_dir=log_dir)

    # Model
    if opt.fine_tune_from:
        fine_tune_ckpt = os.path.join("result", opt.fine_tune_from, "checkpoints", "last.ckpt")
        if not os.path.exists(fine_tune_ckpt):
            fine_tune_ckpt = os.path.join(opt.ckpt_dir, opt.fine_tune_from, "last.ckpt")
        model = PLTrainModel.load_from_checkpoint(fine_tune_ckpt, opt=opt)
    else:
        model = PLTrainModel(opt)

    # Dataloaders
    train_data = CDD11(opt, split="train", subset="all")
    trainloader = DataLoader(train_data, batch_size=opt.batch_size, shuffle=True, num_workers=opt.num_workers, pin_memory=True)

    val_data = CDD11(opt, split="val", subset="all")
    valloader = DataLoader(val_data, batch_size=1, shuffle=False, num_workers=opt.num_workers, pin_memory=True)

    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_path,
        filename='{epoch}-{Val_Loss:.4f}',
        save_top_k=5,
        monitor='Val_Loss',
        mode='min',
        save_last=True,
    )

    log_every_n_steps = max(1, min(50, len(trainloader)))

    # Trainer
    trainer_kwargs = dict(
        max_epochs=opt.epochs,
        accelerator="gpu",
        devices=opt.num_gpus,
        logger=logger,
        callbacks=[checkpoint_callback],
        accumulate_grad_batches=opt.accum_grad,
        log_every_n_steps=log_every_n_steps,
        deterministic=False,
        precision=opt.precision,
        check_val_every_n_epoch=opt.val_every_n_epochs,
    )
    if opt.num_gpus > 1:
        trainer_kwargs["strategy"] = "ddp_find_unused_parameters_true" if opt.find_unused_parameters else "ddp"
    trainer = pl.Trainer(**trainer_kwargs)
    
    resume_checkpoint = None
    if opt.resume_from:
        resume_checkpoint = os.path.join("result", opt.resume_from, "checkpoints", "last.ckpt")
        if not os.path.exists(resume_checkpoint):
            resume_checkpoint = os.path.join(opt.ckpt_dir, opt.resume_from, "last.ckpt")

    # Start Training
    trainer.fit(
        model=model,
        train_dataloaders=trainloader,
        val_dataloaders=valloader,
        ckpt_path=resume_checkpoint
    )

    # ========== Phase 2: Testing ==========
    # 只在主进程进行测试
    if local_rank == 0:
        print("\n========== Start Phase 2: Testing ==========")
        best_model_path = checkpoint_callback.best_model_path
        if not best_model_path or not os.path.exists(best_model_path):
            print("Warning: Best model path not found, falling back to last.ckpt")
            best_model_path = os.path.join(checkpoint_path, "last.ckpt")
        
        if not os.path.exists(best_model_path):
            print(f"Error: No checkpoint found to test at {best_model_path}")
            return

        print(f"Loading best model from: {best_model_path}")
        
        # Load test model
        # 注意：此处使用 PLTestModel 以匹配 test.py 的逻辑
        test_net = PLTestModel.load_from_checkpoint(best_model_path, opt=opt).cuda()
        test_net.eval()

        if opt.benchmarks:
            for de in opt.benchmarks:
                print(f"--------> Testing on {de} benchmark.")
                
                # 提取 subset 名称，逻辑与 test.py 保持一致
                _, subset = opt.trainset.split("_", maxsplit=1) if "_" in opt.trainset else (None, "all")
                dataset = CDD11(opt, split="test", subset=subset)
                
                test_func_name = f"run_{de}"
                if test_func_name in globals():
                    globals()[test_func_name](opt, test_net, dataset)
                else:
                    print(f"Warning: Test function {test_func_name} not found.")
        else:
            print("No benchmarks specified for testing phase.")

if __name__ == '__main__':
    opt = train_options()
    main(opt)
