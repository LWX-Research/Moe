# LWX-MoCE-IR

`LWX-MoCE-IR` 是一个基于 PyTorch Lightning 的图像恢复训练/测试工程。  
当前默认流程围绕 `CDD11` 数据集，入口脚本为 `main.sh`（后台运行）和 `main.py`（训练后自动测试）。

## 1. 项目结构

- `main.sh`：一键启动脚本，自动尝试激活 `conda` 环境并后台训练。
- `main.py`：训练 + 验证 + 测试的一体化入口。
- `train.py`：Lightning 训练模块（损失、优化器、调度器、指标日志）。
- `test.py`：测试与指标计算（PSNR / SSIM / LPIPS）。
- `data/dataset_utils.py`：`CDD11` 数据读取逻辑。

## 2. 环境准备

建议使用 `Python 3.10+` 和可用 CUDA 环境。

```bash
conda create -n moceir python=3.10 -y
conda activate moceir

pip install torch torchvision
pip install lightning numpy opencv-python pillow tqdm scikit-image torchmetrics matplotlib
pip install einops fvcore tensorboard wandb
```

如果你有固定的 CUDA 版本，请按官方 PyTorch 安装方式替换 `torch/torchvision` 安装命令。

## 3. 数据集组织（CDD11）

默认 `--data_dir` 指向 `dataset/cdd11` 根目录，推荐结构如下：

```text
dataset/cdd11/
├── train/
│   ├── clear/gt/*.png      # 或 clear/*.png
│   └── cvc_degradation/*.png
├── val/                    # 也兼容 valid/
│   ├── clear/gt/*.png
│   └── cvc_degradation/*.png
└── test/
    ├── clear/gt/*.png
    └── cvc_degradation/*.png
```

注意事项：

- 退化图与清晰图按**同名文件**进行配对。
- `trainset` 形如 `CDD11_all`，下划线后缀会被解析为子集（如 `all/single/double/triple` 或具体退化目录名）。

## 4. 一键运行（main.sh）

在项目根目录执行：

```bash
bash main.sh
```

`main.sh` 默认会：

1. 尝试执行 `conda activate moceir`。
2. 用 `nohup` 后台启动训练：
   - 模型：`MoCE_IR_S`
   - `epochs=120`
   - `batch_size=16`
   - `lr=2e-4`
   - `loss_type=fft`
   - `patch_size=128`
   - `num_gpus=2`
   - `benchmarks=cdd11`
3. 日志写入 `main_nohup.out`。

查看日志：

```bash
tail -f main_nohup.out
```

## 5. 手动启动（可改参数）

如果你想前台运行或自定义参数，可直接执行：

```bash
python main.py \
  --model MoCE_IR_S \
  --epochs 120 \
  --batch_size 16 \
  --lr 2e-4 \
  --de_type any_name \
  --trainset CDD11_all \
  --loss_type fft \
  --patch_size 128 \
  --balance_loss_weight 0.01 \
  --fft_loss_weight 0.1 \
  --num_workers 8 \
  --accum_grad 1 \
  --benchmarks cdd11 \
  --data_dir /path/to/dataset/cdd11 \
  --val_every_n_epochs 20 \
  --num_gpus 2 \
  --find_unused_parameters \
  --save_results
```

## 6. 输出结果

每次运行会在 `result/<timestamp>/` 下生成：

- `checkpoints/`：最佳和最后模型。
- `logs/`：TensorBoard/WandB 日志。
- `png/<benchmark>/`：测试保存图像（启用 `--save_results` 时）。

## 7. 常用续训/微调

从已有实验继续训练：

```bash
python main.py ... --resume_from <timestamp_or_id>
```

从已有实验进行微调：

```bash
python main.py ... --fine_tune_from <timestamp_or_id>
```

## 8. 备注

- 默认测试函数支持：`cdd11`, `lolv1`, `gopro`, `derain`, `dehaze`, `denoise_15`, `denoise_25`, `denoise_50`。
- 训练和测试逻辑均在 `main.py` 串联，训练结束后会自动执行测试阶段。
