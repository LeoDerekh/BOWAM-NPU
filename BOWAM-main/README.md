# BOWAM 在 MEGC2019 上的复现说明

本仓库提供 BOWAM 在 MEGC2019 数据集上的可运行复现配置，当前代码默认面向昇腾 NPU 服务器运行。

## 结果概览

论文表 1 中 MEGC2019 的结果为：

| 数据集 | UF1 | UAR |
| --- | ---: | ---: |
| MEGC2019 | 0.9090 | 0.9103 |

由于环境和随机因素影响，当前昇腾环境和可用数据下，完整结果为：

| 数据集 | 准确率 | UF1 | UAR |
| --- | ---: | ---: | ---: |
| MEGC2019 | 402/442 = 90.95% | 0.8982 | 0.9032 |

## 数据集准备

将数据集解压到一个目录中，例如命名为 `ME_DATA`。

`ME_DATA` 目录中应包含 CSV 文件引用到的图像帧和光流图像，例如：

```text
ME_DATA/
  casme2/
  samm/
  smic/
  optical_flow/
    cde/
      apex/
      4_frames/
```

复现 MEGC2019 需要以下两个表格文件：

| 文件 | 用途 |
| --- | --- |
| `cde_apex_optical_flow.csv` | MEGC2019 主 LOSO 样本 |
| `cde_4_frames_optical_flow.csv` | 训练阶段过采样使用的额外样本 |

表格中的图像路径是相对路径，因此运行时需要将 `--data_root` 设置为解压后的 `ME_DATA` 目录。

当前使用的 MEGC2019 表格统计如下：

| 文件 | 样本数 | 受试者数 | 类别 0 | 类别 1 | 类别 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cde_apex_optical_flow.csv` | 442 | 68 | 251 | 109 | 82 |
| `cde_4_frames_optical_flow.csv` | 1758 | 68 | 999 | 435 | 324 |

## 昇腾环境配置

推荐使用 Python 3.10，并先确认服务器已安装和驱动匹配的 CANN、固件和驱动。每次进入环境后，需要加载 CANN 环境变量：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

创建环境：

```bash
conda create -n bowam_npu python=3.10 -y
conda activate bowam_npu
```

安装 PyTorch 和 `torch_npu` 时，二者版本必须和服务器上的 CANN 版本匹配。一般流程如下：

```bash
pip install /path/to/torch-2.4.0-对应版本-cp310-对应架构.whl
pip install /path/to/torch_npu-2.4.0.post2-cp310-对应架构.whl
pip install torchvision==0.19.0 --no-deps
```

如果使用的 CANN 或 PyTorch 版本不同，请按昇腾官方 PyTorch 安装页选择对应的 PyTorch 和 `torch_npu` wheel。安装后可用下面的命令检查 NPU 是否可用：

```bash
python -c "import torch, torch_npu; print(torch.npu.is_available()); print(torch.randn(2, 2).to('npu:0').sum())"
```

安装其余依赖：

```bash
pip install timm pandas scikit-learn seaborn tqdm PyWavelets
pip install numpy==1.26.4 opencv-python-headless==4.10.0.84
```

如果下载预训练权重较慢或无法连接，可以设置镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

## 训练命令

运行 MEGC2019 LOSO 训练：

```bash
python -u train.py \
  --device_backend npu \
  --device_ids 0 \
  --dataset cde \
  --model convnext_tiny \
  --pretrained imagenet \
  --epochs 100 \
  --batch_size 32 \
  --n_workers 8 \
  --amp true \
  --data_root /path/to/ME_DATA \
  --data_apex_frame_path /path/to/cde_apex_optical_flow.csv \
  --data_n_frames_path /path/to/cde_4_frames_optical_flow.csv
```

如果需要在没有 NPU 的机器上做语法或数据流程检查，可以临时使用 `--device_backend cpu`。

## 复现配置

当前最接近论文的完整结果使用以下配置：

```text
模型：convnext_tiny
预训练：ImageNet
训练轮数：100
批大小：32
优化器：AdamW
学习率：1e-4
权重衰减：1e-4
学习率策略：exponential
随机种子：42
验证阶段随机旋转：开启
```

结果为：

```text
准确率：402/442 (90.95%)
UF1: 0.8982
UAR: 0.9032
```

论文正文中描述的光流输入为：

```text
Fbidir = Farneback(Iapex, Ionset) + Farneback(Iapex, Ioffset)
```

当前 CSV 指向的是已经预计算好的光流图像。如果需要严格复现论文表 1，建议确认这些光流图是否与论文中 BOFM 的预处理方式完全一致。

## 其他实验观察

在当前数据和代码下，以下尝试没有超过完整主实验结果：

| 设置 | 观察 |
| --- | --- |
| 关闭验证阶段随机旋转 | 完整趋势没有提升 |
| 使用 ImageNet 均值和标准差归一化 | 抽样实验中没有明显提升 |
| 手动生成 Farneback 双向光流可视化图 | 抽样趋势不符合论文结果 |

如果要继续缩小与论文结果的差距，最值得优先确认的是论文表 1 所使用的原始光流预处理流程。
