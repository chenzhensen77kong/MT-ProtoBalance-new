# MT-ProtoBalance 中文指南

[返回项目首页](../README.md)

本项目用于胎心率信号的逐点正常、加速和减速分割，包含 MT-ProtoBalance、全监督、Mean Teacher 及八种近期方法的一维适配代码。它是研究实现，不是可直接用于临床诊断的系统。

## 安装与训练

```bash
conda env create -f environment.yml
conda activate mt-protobalance
python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu130
python train_lcu_mean_teacher_protobalance.py --data-root data/LCU_DB-66 --labeled-fraction 0.20 --seed 200 --no-full-checkpoint
```

以上 PyTorch 命令面向与实验环境兼容的 NVIDIA/CUDA 系统。完整训练建议使用 GPU；模型约2.08亿参数。其他设备需自行选择适配的 PyTorch 构建。

数据目录包含 train/val/test 三套 `*_sigs` 和 `*_labels` 文件夹，信号和标签同名。每个 `.npy` 为4800点；信号按 bpm 存储，代码内除以255，不要重复归一化。标签0/1/2分别为正常/加速/减速，旧标签-1映射到2。同一记录的所有片段必须属于同一数据划分。

公开的 LCU 来源及私有队列说明见[数据指南](DATA.md)。本包不提供原始数据转换或原始记录划分清单；使用不同划分不能期待精确复现论文数值。

## 加入额外无标签数据

```bash
python train_lcu_mean_teacher_protobalance.py --data-root data/GMU_DB-84 --output-dir trained_model/GMU-extra --extra-unlabeled-dir data/extra_unlabeled --external-sampling-fraction 0.50 --no-full-checkpoint
```

对 JNU、SMU 同样使用各自训练/验证/测试集。额外目录只放预处理后的4800点无标签信号，不放测试数据。原始 `.fetal` 报告不能直接输入该训练命令。

## 测试

```bash
python evaluate.py --data-root data/LCU_DB-66 --checkpoint trained_model/LCU_DB-66-mt-protobalance/model_LCU_mt_protobalance_teacher_best.pt --output results/lcu.json --trusted-checkpoint
python -m unittest discover -s tests -v
```

`--trusted-checkpoint` 仅适用于自己生成或确认可信的模型文件，不能对不可信下载开启。测试脚本不训练、不调参；单元测试仅使用合成数据。

模型权重、临床信号、标签、私有路径清单均不在仓库中。代码核心与论文工程分开整理，未发布内部投稿核对资料。更多边界见[复现说明](REPRODUCIBILITY.md)。
