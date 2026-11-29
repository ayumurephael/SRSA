# SRSA · Soft-Routed Spatiotemporal Attention

SRSA 对多变量观测窗口同时输出逐点异常分数和逐通道根因排名。每个通道先在自己的时间轴上建立表征，再按窗口内容构造两个带权邻居组合。每个查询块在「组合 × 源块时间」上读取证据。模型是离线、双向的，允许同时预测多个根因。仓库包含训练、断点恢复、合成验证、真实基准推理和有数值参照的单元测试。

## 模型

| 配置 | 主模型 F |
|---|---|
| 分块和编码 | 非重叠的 8 行，尾部补齐。输入包含标准化值、实测位、真实行位与物理时钟位置编码 |
| 主干 | 8 个独立双流块，每个时间流及关系流各 512 维。时间、关系与读出均为 8 头 |
| 软路由 | 每头 2 槽，各自 64 维路由投影。在异通道共同可见的块上计算可学习逆温度的 log-mean-exp；在每个源时刻对可见邻居重新归一化 |
| 跨时间读取 | 对所有槽与可见源块联合归一化。有符号的相对位置偏置在 ±8 块处截断；读取范围覆盖整窗。每头逐坐标门在输出投影前作用 |
| 根因输出 | 每通道用 4 个共享种子沿时间做 PMA，再压缩、跨通道自注意力，生成独立 logit |
| 异常输出 | 展开至逐点 1024 维，2 个种子沿实测通道做 PMA，再压缩并映射成逐点 logit |
| 参数 | 训练模型 117,868,227。移除训练专用重建头及 mask 向量后 115,767,490 |

计算细节可在 [模型与读出](shifted_attention/model.py)、[分块路由与反向](shifted_attention/srsa.py) 和 [直接计算的数值参照](tests/test_srsa_operator.py) 中定位。关系值可携带上一层的关系状态，路由及时间匹配只从时间流产生。单通道输入的关系流严格为零。

## 安装与模型接口

在 Python 3.10+ 环境安装与设备匹配的 PyTorch，再运行以下命令。六卡训练使用 Linux、CUDA 和 NCCL。

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

```python
import torch
from shifted_attention import SRSA

net = SRSA().eval()
x = torch.randn(1, 97, 4)                     # 已按参考段归一化；轴为 B,T,N
observed = torch.isfinite(x)
time = torch.arange(97, dtype=torch.float64)[None, :]
channel_valid = torch.ones(1, 4, dtype=torch.bool)
with torch.inference_mode():
    out = net(x, observed, time, channel_valid)
    point_score = torch.where(out["anomaly_valid"], out["anomaly_logits"].sigmoid(), 0)
    root_score = torch.where(out["root_valid"], out["root_logits"].sigmoid(), 0)
```

变长批次可传入形状为 `[B,T]` 的 `row_valid` 标记填充。测评时按候选集与根因真值的可用性筛选排名。模型的输入只含观测和有效性信息。

## 训练与恢复

语料根目录包含已发布的 `train/`、`validation/`、`test/`。各分区的 `_SUCCESS`、`audit.json`、清单及分片必须来自同一发行版。训练端校验发行信息并利用索引按窗口读取；首读索引的目录需可写。数据契约和生成工具见 [Data-Generator](https://github.com/ayumurephael/Data-Generator) 与 [数据读取器](shifted_attention/data.py)。本轮使用 168 万窗的 `round1-1680k-v1`，每种宽度 240,000 个训练窗。

```bash
python -m shifted_attention.train --print-plan
torchrun --standalone --nproc-per-node=6 -m shifted_attention.train \
  --dataset /path/to/corpus --output /path/to/run --system F \
  --steps 30000 --warmup 3000 --seed 17 --global-batch 24 \
  --microbatch 1 --eval-batch 1 --interval 2000
```

每卡每次 1 窗，累计 4 次梯度，六卡每次更新共 24 窗。30,000 次更新计划使用 720,000 个窗口。干净视图计算根因 BCE 和逐点异常 BCE；共享参数的另一视图在每个通道独立以 0.15 的概率遮整块，必要时均匀恢复一块，仅在被遮且原来实测的标量上计算 MSE。每项按此次全局更新的有效元素数分别归一化，三个系数均为 1。空分母的项贡献零。两个视图共享相同的原始窗口。

AdamW 的峰值学习率为 `3e-4`，3,000 步线性预热后余弦退火至 `3e-5`，betas 为 (0.9, 0.95)，权重衰减 0.05，梯度全局范数裁剪为 1。默认每 2,000 步用选择集评价，原子保存 `step-XXXXXX.pt`，同时更新 `latest.pt` 及符合选模标准的 `best.pt`。用相同训练命令追加 `--resume` 从本输出目录最新完整检查点恢复。程序核对配置、语料、日程和分布式设置。完成计划后使用选中的 checkpoint 在独立校准与测试分区上评价。`run.json`、`parameter-ledger.json`、`performance.json` 和 `complete.json` 分别记录计划、参数、资源与最终结果。

`--system` 可选择 F（完整 SRSA）、B（同宽错位对照）、A（关闭重建）、H192/H512（错位历史对照）以及 Kmerge（合并两槽轨迹）。精确分块可由 `--channel-chunk`、`--source-chunk`、`--time-chunk` 和 `--patch-chunk` 调整。数据集成测试使用 `SSTER_INTEGRATION_DATA` 指向生成器的测试规模发行版。采用已发布 TimeRCD 权重的可选测试读取 `AUTHOR_BASELINE_ASSETS`。

## 测评

`srsa-evaluate` 严格加载 checkpoint，在干净输入上运行两个诊断头。TSB-AD 面板、TimeRCD 论文协议及按事件根因排名的命令和数据要求见 [评测说明](BENCHMARKS.md)。
