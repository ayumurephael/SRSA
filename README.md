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

### 256 维双流与限时训练

`--system F --stream-width 256` 使用八个独立编码层。两条流各宽 256，时间和关系注意力均为八头（每头 32 维），每头两个 32 维软路由槽。联合表征宽 512，读出为八头（每头 64 维）。G1 门、两个诊断头和遮蔽重建均参与训练，共 29,509,059 个参数。省略宽度开关时，完整模型默认每流 512 维，训练参数共 117,868,227 个。评测与恢复按 checkpoint 保存的配置构建模型。

以下 Bash 数组把同一运行的语料、模型、日程与验证配置保存在一起。将环境变量设为实际路径和本次确定的数值：

```bash
train_args=(--dataset "$CORPUS" --output "$RUN" --system F --stream-width 256
  --steps "$STEPS" --warmup "$WARMUP" --interval "$SELECTION_INTERVAL"
  --recovery-interval "$RECOVERY_INTERVAL" --selection-windows "$SELECTION_WINDOWS"
  --global-batch "$GLOBAL_BATCH" --microbatch "$MICROBATCH" --eval-batch "$EVAL_BATCH")
torchrun --standalone --nproc-per-node=6 -m shifted_attention.train "${train_args[@]}" --defer-final-evaluation
# 在相同运行目录恢复，并执行完整独立校准与合成测试
torchrun --standalone --nproc-per-node=6 -m shifted_attention.train "${train_args[@]}" --resume
```

`--recovery-interval` 默认 0。启用后，额外间隔保存含优化器、逐 rank RNG 和消费游标的 `step-XXXXXX.pt` 并更新 `latest.pt`。这些快照的 `checkpoint_kind=recovery`，只在 `--interval` 的选模步或最终步计算选择统计并有资格更新 `best.pt`。使用 `--defer-final-evaluation` 时，`training-complete.json` 记录训练已达计划步数，`complete.json` 在完整独立校准和测试结束后生成。若要先恢复中断训练并继续延期评测，在第一条训练命令末尾加 `--resume`。

`--selection-windows` 默认使用整个既有选择半区。设置窗口数时，程序在同一半区按通道数、直接故障数、故障模式和机制族分层，按各层占比分配最大余数配额。每层按版本化窗口 ID 哈希挑选，再按 ID 排序，成员与训练种子无关。`selection-subset.json` 保存窗口清单、各层配额与 SHA-256；恢复时核对同一子集。选择子集的分数应单列报告，校准和测试仍分别覆盖原完整独立分区。

默认启用编码器与点解码器的激活重计算。实测显存允许时，可在首次启动的参数数组中加入 `--no-checkpoint-blocks` 或 `--no-checkpoint-decoder`；恢复使用同一配置。每次启动后的前五步以及之后的每 50 步记录 UTC 时间戳、当前更新耗时及跨恢复累计训练秒数。累计训练时间排除选择、校准与测试阶段。

`--balance-ranks` 启用同一优化器更新内的定容量 LPT 分配，默认关闭。利用通道数 (N) 和公开索引中的输入压缩字节数 (b) 估计行数 `T=clip((b-760)/(3N+0.65),128,2048)`，按 `(N+3)T(1+N/192+T/3072)` 从高到低分配给当前累计成本最低且有余位的 rank。相同成本按原窗口顺序，相同负载优先较小 rank。每个 rank 取得 `global_batch/world_size` 个窗口。每窗保留原始全局抽取位置，跨语料轮次按其实际轮次产生遮蔽。各 rank 对真正读到的窗口上报位置与索引，快照的 `consumed_indices` 按规范抽取顺序排列，`physical_slots` 记录同一顺序下每窗的 `rank × 每卡窗口数 + 卡内顺序`。完整消费审计同时验证这两份记录。恢复时使用相同的均衡设置。

## 测评

`srsa-evaluate` 严格加载 checkpoint，在干净输入上运行两个诊断头。TSB-AD 面板、TimeRCD 论文协议及按事件根因排名的命令和数据要求见 [评测说明](BENCHMARKS.md)。
