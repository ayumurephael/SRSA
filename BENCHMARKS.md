# 真实数据评测

每份结果记录权重哈希、输入文件哈希、评分协议和指标代码版本。每个协议、读出方式和 checkpoint 使用独立输出目录。

## TSB-AD-M 六尺度 Softplus

SRSA-256 的正式异常检测入口使用第 16,000 步的冻结权重。在 TSB-AD-M Eva 清单的 180 条序列上，按文件等权计算的平均 VUS-PR 为 **47.3132%**。TSB-AD 提交包含九项逐文件指标。模型对整条记录作离线判读，输入为 `[时间点, 通道]` 观测矩阵。[榜单提交](https://github.com/TheDatumOrg/TSB-AD/pull/93) · [固定权重](https://huggingface.co/ayumurephael/SRSA-256-step16000/resolve/ae5837d89e66a0e1d1acc34e2209f7302ab606cf/srsa-256-step16000.pt)

```bash
python -m pip install -e '.[benchmarks]'
srsa-evaluate prepare --data benchmarks --assets tsad metrics
srsa-evaluate tsb --split M --readout six-scale-softplus --data benchmarks --output results/16k/tsb-m-softplus --device cuda
```

1. **建立六条输入序列。** 令 `d ∈ {1, 2, 4, 8, 16, 32}`。以记录起点为锚，每个通道在非重叠块 `[a,b)` 内取均值，其中 `a = kd`、`b = min(a+d,T)`。以 float64 累加，转换回 float32 输入网络。最后一块按其实际长度平均，块中心的原始行坐标为 `(a+b−1)/2`。
2. **在各分辨率独立标准化。** 每个视图以 2,048 个压缩时间点为窗口，步长 512。短视图整段计为一窗，末窗与视图末尾对齐。每窗每通道的中心为中位数，尺度在 IQR ≥ 0.001 时取 `max(0.001, IQR/1.349)`，其余取 1。标准化后截断到 `[−30,30]`。窗口位置编码使用从零开始的压缩样本序号。
3. **对齐并融合。** 在同一视图内，逐点平均覆盖该压缩点的所有有效窗口 logit。将这些均值从真实块中心线性插值至原始整数行号，首尾区间延用最近中心的数值。设插值后的序列为 $z_d(t)$，使用 $s(t)=\frac{1}{6}\sum_d\log(1+\exp(z_d(t)))$，数值实现采用 `numpy.logaddexp(0, z_d)`。结果是连续的异常强度，取值可以大于 1。
4. **评分。** 官方加载方式逐行删除含缺测值的行，最后一列 `Label` 留给指标函数。原样保留官方清单中的重复观测记录，先计算每文件的指标，再对 180 个文件求算术均值。各文件 .npz 中的 `score`、`source_rows`、`valid_windows` 分别是分数、对应原始行号和原始分辨率的有效窗口覆盖次数。指标使用官方代码及第一通道所得的周期参数。[固定测评代码](https://github.com/TheDatumOrg/TSB-AD/tree/303dffbfc11612995b17b06633f8c9d0ea0e38e5)

独立推理使用 `srsa-evaluate detect --input observations.npy --output scores.npy`。如原始观测存在缺测，各块和各窗按通道的有限观测计算统计量。完全缺测的原始行输出 0。离线权重路径可由 `TSB_AD_SRSA_WEIGHTS` 指定。公开文件的 SHA-256 为 `7349e86b9149233ec79e866035c85e32c636153a00181fe5634f934fb174f7aa`。CUDA 计算能力 8.0 及以上使用 BF16 矩阵乘法和 FP32 残差，CPU 使用 FP32。推理源码和跨尺度对齐测试分别位于[六尺度读出](shifted_attention/evaluation/softplus.py)和[数值对照](tests/test_softplus.py)。

## 单尺度复现与 TimeRCD 论文协议

历史单尺度检测使用前缀估计每个通道的中位数与 IQR，将重叠位置的窗口 logit 取平均后计算 sigmoid。TSB-AD 对完整记录评分。复现原 16k 多变量榜单提交时使用 2,048/512，仓库原评测器的默认窗宽/步长为 2,048/1,024。TimeRCD 表 1 包含 700 条单变量及 68 条多变量序列，按其文件名指定的参考前缀切出后缀评分。该协议使用 5,000/2,500 以及作者默认的 fast 指标网格。[TimeRCD 固定源码](https://github.com/thu-sail-lab/Time-RCD/tree/768bb4e2b019280bd47eb116ef976ca1b8360b0f)

```bash
srsa-evaluate tsb --split M --readout single-scale --checkpoint srsa-256-step16000.pt --width 2048 --stride 512 --data benchmarks --output results/16k/tsb-m-single
srsa-evaluate timercd --checkpoint srsa-256-step16000.pt --data benchmarks --output results/16k/timercd
```

## 根因定位

```bash
srsa-evaluate prepare --data benchmarks --assets msds msds-services
srsa-evaluate rca --checkpoint /path/to/step-030000.pt --data benchmarks \
  --ledger benchmarks/rca/msds.json --output results/30k/msds
srsa-evaluate rca --checkpoint /path/to/step-030000.pt --data benchmarks \
  --ledger benchmarks/rca/msds-direct-service-logs.json --output results/30k/msds-services
```

每个事件在登记表冻结的候选通道内排名。默认使用给定事件区间，窗宽 512、步幅 128，候选得分取各子窗有效概率的最大值。多个直接目标可同时命中。结果包括逐事件证据、Hit@1、MRR、AP、Recall@k、AC@k 等指标。另传 `--threshold` 时按固定源校准阈值生成告警，报告告警匹配后的指标。MSDS 度量代理和直接注入服务使用各自的候选单位与真值。

SWaT 或 WADI.A2 需要本地授权数据与同发行版的目标事件表。安装 `.[industrial]` 后用 `srsa-evaluate industrial --spec release-spec.json --data benchmarks` 导入，再对输出的 ledger 运行相同的 `rca` 命令。spec 固定候选 ID 到源文件列的映射、攻击与正常记录位置、标签编码、时间字段、时区及事件 JSON。事件登记包含起止时间、直接目标、覆盖状态和上游证据。具体字段与校验见 [导入器](shifted_attention/evaluation/adapters.py) 和 [按事件评分](shifted_attention/evaluation/rca.py)。

本库的基准命令可复用已有的准备目录。项目平台上冻结的额外面板沿用平台原有评分脚本，通过 `Predictor.window`、`Predictor.root` 或模型的干净前向读取 SRSA 输出。训练权重及评测数据另行存放。
