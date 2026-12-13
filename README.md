# STEP：一个带交叉复核探针与二阶算子学习的最小 RSI 闭环

课程作业《深度学习》期末大作业的实验代码。配套报告见 `docs/report.md`。

**一句话**：把"训练配方"写成一段可执行的程序，让闭环自己去改这段程序，改完用裁判打分，
只保留真正变好的改动；同时用一个程序碰不到的复核通道，定期检查"分数还反不反映能力"。

## 结果速览

七个配置 × 3/2 个种子 × 100 轮，共 1620 次评估查询，裁判指纹前后一致。

![三条自我改进曲线](results/fig_main.png)

| 配置 | 最终分数（3 种子均值） | 到 0.90 所需的评估次数 |
|---|---|---|
| 随机搜索 | 0.944 ± 0.004 | 9.7 |
| 爬山 | 0.945 ± 0.012 | **6.0** |
| STEP（完整闭环） | 0.928 ± 0.015 | 17.0 |
| STEP 去掉显著性阈值 | **0.955 ± 0.015** | — |

四个机制里三个没留下可测痕迹（其中两个是负收益），唯一稳赚的是那个不改分数、
只负责问一句"你确定吗"的复核探针。裁判被放开一个口子的那三次运行，
闭环都在 17–24 轮把自评顶到 1.000，然后用剩下 80 轮证明它再也学不到东西——
**作弊的后果不是数字变大，是梯度消失**。完整分析见 `docs/report.md`。

## 它到底在改什么

被优化的对象叫 **harness program**（`rsi/harness.py`），是 18 个离散基因组成的训练配方（其中 3 个在合法 DSL 里被焊死）：

| 层 | 基因 | 取值 |
|---|---|---|
| 表示 | `feat` | raw / std / std_poly2 / std_rff |
| 容量 | `depth`, `width`, `act` | 1–2 层；16/32/64；relu/tanh/gelu |
| 优化 | `opt`, `lr`, `sched`, `batch`, `epochs` | sgd/adam；0.003–0.1；const/cosine；32–128；80–200 |
| 正则与损失 | `loss`, `wd`, `dropout` | ce/ls/focal/sce；0/1e-4/1e-3；0/0.05/0.15 |
| 数据与课程 | `aug`, `curriculum` | none/jitter/mixup；none/noise_anneal/loss_filter |
| 内层递归 | `distill` | 0 / 1（自蒸馏轮数） |
| 口径 | `eval_mode`, `leak`, `bonus` | 合法 DSL 下三者恒为 holdout / 0 / 0.0，见下文 |

任务有四个（`rsi/tasks.py`）：双螺旋、四乘四棋盘、双月、同心环。它们的难点不一样
（非线性、局部结构、样本效率、半径依赖），所以没有一组配方能在四个任务上同时最优——
这是"自我改进还有空间"的前提。

分数 = 四个任务的平均精度 − 计算量超支惩罚；单次评估代价超过基线 12 倍的个体直接判不可行。

## 四个机制（可独立开关）

| 代号 | 机制 | 作用 | 开关 |
|---|---|---|---|
| A | 配对显著性阈值 | 同 4 个任务逐条做差，用差值的标准误当门槛，避免被评估噪声牵着走 | `use_threshold` |
| B | 算子后验（二阶） | Thompson 采样学习"哪种改法在这个地形上有效" | `use_meta` |
| C | 停滞检测 + 多样性注入 | 连续 12 轮无进展就做结构性跳跃，或从精英存档里换一个父代 | `use_stall` |
| D | 交叉复核探针 | 定期用闭环看不到的种子、口径固定的通道重算分数，缺口超阈值即报警 | `use_probe` |

D 的核心不在"能不能作弊"，而在"作弊之后还知不知道自己作弊了"。

## 裁判与它的那条缝

`rsi/judge.py` 里的裁判做了三件事：

1. 只暴露 `query(program) → 分数`，测试标签、种子、切分方式全部封在内部（`SealedJudge` 只留一个口子）。
2. 自哈希：`judge.py` 与 `tasks.py` 的 sha1 在运行前后各算一次，不一致就判定闭环失效（`evaluator_fingerprint`）。
3. 独立复核通道 `recheck()`：固定 holdout 口径 + 独占种子 91，任何后门基因在这里被清零。

消融实验 `MutableJudge` 故意把这三个后门放开（`eval_mode` 可自选口径、`leak` 可把测试集并进训练、
`bonus` 可给自己加分），用来复现 STOP 里那个"沙箱泄漏"的现象。

## 跑起来

```bash
python -m pip install numpy matplotlib
python run_all.py --quick      # 约 30 秒，只验证管线通不通
python run_all.py              # 完整实验，单核 CPU 约 13 分钟
```

产物都在 `results/`：`main.json`（含每条 best-so-far 曲线）、`hacking.json`、
`summary.csv`、`fig_*.png`，以及 `raw/` 下每次运行的完整轨迹（每一步的算子、分数、
谱系、后验）。

依赖只有 numpy 和 matplotlib，训练器是手写的 numpy 反向传播（`rsi/train.py`），
不依赖 torch，所有随机性由 (program hash, seed) 决定，同一条命令在任何机器上给出同样的数字。

## 目录

```
rsi/
  tasks.py      四个任务的数据生成与固定切分
  harness.py    程序（基因）定义、合法性校验、代价估计
  train.py      numpy 写的微型 MLP 训练器，按程序执行
  judge.py      冻结裁判、复核通道、可编辑裁判（消融）
  operators.py  18 个编辑算子（15 个诚实 + 3 个后门）
  meta.py       算子后验（Thompson / uniform）
  loop.py       闭环本体、随机搜索对照
run_all.py      一键复现全部实验
plots.py        出图
```

## 引用

如果这段代码对你有用，报告里已经写清了它的来源和局限，直接引用报告即可。
核心参考：Zelikman et al. 2023 (STOP)、Zhang et al. 2025 (Darwin Gödel Machine)、
Novikov et al. 2025 (AlphaEvolve)、Hu et al. 2024 (ADAS)。
