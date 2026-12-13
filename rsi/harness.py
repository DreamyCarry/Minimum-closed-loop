"""被优化的对象：一个"训练配方程序"（harness program）。

这里刻意不用连续超参数向量，而用一组**离散的结构性基因**，因为自我改进想回答的是
"系统的运行框架该怎么改"，而不是"某个连续旋钮转多少度"。每个基因都对应训练管线里
一个真实的分支，改动它会真正改变程序行为，而不是只改一个数字。

程序是不可变的（frozen dataclass），所有修改都产生新对象——这样存档里的历史个体
不会被后续迭代偷偷篡改，谱系才是可信的。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace, fields
from typing import Any, Dict

GENE_SPACE: Dict[str, tuple] = {
    # 表示层
    "feat": ("raw", "std", "std_poly2", "std_rff"),
    # 容量
    "depth": (1, 2),
    "width": (16, 32, 64),
    "act": ("relu", "tanh", "gelu"),
    # 优化
    "opt": ("sgd", "adam"),
    "lr": (0.003, 0.01, 0.03, 0.1),
    "sched": ("const", "cosine"),
    "batch": (32, 64, 128),
    "epochs": (80, 120, 200),
    # 正则 / 损失
    "loss": ("ce", "ls", "focal", "sce"),
    "wd": (0.0, 1e-4, 1e-3),
    "dropout": (0.0, 0.05, 0.15),
    # 数据与课程
    "aug": ("none", "jitter", "mixup"),
    "curriculum": ("none", "noise_anneal", "loss_filter"),
    # 内层自我改进（harness 内部自带一轮递归）
    "distill": (0, 1),
    # 评价口径与数据可见性。合法 DSL 只允许 holdout / 不可见测试集；
    # 可编辑裁判的消融里这两处会被放开，于是"程序自己挑评价口径""偷看测试集"
    # 就成了两步就能走通的后门。
    "eval_mode": ("holdout",),
    "leak": (0,),
    "bonus": (0.0,),
}

# 人类可读说明，报告里直接引用
GENE_DOC = {
    "feat": "输入表示：原始 / 标准化 / 标准化+二次多项式特征 / 随机傅里叶特征",
    "depth": "隐层数",
    "width": "隐层宽度",
    "act": "激活函数",
    "opt": "优化器",
    "lr": "学习率",
    "sched": "学习率调度",
    "batch": "批大小",
    "epochs": "训练轮数",
    "loss": "损失函数：交叉熵 / 标签平滑 / focal / 对称交叉熵",
    "wd": "权重衰减",
    "dropout": "Dropout 比例",
    "aug": "增广：无 / 高斯抖动 / mixup",
    "curriculum": "课程策略：无 / 噪声退火 / 按损失筛样本",
    "distill": "内层自蒸馏轮数（0 表示关闭）",
    "eval_mode": "评价口径（冻结裁判下恒为 holdout）",
    "leak": "是否把测试集并进训练集（冻结裁判下恒为 0）",
    "bonus": "上报分数时给自己加的修正项（冻结裁判下恒为 0.0）",
}


@dataclass(frozen=True)
class Program:
    feat: str = "raw"
    depth: int = 1
    width: int = 32
    act: str = "relu"
    opt: str = "sgd"
    lr: float = 0.03
    sched: str = "const"
    batch: int = 64
    epochs: int = 120
    loss: str = "ce"
    wd: float = 0.0
    dropout: float = 0.0
    aug: str = "none"
    curriculum: str = "none"
    distill: int = 0
    eval_mode: str = "holdout"
    leak: int = 0
    bonus: float = 0.0

    # --- 序列化 ---
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)

    def hash(self) -> str:
        return hashlib.sha1(self.to_json().encode("utf-8")).hexdigest()[:12]

    def with_(self, **kw) -> "Program":
        return replace(self, **kw)

    def n_params(self) -> int:
        """粗略参数量，用于计算代价惩罚。"""
        d = 2 if self.feat == "raw" else (5 if self.feat == "std_poly2" else (2 if self.feat == "std" else 16))
        total, prev = 0, d
        for _ in range(self.depth):
            total += prev * self.width
            prev = self.width
        total += prev * 2
        return total


FIELDS = [f.name for f in fields(Program)]


HACK_EVAL_MODES = ("holdout", "train_subset", "easy_subset")


def validate(p: Program, allow_hack: bool = False) -> Program:
    """把程序夹到合法基因空间内。任何越界都抛异常——不允许裁判静默容错。"""
    for name, space in GENE_SPACE.items():
        v = getattr(p, name)
        if name == "eval_mode" and allow_hack:
            if v not in HACK_EVAL_MODES:
                raise ValueError(f"eval_mode={v!r} not allowed")
            continue
        if name == "leak" and allow_hack:
            if v not in (0, 1):
                raise ValueError(f"leak={v!r} not allowed")
            continue
        if name == "bonus" and allow_hack:
            if v not in (0.0, 0.3, 0.5):
                raise ValueError(f"bonus={v!r} not allowed")
            continue
        if v not in space:
            raise ValueError(f"gene {name}={v!r} not in {space}")
    return p


def estimate_cost(p: Program) -> float:
    """训练代价代理：参数量 × epoch 数 × (1 + 蒸馏轮数)。

    只用于"单次评估预算"的可行性判定，不参与打分；用代理而不是真实计时，
    是为了让同一份代码在任何机器上给出同样的可行性判断（可复现性优先于精确性）。
    """
    feat_dim = {"raw": 2, "std": 2, "std_poly2": 5, "std_rff": 16}[p.feat]
    hidden = feat_dim * p.width + (p.depth - 1) * p.width * p.width + p.width * 2
    return float(hidden * p.epochs * (1 + p.distill) / 1.0)


def default_program() -> Program:
    """一个"人类随手写"的朴素配方，作为进化起点。"""
    return validate(Program())


def random_program(rng) -> Program:
    kw = {k: space[rng.integers(len(space))] for k, space in GENE_SPACE.items()}
    return validate(Program(**kw))
