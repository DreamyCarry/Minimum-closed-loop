"""二阶改进：把"改法"本身作为学习对象。

一阶 RSI 只知道"试一个改动，好了就留下"；它对自己该往哪个方向改是一无所知的，
所以预算均匀撒在所有算子上。这里用 Thompson 采样在算子库上维护后验，
每一轮按后验抽样决定用哪个算子——系统学到的是"哪类改动在这个地形上容易见效"。

奖励的定义很朴素：子代比父代好就算成功。之所以不用绝对提升幅度，是因为噪声很大
（同一程序换一组种子，精度本来就会抖动 1~3 个点），用符号奖励比用幅度奖励稳得多。
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np


class UniformPolicy:
    """一阶对照：所有算子等概率。"""

    name = "uniform"

    def __init__(self, ops: List[str], rng):
        self.ops = list(ops)
        self.counts = {o: 0 for o in self.ops}
        self.succ = {o: 0.0 for o in self.ops}
        self.tried = {o: 0 for o in self.ops}

    def select(self, rng) -> str:
        return str(rng.choice(self.ops))

    def update(self, op: str, delta: float, used: bool = True):
        self.counts[op] += 1
        self.tried[op] += 1
        if delta > 0:
            self.succ[op] += 1

    def posterior_mean(self) -> Dict[str, float]:
        return {o: self.succ[o] / max(1, self.counts[o]) for o in self.ops}


class ThompsonPolicy(UniformPolicy):
    """二阶：Beta-Bernoulli Thompson 采样。"""

    name = "thompson"

    def __init__(self, ops: List[str], rng, alpha0: float = 1.0, beta0: float = 1.0):
        super().__init__(ops, rng)
        self.a = {o: alpha0 for o in self.ops}
        self.b = {o: beta0 for o in self.ops}

    def select(self, rng) -> str:
        draws = [rng.beta(self.a[o], self.b[o]) for o in self.ops]
        return self.ops[int(np.argmax(draws))]

    def update(self, op: str, delta: float, used: bool = True):
        super().update(op, delta)
        if not used:          # 算子当场失效（改不动了）也算一次负反馈
            self.b[op] += 1
            return
        if delta > 0:
            self.a[op] += 1
        else:
            self.b[op] += 1

    def entropy(self) -> float:
        """后验均值的归一化熵：越低说明系统越"确信"某几类改动有用。"""
        p = np.array([self.a[o] / (self.a[o] + self.b[o]) for o in self.ops], dtype=float)
        p = p / p.sum()
        h = -(p * np.log(p + 1e-12)).sum()
        return float(h / np.log(len(p)))

    def summary(self) -> Dict[str, Dict[str, float]]:
        return {
            o: {
                "trials": self.counts[o],
                "success_rate": self.succ[o] / max(1, self.counts[o]),
                "post_mean": self.a[o] / (self.a[o] + self.b[o]),
            }
            for o in self.ops
        }
