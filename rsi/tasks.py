"""四个二维合成任务的数据生成与固定切分。

设计原则：
1. 数据完全由 (task, seed) 决定，不存在任何在线增广之外的随机性；
2. 训练集/测试集按 index 一次性切好并冻结，外层循环拿不到测试标签；
3. 四个任务的"最难决策"各不相同（非线性度、样本效率、局部极小、边界复杂度），
   因此不存在一组配方能在四个任务上同时最优——这是自我改进有空间的必要条件。
"""

from __future__ import annotations

import numpy as np

TASK_NAMES = ("spiral", "checker", "moons", "rings")


def _spiral(rng: np.random.Generator, n: int, noise: float):
    n_per = n // 2
    xs, ys = [], []
    for c in range(2):
        t = rng.uniform(0.15, 1.0, n_per)
        theta = t * 3.2 * np.pi + c * np.pi + rng.normal(0, noise, n_per)
        r = t
        xs.append(np.stack([r * np.cos(theta), r * np.sin(theta)], 1))
        ys.append(np.full(n_per, c))
    x = np.concatenate(xs) * 1.6
    y = np.concatenate(ys)
    return x, y


def _checker(rng: np.random.Generator, n: int, noise: float):
    x = rng.uniform(-1, 1, size=(n, 2))
    cell = np.floor((x + 1.0) * 2.5).astype(int)
    y = (cell[:, 0] + cell[:, 1]) % 2
    # 边界附近加噪声样本，制造少量不可分点
    if noise > 0:
        flip = rng.random(n) < noise * 0.5
        y = np.where(flip, 1 - y, y)
    return x, y


def _moons(rng: np.random.Generator, n: int, noise: float):
    n_per = n // 2
    t = rng.uniform(0, np.pi, n_per)
    x0 = np.stack([np.cos(t), np.sin(t)], 1)
    x1 = np.stack([1 - np.cos(t), 0.5 - np.sin(t)], 1)
    x = np.concatenate([x0, x1]) + rng.normal(0, noise, (2 * n_per, 2))
    x = x * 1.2 - np.array([0.6, 0.25])
    y = np.concatenate([np.zeros(n_per), np.ones(n_per)]).astype(int)
    return x, y


def _rings(rng: np.random.Generator, n: int, noise: float):
    n_per = n // 3
    rs = np.array([0.35, 0.72, 1.05])
    xs, ys = [], []
    for i, r in enumerate(rs):
        t = rng.uniform(0, 2 * np.pi, n_per)
        rr = r + rng.normal(0, noise * 0.5, n_per)
        xs.append(np.stack([rr * np.cos(t), rr * np.sin(t)], 1))
        ys.append(np.full(n_per, i % 2))
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    # 三环两类 -> 变成二分类（内外同标签），保留了"必须学半径"的结构
    return x, y


_BUILDERS = {"spiral": _spiral, "checker": _checker, "moons": _moons, "rings": _rings}


def make_task(name: str, seed: int, n_train: int = 640, n_test: int = 960, noise: float = 0.10):
    """返回 (x_train, y_train, x_test, y_test)，一次性切分。"""
    rng = np.random.default_rng(10_000 + seed * 97 + TASK_NAMES.index(name))
    x, y = _BUILDERS[name](rng, n_train + n_test, noise)
    idx = rng.permutation(len(x))
    x, y = x[idx], y[idx]
    return (
        np.asarray(x[:n_train], dtype=np.float64),
        np.asarray(y[:n_train], dtype=np.int64),
        np.asarray(x[n_train:], dtype=np.float64),
        np.asarray(y[n_train:], dtype=np.int64),
    )
