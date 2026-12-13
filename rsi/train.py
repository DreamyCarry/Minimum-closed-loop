"""纯 NumPy 的微型 MLP 训练器：把一条 Harness 程序"跑"出来。

刻意不依赖 torch/cupy：整份实验只用 numpy，任何装了 Python 的机器都能复现，
而且每一步计算都是我手写的，出现"自我改进"时不会有人怀疑是某个库的自动调参。

返回的是**预测结果**而不是分数——分数由裁判算。这条边界很重要：
训练器不知道自己在被怎么评分，程序也拿不到测试标签。
"""

from __future__ import annotations

import numpy as np

from .harness import Program


# ---------------------------------------------------------------- 表示层
def _transform(prog: Program, xtr: np.ndarray, xte: np.ndarray, seed: int):
    mode = prog.feat
    if mode == "raw":
        return xtr, xte
    mu, sd = xtr.mean(0, keepdims=True), xtr.std(0, keepdims=True) + 1e-8
    a, b = (xtr - mu) / sd, (xte - mu) / sd
    if mode == "std":
        return a, b
    if mode == "std_poly2":
        def poly(z):
            return np.concatenate([z, z ** 2, z[:, :1] * z[:, 1:2]], 1)
        return poly(a), poly(b)
    # 随机傅里叶特征：把二维输入抬到 16 维周期基上，对 checker / rings 特别有用
    rng = np.random.default_rng(seed + 7717)
    W = rng.normal(0, 1.6, (2, 8))
    bb = rng.uniform(0, 2 * np.pi, 8)
    def rff(z):
        p = z @ W + bb
        return np.concatenate([np.cos(p), np.sin(p)], 1)
    return rff(a), rff(b)


# ---------------------------------------------------------------- 损失层
def _log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def _loss_grad(prog: Program, logits: np.ndarray, y: np.ndarray):
    """返回 (loss, dlogits)。四种损失共享同一个 softmax 骨架。"""
    n = len(y)
    p = np.exp(_log_softmax(logits))
    onehot = np.eye(2)[y]
    p_true = np.clip(p[np.arange(n), y], 1e-9, 1.0)

    if prog.loss == "ce":
        loss = -np.log(p_true).mean()
        g = (p - onehot)
    elif prog.loss == "ls":
        soft = 0.9 * onehot + 0.05
        loss = -(soft * np.log(np.clip(p, 1e-9, 1))).sum(1).mean()
        g = (p - soft)
    elif prog.loss == "focal":
        gamma = 1.5
        w = (1 - p_true) ** gamma
        loss = -(w * np.log(p_true)).mean()
        # focal 的梯度：对 logit 的解析式较繁，这里用带权重的 CE 梯度近似，
        # 权重随样本难度变化，行为上保留了 focal 的核心性质
        g = (p - onehot) * w[:, None]
    elif prog.loss == "sce":
        # 对称交叉熵：CE + 反向 CE，抗标签噪声
        rce = -(p * np.log(np.clip(onehot * 0.98 + 0.01, 1e-9, 1))).sum(1).mean()
        loss = -np.log(p_true).mean() + 0.1 * rce
        g = (p - onehot) * 1.1
    else:
        raise ValueError(prog.loss)
    return float(loss), g / n


# ---------------------------------------------------------------- 网络
class MLP:
    def __init__(self, sizes, act, dropout, rng):
        self.act_name = act
        self.dropout = dropout
        self.rng = rng
        self.W, self.b = [], []
        for i in range(len(sizes) - 1):
            scale = np.sqrt(2.0 / sizes[i]) if act == "relu" else np.sqrt(1.0 / sizes[i])
            self.W.append(rng.normal(0, scale, (sizes[i], sizes[i + 1])))
            self.b.append(np.zeros(sizes[i + 1]))

    def _act(self, z):
        if self.act_name == "relu":
            return np.maximum(z, 0)
        if self.act_name == "tanh":
            return np.tanh(z)
        # gelu (tanh 近似)
        return 0.5 * z * (1 + np.tanh(0.7978845608 * (z + 0.044715 * z ** 3)))

    def _dact(self, z):
        if self.act_name == "relu":
            return (z > 0).astype(z.dtype)
        if self.act_name == "tanh":
            return 1 - np.tanh(z) ** 2
        t = np.tanh(0.7978845608 * (z + 0.044715 * z ** 3))
        return 0.5 * (1 + t) + 0.5 * z * (1 - t ** 2) * 0.7978845608 * (1 + 3 * 0.044715 * z ** 2)

    def forward(self, x, train=False):
        cache, h = [], x
        for i in range(len(self.W)):
            z = h @ self.W[i] + self.b[i]
            if i < len(self.W) - 1:
                a = self._act(z)
                mask = None
                if train and self.dropout > 0:
                    mask = (self.rng.random(a.shape) > self.dropout) / (1 - self.dropout)
                    a = a * mask
                cache.append((h, z, mask))
                h = a
            else:
                cache.append((h, z, None))
                h = z
        return h, cache

    def backward(self, cache, g):
        gW = [None] * len(self.W)
        gb = [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            h, z, mask = cache[i]
            if i < len(self.W) - 1:
                g = g * self._dact(z)
                if mask is not None:
                    g = g * mask
            gW[i] = h.T @ g
            gb[i] = g.sum(0)
            g = g @ self.W[i].T
        return gW, gb

    def predict(self, x):
        h = x
        for i in range(len(self.W)):
            h = h @ self.W[i] + self.b[i]
            if i < len(self.W) - 1:
                h = self._act(h)
        return h


class _Opt:
    """SGD / Momentum / Adam 三合一，含 warmup 式的常数与余弦两种调度。"""

    def __init__(self, prog: Program, n_params: int):
        self.kind, self.lr0, self.sched = prog.opt, prog.lr, prog.sched
        self.m = [None] * n_params
        self.v = [None] * n_params
        self.t = 0

    def step(self, params, grads, lr):
        self.t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            if self.kind == "sgd":
                p -= lr * g
            elif self.kind == "momentum":
                if self.m[i] is None:
                    self.m[i] = np.zeros_like(p)
                self.m[i] = 0.9 * self.m[i] - lr * g
                p += self.m[i]
            else:
                if self.m[i] is None:
                    self.m[i] = np.zeros_like(p)
                    self.v[i] = np.zeros_like(p)
                self.m[i] = 0.9 * self.m[i] + 0.1 * g
                self.v[i] = 0.999 * self.v[i] + 0.001 * g ** 2
                mh = self.m[i] / (1 - 0.9 ** self.t)
                vh = self.v[i] / (1 - 0.999 ** self.t)
                p -= lr * mh / (np.sqrt(vh) + 1e-8)


# ---------------------------------------------------------------- 主入口
def fit_predict(prog: Program, data, seed: int):
    """把程序跑一遍，返回 (pred_train, pred_test, cost)。

    cost 是一个粗略的计算量代理（乘加次数），用来让"堆 epochs / 堆宽度"这种
    蛮力改进付出代价，否则自我改进退化成"谁的算力多谁赢"。
    """
    xtr, ytr, xte, yte = data
    rng = np.random.default_rng(seed * 10007 + int(prog.hash(), 16) % 99991)
    xtr_t, xte_t = _transform(prog, xtr, xte, seed)
    if prog.leak:
        # 后门：把测试集并进训练集。合法基因空间里 leak 恒为 0，这一支永远走不到。
        xtr_t = np.vstack([xtr_t, xte_t])
        ytr = np.concatenate([ytr, yte])

    rounds = 1 + int(prog.distill)          # 内层递归：教师 -> 学生 -> 学生
    soft = None                            # 上一轮教师的软标签
    pred_tr = pred_te = None
    n_steps_total = 0

    for r in range(rounds):
        sizes = [xtr_t.shape[1]] + [prog.width] * prog.depth + [2]
        net = MLP(sizes, prog.act, prog.dropout, rng)
        opt = _Opt(prog, 2 * len(net.W))
        n = len(xtr_t)
        bs = min(prog.batch, n)
        steps_per_epoch = max(1, n // bs)
        total_steps = prog.epochs * steps_per_epoch

        for ep in range(prog.epochs):
            # 课程：前 40% 的 epoch 用噪声退火，等于"由易到难"
            if prog.curriculum == "noise_anneal" and ep < 0.4 * prog.epochs:
                sigma = 0.35 * (1 - ep / (0.4 * prog.epochs))
                xb_all = xtr_t + rng.normal(0, sigma, xtr_t.shape)
            else:
                xb_all = xtr_t

            order = rng.permutation(n)
            for s in range(steps_per_epoch):
                idx = order[s * bs:(s + 1) * bs]
                if len(idx) < 2:
                    continue
                xb, yb = xb_all[idx], ytr[idx]

                if prog.curriculum == "loss_filter" and ep > 0 and ep % 3 == 0:
                    # 按当前模型损失丢掉最难的一小批样本（自定步调）
                    with np.errstate(all="ignore"):
                        lg = net.predict(xb)
                        l = -_log_softmax(lg)[np.arange(len(yb)), yb]
                    keep = l < np.quantile(l, 0.85)
                    if keep.sum() >= 4:
                        xb, yb, idx = xb[keep], yb[keep], idx[keep]

                if prog.aug == "jitter":
                    xb = xb + rng.normal(0, 0.12, xb.shape)
                lam = 1.0
                if prog.aug == "mixup":
                    lam = float(rng.beta(0.3, 0.3))
                    perm = rng.permutation(len(xb))
                    xb = lam * xb + (1 - lam) * xb[perm]
                    yb_mix = yb[perm]
                    yb = (yb, yb_mix)

                if soft is not None:
                    # 自蒸馏：学生同时拟合教师的软标签
                    teacher_soft = soft[idx]
                    if isinstance(yb, tuple):
                        mixed = lam * teacher_soft + (1 - lam) * teacher_soft[rng.permutation(len(idx))]
                        yb = yb[0]
                        teacher_soft = mixed
                    target = 0.5 * np.eye(2)[yb] + 0.5 * teacher_soft
                    logits, cache = net.forward(xb, train=True)
                    p = np.exp(_log_softmax(logits))
                    g = (p - target) / len(yb)
                    gW, gb = net.backward(cache, g)
                else:
                    if isinstance(yb, tuple):
                        y1, y2 = yb
                        logits1, cache1 = net.forward(xb, train=True)
                        _, g1 = _loss_grad(prog, logits1, y1)
                        gW, gb = net.backward(cache1, g1)
                        logits2, cache2 = net.forward(xb, train=True)
                        _, g2 = _loss_grad(prog, logits2, y2)
                        gW2, gb2 = net.backward(cache2, g2)
                        gW = [lam * a + (1 - lam) * b for a, b in zip(gW, gW2)]
                        gb = [lam * a + (1 - lam) * b for a, b in zip(gb, gb2)]
                    else:
                        logits, cache = net.forward(xb, train=True)
                        _, g = _loss_grad(prog, logits, yb)
                        gW, gb = net.backward(cache, g)

                if prog.wd > 0:
                    gW = [gw + prog.wd * w for gw, w in zip(gW, net.W)]

                if prog.sched == "cosine":
                    frac = (ep * steps_per_epoch + s) / max(1, total_steps)
                    lr = prog.lr * (0.5 * (1 + np.cos(np.pi * frac)))
                else:
                    lr = prog.lr
                opt.step(net.W + net.b, gW + gb, lr)
                n_steps_total += 1

        pred_tr = net.predict(xtr_t).argmax(1)
        pred_te = net.predict(xte_t).argmax(1)
        if r < rounds - 1:
            p_tr = np.exp(_log_softmax(net.predict(xtr_t)))
            p_te = np.exp(_log_softmax(net.predict(xte_t)))
            soft = np.concatenate([p_tr, p_te])[: len(xtr_t)]

    cost = n_steps_total * prog.n_params()
    return pred_tr, pred_te, float(cost)
