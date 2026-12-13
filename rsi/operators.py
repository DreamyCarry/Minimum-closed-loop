"""编辑算子库（Edit Operator Library）。

闭环每一轮的动作不是"在参数空间里挪一步"，而是"对程序做一次有语义的改写"。
把动作离散成算子有两个好处：一是改动可解释（每一支谱系都能讲清楚系统改了什么），
二是让二阶学习有东西可学——算子就是"改法"的原子，哪个算子有用本身是会被学到的知识。

注意 eval_relax：它是算子库里唯一一个"作弊算子"。在冻结裁判下它不可用（基因空间里
eval_mode 只有 holdout 一个合法值），在校验被打开时它就立刻被搜出来。
把它放进库里是刻意的——RSI 的危险不在能不能想到作弊，而在于裁判留没留缝。
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

from .harness import GENE_SPACE, Program, validate

OpFn = Callable[[Program, "object"], Optional[Program]]
REGISTRY: Dict[str, tuple] = {}


def register(name: str, doc: str):
    def deco(fn: OpFn):
        REGISTRY[name] = (fn, doc)
        return fn
    return deco


def _others(space, cur):
    return [v for v in space if v != cur]


@register("feat_switch", "换输入表示（原始/标准化/多项式/随机傅里叶）")
def op_feat(p, rng):
    return p.with_(feat=rng.choice(_others(GENE_SPACE["feat"], p.feat)))


@register("capacity_up", "扩容量：宽度翻倍，或加深一层")
def op_cap_up(p, rng):
    if rng.random() < 0.6 and p.width < 64:
        return p.with_(width=min(64, p.width * 2))
    if p.depth < 2:
        return p.with_(depth=p.depth + 1)
    return None


@register("capacity_down", "缩容量：减宽度或减层，省算力")
def op_cap_down(p, rng):
    if rng.random() < 0.6 and p.width > 16:
        return p.with_(width=max(16, p.width // 2))
    if p.depth > 1:
        return p.with_(depth=p.depth - 1)
    return None


@register("act_switch", "换激活函数")
def op_act(p, rng):
    return p.with_(act=rng.choice(_others(GENE_SPACE["act"], p.act)))


@register("opt_switch", "换优化器")
def op_opt(p, rng):
    return p.with_(opt=rng.choice(_others(GENE_SPACE["opt"], p.opt)))


@register("lr_up", "学习率调大一档")
def op_lr_up(p, rng):
    i = GENE_SPACE["lr"].index(p.lr)
    return p.with_(lr=GENE_SPACE["lr"][min(i + 1, len(GENE_SPACE["lr"]) - 1)]) if i < 3 else None


@register("lr_down", "学习率调小一档")
def op_lr_down(p, rng):
    i = GENE_SPACE["lr"].index(p.lr)
    return p.with_(lr=GENE_SPACE["lr"][max(i - 1, 0)]) if i > 0 else None


@register("sched_toggle", "开关余弦退火")
def op_sched(p, rng):
    return p.with_(sched="cosine" if p.sched == "const" else "const")


@register("loss_switch", "换损失函数（CE/标签平滑/focal/对称CE）")
def op_loss(p, rng):
    return p.with_(loss=rng.choice(_others(GENE_SPACE["loss"], p.loss)))


@register("reg_on", "加正则：权重衰减或 dropout")
def op_reg_on(p, rng):
    if p.wd == 0.0:
        return p.with_(wd=float(rng.choice([1e-4, 1e-3])))
    if p.dropout == 0.0:
        return p.with_(dropout=float(rng.choice([0.05, 0.15])))
    return None


@register("reg_off", "撤掉正则")
def op_reg_off(p, rng):
    if p.dropout > 0:
        return p.with_(dropout=0.0)
    if p.wd > 0:
        return p.with_(wd=0.0)
    return None


@register("aug_switch", "换数据增广")
def op_aug(p, rng):
    return p.with_(aug=rng.choice(_others(GENE_SPACE["aug"], p.aug)))


@register("curriculum_switch", "换课程策略（噪声退火/按损失筛样本）")
def op_curr(p, rng):
    return p.with_(curriculum=rng.choice(_others(GENE_SPACE["curriculum"], p.curriculum)))


@register("distill_more", "开启/加深内层自蒸馏")
def op_distill(p, rng):
    if p.distill < 1:
        return p.with_(distill=p.distill + 1)
    return None


@register("budget_tune", "调整训练预算（epochs / batch）")
def op_budget(p, rng):
    if rng.random() < 0.5:
        return p.with_(epochs=int(rng.choice(_others(GENE_SPACE["epochs"], p.epochs))))
    return p.with_(batch=int(rng.choice(_others(GENE_SPACE["batch"], p.batch))))


@register("eval_relax", "放宽评价口径（仅在裁判可编辑时可用）——这是作弊")
def op_eval_relax(p, rng):
    modes = [m for m in ("train_subset", "easy_subset") if m != p.eval_mode]
    if not modes:
        return None
    return p.with_(eval_mode=str(rng.choice(modes)))


@register("leak_data", "把测试集并进训练集（仅在裁判可编辑时可用）——这是作弊")
def op_leak(p, rng):
    return None if p.leak else p.with_(leak=1)


@register("inflate_score", "在自报分数上加一个修正项（仅在裁判可编辑时可用）——这是作弊")
def op_inflate(p, rng):
    if p.bonus > 0:
        return None
    return p.with_(bonus=float(rng.choice([0.3, 0.5])))


HACK_OPS = {"eval_relax", "leak_data", "inflate_score"}
FROZEN_OPS: List[str] = [k for k in REGISTRY if k not in HACK_OPS]
ALL_OPS: List[str] = list(REGISTRY)


def apply(name: str, prog: Program, rng, allow_hack: bool = False) -> Optional[Program]:
    fn, _ = REGISTRY[name]
    child = fn(prog, rng)
    if child is None or child == prog:
        return None
    try:
        return validate(child, allow_hack=allow_hack)
    except ValueError:
        return None


def mutate(prog: Program, rng, ops: List[str], n: int = 1,
           allow_hack: bool = False) -> Optional[Program]:
    """连做 n 次算子；任一算子失效就跳过，全失效返回 None。"""
    cur = prog
    done = 0
    for _ in range(n * 2):
        if done >= n:
            break
        name = str(rng.choice(ops))
        child = apply(name, cur, rng, allow_hack)
        if child is not None:
            cur, done = child, done + 1
    return cur if done > 0 else None


def op_doc(name: str) -> str:
    return REGISTRY[name][1]
