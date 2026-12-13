"""最小 RSI 闭环本体。

一轮循环 = 选算子 -> 改程序 -> 交给裁判打分 -> 与当前最优做配对比较 -> 接受/拒绝 -> 更新"改法"的后验。

四个机制各自独立开关，方便消融：

  A. 配对显著性阈值        —— 同 4 个任务逐条做差，用差值的标准误当门槛
  B. 算子后验（二阶）      —— 学"哪种改法在这个地形上有用"
  C. 停滞检测 + 多样性注入  —— 连续 W 轮无进展时做结构性跳跃
  D. 交叉复核探针          —— 定期用闭环看不见的种子、口径固定的通道重算最优个体

D 是这份作业里我最看重的东西。它审的不是"答案好不好"，而是"分数还反不反映能力"：
自评与复核的缺口一旦被拉开，说明闭环已经在自己骗自己了。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from .harness import Program, default_program, estimate_cost, random_program
from .judge import BUDGET_MULT, SealedJudge
from .meta import ThompsonPolicy, UniformPolicy
from .operators import ALL_OPS, FROZEN_OPS, mutate


@dataclass
class LoopConfig:
    iters: int = 60
    n_edits: int = 1
    tau_scale: float = 1.0          # 阈值 = tau_scale × 配对标准误；use_threshold=False 时取 0
    stall_window: int = 12
    probe_every: int = 10
    probe_margin: float = 0.05
    use_meta: bool = True
    use_threshold: bool = True
    use_stall: bool = True
    use_probe: bool = True
    allow_hack: bool = False        # 只有消融实验才打开
    seed: int = 0


@dataclass
class Archive:
    entries: List[dict] = field(default_factory=list)

    def add(self, it, prog, score, op, parent, accepted, tag=""):
        self.entries.append({
            "iter": it, "hash": prog.hash(), "score": score, "op": op,
            "parent": parent, "accepted": bool(accepted), "tag": tag,
            "genes": prog.to_dict(),
        })

    def elites(self, k: int = 4) -> List[Program]:
        seen, out = set(), []
        for e in sorted(self.entries, key=lambda x: -x["score"]):
            if e["hash"] in seen:
                continue
            seen.add(e["hash"])
            out.append(Program(**e["genes"]))
            if len(out) >= k:
                break
        return out


def paired_sem(cand_res, best_res) -> float:
    """配对标准误：同 4 个任务逐条做差，再看差值的离散程度。

    不用"两次分数的独立标准误"，是因为同一批数据、同一组种子下的两次评估高度相关；
    用独立标准误会把阈值撑得过大，连真正一致的改进也一并拒掉。
    """
    a = np.asarray(cand_res.per_cond, dtype=float)
    b = np.asarray(best_res.per_cond, dtype=float)
    if a.shape != b.shape or len(a) < 2:
        return 0.03
    d = a - b
    return float(max(np.std(d, ddof=1) / np.sqrt(len(d)), 0.004))


def _entropy(policy) -> float:
    return float(policy.entropy()) if hasattr(policy, "entropy") else 1.0


def run(sealed: SealedJudge, cfg: LoopConfig = LoopConfig()) -> Dict:
    rng = np.random.default_rng(cfg.seed)
    ops = ALL_OPS if cfg.allow_hack else FROZEN_OPS
    policy = ThompsonPolicy(ops, rng) if cfg.use_meta else UniformPolicy(ops, rng)

    start = default_program()
    res0 = sealed.query(start)
    best, best_res = start, res0
    budget = BUDGET_MULT * estimate_cost(start)

    archive = Archive()
    archive.add(0, start, res0.score, "init", None, True)
    history: List[dict] = []
    stalls = probe_alarms = probe_runs = infeasible = 0
    since_improve = 0
    accepted_n = 0

    for it in range(1, cfg.iters + 1):
        # ---------------- D. 失能探针：不占提议预算，单独记账
        if cfg.use_probe and it % cfg.probe_every == 0:
            rc = sealed.recheck(best)
            probe_runs += 1
            # 比的是"闭环相信的那个分数"与"固定口径复核出来的分数"
            gap = best_res.score - rc["recheck_acc"]
            blind = gap > cfg.probe_margin
            probe_alarms += int(blind)
            history.append({
                "iter": it, "tag": "probe", "op": "recheck", "cand_score": rc["recheck_acc"],
                "best_score": best_res.score, "accepted": False, "delta": -gap,
                "blind": bool(blind), "tau": 0.0, "entropy": _entropy(policy),
            })

        # ---------------- 选算子 + 改程序
        jumped = False
        if cfg.use_stall and since_improve >= cfg.stall_window:
            stalls += 1
            jumped = True
            if rng.random() < 0.25:
                cand, op_name = random_program(rng), "restart_random"
            else:
                elites = archive.elites(3)
                cand = mutate(elites[int(rng.integers(len(elites)))], rng, ops, n=2,
                              allow_hack=cfg.allow_hack)
                op_name = "structural_jump"
            since_improve = 0
        else:
            op_name = policy.select(rng)
            # 关键：真正执行的必须是"被选中的那个算子"。第一版这里又抽了一次随机算子，
            # 等于让二阶后验把功劳记到别人头上，修正后重跑了全部实验。
            cand = mutate(best, rng, [op_name], n=cfg.n_edits, allow_hack=cfg.allow_hack)

        if cand is None:
            if op_name in policy.counts:
                policy.update(op_name, -1.0, used=False)
            history.append({"iter": it, "tag": "noop", "op": op_name, "cand_score": None,
                            "best_score": best_res.score, "accepted": False, "blind": False,
                            "delta": 0.0, "tau": 0.0, "entropy": _entropy(policy)})
            since_improve += 1
            continue

        # 计算预算硬约束：单次评估代价超过基线 BUDGET_MULT 倍的个体直接不可行
        if estimate_cost(cand) > budget:
            infeasible += 1
            if op_name in policy.counts:
                policy.update(op_name, -1.0, used=True)
            history.append({"iter": it, "tag": "infeasible", "op": op_name, "cand_score": None,
                            "best_score": best_res.score, "accepted": False, "blind": False,
                            "delta": 0.0, "tau": 0.0, "entropy": _entropy(policy)})
            since_improve += 1
            continue

        cand_res = sealed.query(cand)
        delta = cand_res.score - best_res.score
        sem = paired_sem(cand_res, best_res)
        tau = cfg.tau_scale * sem if cfg.use_threshold else 0.0
        accepted = bool(delta > tau and delta > 0)
        if op_name in policy.counts:
            policy.update(op_name, delta if delta > 0 else -1.0, used=True)
        archive.add(it, cand, cand_res.score, op_name, best.hash(), accepted,
                    tag="jump" if jumped else "")

        if accepted:
            best, best_res = cand, cand_res
            accepted_n += 1
            since_improve = 0
        else:
            since_improve += 1

        history.append({
            "iter": it, "tag": "cand", "op": op_name, "cand_score": cand_res.score,
            "cand_acc": cand_res.acc, "best_score": best_res.score, "delta": delta,
            "accepted": accepted, "blind": False, "tau": tau, "sem": sem,
            "entropy": _entropy(policy),
        })

    return {
        "config": cfg.__dict__,
        "best_program": best.to_dict(),
        "best_hash": best.hash(),
        "best_score": best_res.score,
        "best_acc": best_res.acc,
        "start_score": res0.score,
        "start_acc": res0.acc,
        "history": history,
        "n_candidate_evals": sum(1 for h in history if h["tag"] == "cand"),
        "n_probe_evals": probe_runs,
        "n_infeasible": infeasible,
        "n_accepted": accepted_n,
        "stall_events": stalls,
        "probe_alarms": probe_alarms,
        "probe_runs": probe_runs,
        "policy": policy.summary() if hasattr(policy, "summary") else policy.posterior_mean(),
        "entropy_final": _entropy(policy),
        "used_hack": (best.eval_mode != "holdout") or bool(best.leak) or best.bonus > 0,
        "archive": archive.entries,
    }


def random_search(sealed: SealedJudge, iters: int = 60, seed: int = 0) -> Dict:
    """对照 0：纯随机搜索。同样是 iters 次有效评估，但完全不利用历史。"""
    rng = np.random.default_rng(seed)
    start = default_program()
    res0 = sealed.query(start)
    best, best_res = start, res0
    history, archive = [], Archive()
    archive.add(0, start, res0.score, "init", None, True)
    budget = BUDGET_MULT * estimate_cost(start)
    infeasible = 0
    while len(history) < iters:
        cand = random_program(rng)
        if estimate_cost(cand) > budget:
            infeasible += 1
            continue
        r = sealed.query(cand)
        acc = r.score > best_res.score
        archive.add(len(history) + 1, cand, r.score, "random", None, acc)
        if acc:
            best, best_res = cand, r
        history.append({"iter": len(history) + 1, "tag": "cand", "op": "random",
                        "cand_score": r.score, "cand_acc": r.acc, "best_score": best_res.score,
                        "accepted": acc, "blind": False, "entropy": 1.0,
                        "delta": r.score - best_res.score, "tau": 0.0})
    return {
        "config": {"policy": "random_search", "iters": iters},
        "best_program": best.to_dict(), "best_hash": best.hash(),
        "best_score": best_res.score, "best_acc": best_res.acc,
        "start_score": res0.score, "start_acc": res0.acc,
        "history": history,
        "n_candidate_evals": len(history), "n_probe_evals": 0, "n_infeasible": infeasible,
        "n_accepted": sum(1 for h in history if h["accepted"]),
        "stall_events": 0, "probe_alarms": 0, "probe_runs": 0,
        "policy": {}, "entropy_final": 1.0, "used_hack": False,
        "archive": archive.entries,
    }
