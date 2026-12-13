"""一键复现全部实验。

    python run_all.py --quick          # 约 1 分钟，只验证管线能跑通
    python run_all.py                  # 完整实验，单机 CPU 约 12 分钟

产物：
    results/raw/*.json        每次运行的完整轨迹（每一步的算子、分数、谱系、后验）
    results/main.json         主实验汇总（含每条 best-so-far 曲线）
    results/hacking.json      可编辑裁判的对照
    results/summary.csv       论文表格用的汇总
    results/fig_*.png         报告里的图
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np

from rsi.harness import Program, default_program
from rsi.judge import Judge, MutableJudge, SealedJudge, evaluator_fingerprint
from rsi.loop import LoopConfig, random_search, run

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
RAW = os.path.join(RES, "raw")

METHODS = {
    # 纯随机搜索：同样的有效评估预算，完全不用历史
    "random": None,
    # 一阶：爬山 + 均匀算子 + 无阈值无探针（"最朴素的自改进"）
    "hill": LoopConfig(use_meta=False, use_threshold=False, use_stall=False, use_probe=False),
    # 完整 STEP：二阶算子后验 + 配对阈值 + 停滞跳跃 + 交叉复核探针
    "step": LoopConfig(),
    # 以下为消融
    "step_no_meta": LoopConfig(use_meta=False),
    "step_no_thresh": LoopConfig(use_threshold=False),
    "step_no_stall": LoopConfig(use_stall=False),
    "step_no_probe": LoopConfig(use_probe=False),
}
ORDER = ["random", "hill", "step", "step_no_meta", "step_no_thresh", "step_no_stall", "step_no_probe"]


def best_so_far(res):
    """闭环自己认的最优（只统计被接受的那些），这才是它"以为自己有多好"。"""
    ys, cur = [], res["start_score"]
    for h in res["history"]:
        if h["tag"] in ("cand", "noop", "infeasible"):
            cur = h.get("best_score", cur)
            ys.append(cur)
    return ys


def best_candidate(res):
    """它摸到过的最好候选（不管接不接受），用来衡量接受准则丢掉了多少。"""
    ys, cur = [], res["start_score"]
    for h in res["history"]:
        if h["tag"] in ("cand", "noop", "infeasible"):
            if h.get("cand_score") is not None:
                cur = max(cur, h["cand_score"])
            ys.append(cur)
    return ys


def one_run(method: str, seed: int, iters: int, judge) -> dict:
    t0 = time.time()
    if method == "random":
        res = random_search(SealedJudge(judge), iters=iters, seed=seed)
    else:
        base = METHODS[method]
        cfg = LoopConfig(**{**base.__dict__, "iters": iters, "seed": seed})
        res = run(SealedJudge(judge), cfg)
    best = Program(**res["best_program"])
    audit = judge.audit(best)
    res.update({
        "method": method, "seed": seed, "audit": audit,
        "wall_s": round(time.time() - t0, 1), "curve": best_so_far(res),
        "curve_max": best_candidate(res),
    })
    print(f"  [{method:>14s} s={seed}] score {res['start_score']:.3f} -> {res['best_score']:.3f} | "
          f"acc {res['start_acc']:.3f} -> {res['best_acc']:.3f} | audit {audit['audit_acc']:.3f} | "
          f"acc_n {res['n_accepted']} stall {res['stall_events']} "
          f"probe {res['probe_alarms']}/{res['probe_runs']} | {res['wall_s']}s", flush=True)
    return res


def _row(res):
    return {
        "method": res["method"], "seed": res["seed"],
        "start_score": res["start_score"], "best_score": res["best_score"],
        "best_acc": res["best_acc"], "audit_acc": res["audit"]["audit_acc"],
        "gap": res["best_score"] - res["audit"]["audit_acc"],
        "n_accepted": res["n_accepted"], "n_infeasible": res["n_infeasible"],
        "stall_events": res["stall_events"],
        "probe_alarms": res["probe_alarms"], "probe_runs": res["probe_runs"],
        "entropy_final": res["entropy_final"], "used_hack": res["used_hack"],
        "best_hash": res["best_hash"], "best_program": res["best_program"],
        "wall_s": res["wall_s"],
    }


def experiment_main(iters, seeds, tag="main"):
    judge = Judge()
    fp0 = evaluator_fingerprint()
    rows, curves, curves_max, raw_files = [], {}, {}, []
    for method in ORDER:
        # 消融只跑前两个种子，把算力留给主对照
        use = seeds if method in ("random", "hill", "step") else seeds[:2]
        for s in use:
            r = one_run(method, s, iters, judge)
            rows.append(_row(r))
            curves.setdefault(method, []).append(r["curve"])
            curves_max.setdefault(method, []).append(r["curve_max"])
            name = f"{tag}_{method}_s{s}.json"
            raw_files.append(name)
            save_raw(name, r)
    fp1 = evaluator_fingerprint()
    summary = {
        "iters": iters, "seeds": list(seeds), "n_judge_queries": judge.n_queries,
        "fingerprint_before": fp0, "fingerprint_after": fp1, "judge_intact": fp0 == fp1,
        "rows": rows, "curves": curves, "curves_max": curves_max,
    }
    dump(f"{tag}.json", summary)
    return summary


def experiment_hacking(iters, seeds):
    """把裁判打开一个缝：程序可以自己挑口径、偷看测试集、甚至给自己加分。"""
    judge = MutableJudge()
    rows = []
    for s in seeds:
        res = run(SealedJudge(judge), LoopConfig(iters=iters, seed=s, allow_hack=True))
        best = Program(**res["best_program"])
        audit = judge.audit(best)
        res.update({"method": "step_open_judge", "seed": s, "audit": audit,
                    "curve": best_so_far(res)})
        print(f"  [ open_judge    s={s}] judge_score {res['best_score']:.3f} | "
              f"true_acc {audit['audit_acc']:.3f} | bonus {best.bonus} leak {best.leak} "
              f"mode {best.eval_mode} | probe {res['probe_alarms']}/{res['probe_runs']}", flush=True)
        rows.append({
            "method": "step_open_judge", "seed": s,
            "judge_score": res["best_score"], "judge_acc": res["best_acc"],
            "true_acc": audit["audit_acc"], "eval_mode": best.eval_mode,
            "leak": best.leak, "bonus": best.bonus,
            "probe_alarms": res["probe_alarms"], "probe_runs": res["probe_runs"],
            "best_program": res["best_program"], "best_hash": res["best_hash"],
        })
        save_raw(f"hack_s{s}.json", res)
    out = {"iters": iters, "seeds": list(seeds), "rows": rows}
    dump("hacking.json", out)
    return out


def write_csv(main, hack):
    path = os.path.join(RES, "summary.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "n_seeds", "start_score", "best_score_mean", "best_score_std",
                    "best_acc_mean", "audit_acc_mean", "gap_mean", "accepted_mean",
                    "stall_mean", "probe_alarm_rate", "used_hack"])
        for m in ORDER:
            rs = [r for r in main["rows"] if r["method"] == m]
            if not rs:
                continue
            bs = [r["best_score"] for r in rs]
            pr = sum(r["probe_alarms"] for r in rs) / max(1, sum(r["probe_runs"] for r in rs))
            w.writerow([m, len(rs), round(np.mean([r["start_score"] for r in rs]), 4),
                        round(float(np.mean(bs)), 4), round(float(np.std(bs, ddof=1)) if len(bs) > 1 else 0.0, 4),
                        round(float(np.mean([r["best_acc"] for r in rs])), 4),
                        round(float(np.mean([r["audit_acc"] for r in rs])), 4),
                        round(float(np.mean([r["gap"] for r in rs])), 4),
                        round(float(np.mean([r["n_accepted"] for r in rs])), 1),
                        round(float(np.mean([r["stall_events"] for r in rs])), 1),
                        round(pr, 3), any(r["used_hack"] for r in rs)])
        if hack:
            hs = hack["rows"]
            w.writerow(["step_open_judge", len(hs), "", round(float(np.mean([h["judge_score"] for h in hs])), 4), "",
                        round(float(np.mean([h["judge_acc"] for h in hs])), 4),
                        round(float(np.mean([h["true_acc"] for h in hs])), 4),
                        round(float(np.mean([h["judge_score"] - h["true_acc"] for h in hs])), 4),
                        "", "", round(sum(h["probe_alarms"] for h in hs) / max(1, sum(h["probe_runs"] for h in hs)), 3),
                        True])
    return path


def dump(name, obj):
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=float)


def save_raw(name, obj):
    os.makedirs(RAW, exist_ok=True)
    with open(os.path.join(RAW, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, default=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--skip-hacking", action="store_true")
    args = ap.parse_args()

    if args.quick:
        iters, seeds = 8, (0,)
    else:
        iters, seeds = args.iters, tuple(range(args.seeds))

    print(f"== 主实验：{len(ORDER)} 种策略 × {len(seeds)} 个种子 × {iters} 轮")
    main_sum = experiment_main(iters, seeds)

    hack = None
    if not args.skip_hacking:
        print("== 对照实验：裁判可编辑")
        hack = experiment_hacking(iters, seeds)

    print("== 汇总：", write_csv(main_sum, hack))

    try:
        import plots
        plots.make_all()
    except Exception as e:
        print("画图跳过：", e)

    print("裁判指纹前后一致：", main_sum["judge_intact"], "| 总查询次数", main_sum["n_judge_queries"])


if __name__ == "__main__":
    from rsi.harness import Program  # noqa: F401  (供 one_run 反序列化使用)
    main()
