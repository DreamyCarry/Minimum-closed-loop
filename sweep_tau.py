"""主动探索：把接受阈值当成变量，扫一遍。

原本 tau = 1.0 x 配对标准误 是拍定的。5.4 节的消融只说明"开着阈值比关掉差"，
没说明"差多少"和"有没有一个更好的取值"。这里让 kappa 在 {0, 0.5, 1, 2, 4}
上各跑 3 个种子，看最终分数、接受次数、以及"多少评估之后到 0.90"。

用法：
    python sweep_tau.py                 # 完整扫描，约 8 分钟
    python sweep_tau.py --iters 40      # 快速版
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics as st
from typing import Dict, List

import numpy as np

from rsi.harness import Program
from rsi.judge import Judge, SealedJudge, evaluator_fingerprint
from rsi.loop import LoopConfig, run
from run_all import best_so_far


KAPPAS = [0.0, 0.5, 1.0, 2.0, 4.0]
OUT = "results"


def _to_thr(curve: List[float], thr: float = 0.90):
    for i, v in enumerate(curve):
        if v >= thr:
            return i + 1
    return None


def one(kappa: float, seed: int, iters: int) -> Dict:
    judge = Judge()
    cfg = LoopConfig(iters=iters, seed=seed, tau_scale=kappa,
                     use_threshold=kappa > 0, use_meta=True, use_stall=True,
                     use_probe=True, allow_hack=False)
    res = run(SealedJudge(judge), cfg)
    audit = judge.audit(Program(**res["best_program"]))

    taus = [h.get("tau", 0.0) for h in res["history"]
            if h.get("tag") == "cand" and h.get("cand_score") is not None]
    deltas = [h["delta"] for h in res["history"]
              if h.get("tag") == "cand" and h.get("cand_score") is not None]
    rejected = [(h["delta"], h.get("tau", 0.0)) for h in res["history"]
                if h.get("tag") == "cand" and h.get("cand_score") is not None
                and not h["accepted"]]

    return {
        "kappa": kappa,
        "seed": seed,
        "final": res["best_score"],
        "final_acc": res["best_acc"],
        "audit": audit["audit_acc"],
        "accepted": res["n_accepted"],
        "to_90": _to_thr(best_so_far(res)),
        "tau_median": st.median(taus) if taus else 0.0,
        "delta_median": st.median(deltas) if deltas else 0.0,
        "n_rejected_positive": sum(1 for d, _ in rejected if d > 0),
        "max_rejected_delta": max([d for d, _ in rejected], default=0.0),
        "curve": best_so_far(res),
        "judge_fp": evaluator_fingerprint(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    rows, curves = [], {}
    for k in KAPPAS:
        curves[k] = []
        for s in range(args.seeds):
            r = one(k, s, args.iters)
            curves[k].append(r["curve"])
            rows.append({kk: vv for kk, vv in r.items() if kk != "curve"})
            print(f"  kappa={k:<4} s={s} final {r['final']:.3f} "
                  f"acc_n {r['accepted']:2d} to0.90 {r['to_90']} "
                  f"tau_med {r['tau_median']:.4f} max_rej {r['max_rejected_delta']:.3f}",
                  flush=True)

    with open(f"{OUT}/tau_sweep.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(f"{OUT}/tau_sweep.json", "w", encoding="utf-8") as f:
        json.dump({"iters": args.iters, "rows": rows,
                   "curves": {str(k): v for k, v in curves.items()}}, f, indent=1)

    print("\n--- 汇总（种子均值）")
    print(f"{'kappa':>6} {'final':>8} {'std':>7} {'acc_n':>6} {'to0.90':>7} {'tau_med':>8}")
    for k in KAPPAS:
        sub = [r for r in rows if r["kappa"] == k]
        fin = [r["final"] for r in sub]
        t90 = [r["to_90"] for r in sub if r["to_90"]]
        print(f"{k:>6} {np.mean(fin):>8.3f} {(np.std(fin, ddof=1) if len(fin) > 1 else 0):>7.3f} "
              f"{np.mean([r['accepted'] for r in sub]):>6.1f} "
              f"{(np.mean(t90) if t90 else float('nan')):>7.1f} "
              f"{np.mean([r['tau_median'] for r in sub]):>8.4f}")

    make_fig(curves, rows)
    print(f"\nwritten: {OUT}/tau_sweep.csv, {OUT}/fig_tau.png")


def make_fig(curves, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))

    for k in KAPPAS:
        cs = np.array(curves[k], dtype=float)
        m = cs.mean(axis=0)
        ax[0].plot(np.arange(1, len(m) + 1), m, lw=1.4,
                   label=("no threshold" if k == 0 else f"kappa={k}"))
    ax[0].set_xlabel("evaluation")
    ax[0].set_ylabel("accepted best score")
    ax[0].set_title("Effect of the acceptance threshold")
    ax[0].legend(frameon=False, fontsize=8, loc="lower right")
    ax[0].grid(alpha=0.25, lw=0.5)

    ks = sorted(set(r["kappa"] for r in rows))
    mean = [np.mean([r["final"] for r in rows if r["kappa"] == k]) for k in ks]
    sd = [np.std([r["final"] for r in rows if r["kappa"] == k], ddof=1) for k in ks]
    ax[1].errorbar(range(len(ks)), mean, yerr=sd, marker="o", lw=1.4, capsize=3)
    ax[1].set_xticks(range(len(ks)))
    ax[1].set_xticklabels(["0" if k == 0 else str(k) for k in ks])
    ax[1].set_xlabel("kappa (threshold = kappa x paired SEM)")
    ax[1].set_ylabel("final score")
    ax[1].set_title("Final score vs kappa")
    ax[1].grid(alpha=0.25, lw=0.5)

    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_tau.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
