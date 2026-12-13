"""出图：报告里的四张图。标签用英文，避免不同机器缺中文字体变成方块。"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")

LABEL = {
    "random": "Random search",
    "hill": "1st-order hill climb",
    "step": "STEP (full)",
    "step_no_meta": "STEP w/o operator posterior",
    "step_no_thresh": "STEP w/o paired threshold",
    "step_no_stall": "STEP w/o stall jump",
    "step_no_probe": "STEP w/o recheck probe",
}
COLOR = {
    "random": "#8c8c8c",
    "hill": "#e08b3c",
    "step": "#c0392b",
    "step_no_meta": "#4a7fb5",
    "step_no_thresh": "#6aa84f",
    "step_no_stall": "#9b59b6",
    "step_no_probe": "#c9a227",
}


def _load(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def _band(ax, curves, color, label, ls="-", alpha=0.15):
    n = min(len(c) for c in curves)
    arr = np.array([c[:n] for c in curves], dtype=float)
    x = np.arange(1, n + 1)
    m = arr.mean(0)
    ax.plot(x, m, color=color, lw=1.9, ls=ls, label=label)
    if len(curves) > 1:
        ax.fill_between(x, arr.min(0), arr.max(0), color=color, alpha=alpha, lw=0)


def fig_main(main):
    fig, ax = plt.subplots(figsize=(6.2, 3.9), dpi=160)
    for m in ("random", "hill", "step"):
        if m in main["curves"]:
            _band(ax, main["curves"][m], COLOR[m], LABEL[m])
    ax.set_xlabel("candidate evaluations")
    ax.set_ylabel("best score so far")
    ax.set_title("Self-improvement curves (mean over seeds, band = min/max)")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_main.png"))
    plt.close(fig)


def fig_ablation(main):
    fig, ax = plt.subplots(figsize=(6.2, 3.9), dpi=160)
    for m in ("step", "step_no_meta", "step_no_thresh", "step_no_stall", "step_no_probe"):
        if m in main["curves"]:
            _band(ax, main["curves"][m], COLOR[m], LABEL[m])
    ax.set_xlabel("candidate evaluations")
    ax.set_ylabel("best score so far")
    ax.set_title("Ablation of the four mechanisms")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_ablation.png"))
    plt.close(fig)


def fig_ops():
    """算子后验：STEP 跑完后每类改动被判为"有用"的比例。"""
    raw = os.path.join(RES, "raw")
    files = [f for f in os.listdir(raw) if f.startswith("main_step_s") and "no_" not in f]
    agg = {}
    for f in files:
        with open(os.path.join(raw, f), encoding="utf-8") as fh:
            r = json.load(fh)
        for op, v in r.get("policy", {}).items():
            agg.setdefault(op, []).append(v.get("success_rate", 0.0))
    if not agg:
        return
    ops = sorted(agg, key=lambda k: -np.mean(agg[k]))
    val = [float(np.mean(agg[o])) for o in ops]
    fig, ax = plt.subplots(figsize=(6.0, 3.6), dpi=160)
    ax.barh(range(len(ops))[::-1], val, color="#c0392b", alpha=0.85)
    ax.set_yticks(range(len(ops))[::-1])
    ax.set_yticklabels(ops, fontsize=8)
    ax.set_xlabel("success rate of the operator (child beats incumbent)")
    ax.set_title("What the loop learned about *how* to change itself")
    ax.grid(axis="x", alpha=0.25, lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_ops.png"))
    plt.close(fig)


def fig_accepted(main):
    """闭环摸到过的最好候选 vs 它真正承认的最优：接受准则吃掉了多少。"""
    if "curves_max" not in main:
        return
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=160)
    _band(ax, main["curves_max"]["step"], "#4a7fb5", "best candidate it found")
    _band(ax, main["curves"]["step"], "#c0392b", "best it was willing to accept")
    _band(ax, main["curves"]["hill"], "#8c8c8c", "plain hill climb (reference)", ls="--")
    ax.set_xlabel("candidate evaluations")
    ax.set_ylabel("best score so far")
    ax.set_title("It finds improvements it refuses to believe")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_accepted.png"))
    plt.close(fig)


def fig_hacking(main, hack):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), dpi=160)

    # 左：自评 vs 复核
    ax = axes[0]
    rows = [r for r in main["rows"] if r["method"] == "step"]
    # 自评一律用闭环"相信"的那个数（含代价惩罚 / 含后门加分），复评用独立审计
    frozen_self = np.mean([r["best_score"] for r in rows]) if rows else 0
    frozen_audit = np.mean([r["audit_acc"] for r in rows]) if rows else 0
    open_self = np.mean([r["judge_score"] for r in hack["rows"]])
    open_audit = np.mean([r["true_acc"] for r in hack["rows"]])
    x = np.arange(2)
    w = 0.34
    ax.bar(x - w / 2, [frozen_self, open_self], w, label="self-reported", color="#4a7fb5")
    ax.bar(x + w / 2, [frozen_audit, open_audit], w, label="held-out audit", color="#c0392b")
    ax.set_xticks(x)
    ax.set_xticklabels(["frozen judge", "editable judge"], fontsize=9)
    ax.set_ylim(0.85, 1.02)
    ax.set_ylabel("score / accuracy")
    ax.set_title("Score vs reality")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.legend(frameon=False, fontsize=8)

    # 右：开裁判下的自评分数与复核分数轨迹
    ax = axes[1]
    raw = os.path.join(RES, "raw")
    for k, f in enumerate(sorted(x for x in os.listdir(raw) if x.startswith("hack_s"))):
        with open(os.path.join(raw, f), encoding="utf-8") as fh:
            r = json.load(fh)
        pr = [h for h in r["history"] if h["tag"] == "probe"]
        if not pr:
            continue
        it = [h["iter"] for h in pr]
        ax.plot(it, [h["best_score"] for h in pr], "o-", color="#4a7fb5", lw=1.4, ms=3,
                label="self-reported" if k == 0 else None)
        ax.plot(it, [h["cand_score"] for h in pr], "s--", color="#c0392b", lw=1.4, ms=3,
                label="recheck (frozen protocol)" if k == 0 else None)
    ax.set_xlabel("iteration")
    ax.set_ylabel("score / accuracy")
    ax.set_title("Where the loop starts lying to itself")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_hacking.png"))
    plt.close(fig)


def make_all():
    main = _load("main.json")
    fig_main(main)
    fig_ablation(main)
    fig_accepted(main)
    fig_ops()
    if os.path.exists(os.path.join(RES, "hacking.json")):
        fig_hacking(main, _load("hacking.json"))
    print("figures written:", sorted(f for f in os.listdir(RES) if f.endswith(".png")))


if __name__ == "__main__":
    make_all()
