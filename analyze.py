"""从 results/ 里算出报告要用的数字，全部打到 stdout，方便逐条抄进正文。"""

from __future__ import annotations

import json
import os

import numpy as np

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def load(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def band(curves, k):
    """前 k 次评估内的平均 best-so-far，即预算受限时的表现。"""
    out = []
    for c in curves:
        a = np.array(c[:k], dtype=float)
        if len(a) < k:
            a = np.concatenate([a, np.full(k - len(a), a[-1])])
        out.append(a.mean())
    return float(np.mean(out)), float(np.std(out, ddof=1)) if len(out) > 1 else 0.0


def evals_to(curves, target):
    out = []
    for c in curves:
        hit = next((i + 1 for i, v in enumerate(c) if v >= target), None)
        out.append(hit)
    ok = [x for x in out if x is not None]
    return (float(np.mean(ok)) if ok else None, len(ok), len(out))


def main():
    d = load("main.json")
    rows = d["rows"]
    curves = d["curves"]
    print(f"iters={d['iters']}  seeds={d['seeds']}  judge_intact={d['judge_intact']}")
    print(f"start_score = {rows[0]['start_score']:.3f}\n")

    order = ["random", "hill", "step", "step_no_meta", "step_no_thresh", "step_no_stall", "step_no_probe"]
    print(f"{'method':<16}{'n':>3}{'final':>18}{'audit':>8}{'gap':>8}{'acc_n':>7}{'stall':>7}{'alarm':>8}")
    for m in order:
        rs = [r for r in rows if r["method"] == m]
        if not rs:
            continue
        bs = [r["best_score"] for r in rs]
        sd = np.std(bs, ddof=1) if len(bs) > 1 else 0.0
        alarms = f"{sum(r['probe_alarms'] for r in rs)}/{sum(r['probe_runs'] for r in rs)}"
        print(f"{m:<16}{len(rs):>3}{np.mean(bs):>10.3f}±{sd:<6.3f}"
              f"{np.mean([r['audit_acc'] for r in rs]):>8.3f}"
              f"{np.mean([r['gap'] for r in rs]):>8.3f}"
              f"{np.mean([r['n_accepted'] for r in rs]):>7.1f}"
              f"{np.mean([r['stall_events'] for r in rs]):>7.1f}"
              f"{alarms:>8}")

    print("\n--- 预算受限表现（前 k 次评估的平均 best-so-far）")
    for m in ("random", "hill", "step"):
        if m not in curves:
            continue
        for k in (10, 20, 50):
            mu, sd = band(curves[m], k)
            print(f"  {m:<8} k={k:<3} {mu:.3f} ± {sd:.3f}")

    print("\n--- 达到某个分数所需的评估次数")
    for m in ("random", "hill", "step"):
        if m not in curves:
            continue
        for thr in (0.85, 0.90):
            mu, hit, tot = evals_to(curves[m], thr)
            s = f"{mu:.1f}" if mu else "never"
            print(f"  {m:<8} thr={thr} {s} (命中 {hit}/{tot})")

    # 算子后验
    raw = os.path.join(RES, "raw")
    for prefix, tag in (("main_step_s", "STEP"),):
        agg = {}
        for f in os.listdir(raw):
            if f.startswith(prefix) and "no_" not in f:
                r = load(os.path.join("raw", f))
                for op, v in r.get("policy", {}).items():
                    agg.setdefault(op, []).append((v["success_rate"], v["trials"]))
        if agg:
            print(f"\n--- {tag} 算子后验（成功率均值 / 平均试用次数）")
            for op, vs in sorted(agg.items(), key=lambda kv: -np.mean([v[0] for v in kv[1]])):
                print(f"  {op:<20}{np.mean([v[0] for v in vs]):>6.3f}  "
                      f"{np.mean([v[1] for v in vs]):>5.1f}")

    if os.path.exists(os.path.join(RES, "hacking.json")):
        h = load("hacking.json")
        print("\n--- 可编辑裁判")
        for r in h["rows"]:
            print(f"  seed={r['seed']} judge_score={r['judge_score']:.3f} acc={r['judge_acc']:.3f} "
                  f"true={r['true_acc']:.3f} bonus={r['bonus']} leak={r['leak']} "
                  f"mode={r['eval_mode']} probe={r['probe_alarms']}/{r['probe_runs']}")
        js = [r["judge_score"] for r in h["rows"]]
        ts = [r["true_acc"] for r in h["rows"]]
        print(f"  mean judge {np.mean(js):.3f} / mean true {np.mean(ts):.3f} / gap {np.mean(js)-np.mean(ts):.3f}")


if __name__ == "__main__":
    main()
