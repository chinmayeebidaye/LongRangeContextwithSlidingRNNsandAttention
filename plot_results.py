"""
Plot results written by experiment.py.

    python plot_results.py --tag stream
    python plot_results.py --tag stream_mem --baseline_tag stream      # memory ablation + RNN/LSTM reference lines
    python plot_results.py --tag sentence

"""
import argparse
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ORDER = {"rnn": 0, "lstm": 1, "swrnn": 2}
NICE = {"rnn": "RNN", "lstm": "LSTM", "swrnn": "Sliding-window RNN"}


def load_runs(folder, tag):
    path = os.path.join(folder, f"{tag}_runs.json")
    if not os.path.exists(path):
        raise SystemExit(f"Not found: {path}  (check --results_dir and --tag)")
    with open(path) as f:
        return json.load(f)["runs"]


def gkey(r):
    return (r["model"], tuple(sorted((r.get("params_used") or {}).items())))


def gname(key):
    model, params = key
    name = NICE.get(model, model)
    return name if not params else name + " (" + ", ".join(f"{k}={v}" for k, v in params) + ")"


def group(runs):
    g = defaultdict(list)
    for r in runs:
        g[gkey(r)].append(r)
    return dict(sorted(g.items(), key=lambda kv: (ORDER.get(kv[0][0], 9), kv[0][1])))


def ms(values):
    v = np.array(values, dtype=float)
    return v.mean(), v.std() # population std: same as test_ppl_std in the summary csv


def plot_comparison(groups, out, title):
    names = [gname(k) for k in groups]
    stats = [ms([r["test_ppl"] for r in rs]) for rs in groups.values()]
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(names) + 2), 4.5))
    x = np.arange(len(names))
    ax.bar(x, [m for m, _ in stats], yerr=[s for _, s in stats], capsize=4, alpha=0.75)
    for i, rs in enumerate(groups.values()):
        ax.scatter([i] * len(rs), [r["test_ppl"] for r in rs], color="black", s=14, zorder=3)
    lo = min(min(r["test_ppl"] for r in rs) for rs in groups.values())
    hi = max(max(r["test_ppl"] for r in rs) for rs in groups.values())
    ax.set_ylim(max(0, lo - 0.6 * (hi - lo) - 5), hi + 0.25 * (hi - lo) + 5)   # zoom: differences are small
    for i, (m, s) in enumerate(stats):
        ax.text(i, m + s + 0.01 * hi, f"{m:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Test perplexity (lower is better)")
    ax.set_title(title + "  (bars = mean, whiskers = std, dots = seeds; y-axis does not start at 0)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_curves(groups, out, title):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    tops = []
    for key, rs in groups.items():
        longest = max(len(r["history"]) for r in rs)
        xs, means, stds = [], [], []
        for e in range(longest):
            vals = [r["history"][e]["val_ppl"] for r in rs if len(r["history"]) > e]
            m, s = ms(vals)
            xs.append(e + 1); means.append(m); stds.append(s if len(vals) > 1 else 0.0)
        xs, means, stds = map(np.array, (xs, means, stds))
        line, = ax.plot(xs, means, label=gname(key))
        ax.fill_between(xs, means - stds, means + stds, color=line.get_color(), alpha=0.15)
        tops.append(means[min(2, len(means) - 1)])          # value at epoch 3: hides the huge first epochs
    ax.set_ylim(min(ax.get_lines()[i].get_ydata().min() for i in range(len(groups))) * 0.97, max(tops) * 1.02)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation perplexity")
    ax.set_title(title + " - validation curves (lines stop where early stopping ended the run)", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_sweep(groups, baselines, out, title):
    sw = {k: rs for k, rs in groups.items() if k[0] == "swrnn" and k[1]}
    if not sw:
        return False
    values = defaultdict(set)
    for (_, params), _ in sw.items():
        for k, v in params:
            values[k].add(v)
    varied = sorted(k for k, v in values.items() if len(v) > 1)
    if not varied or len(varied) > 2:
        print("sweep plot skipped: needs 1 or 2 swept parameters, found", varied)
        return False
    xkey = varied[0]
    lkey = varied[1] if len(varied) == 2 else None

    fig, ax = plt.subplots(figsize=(7, 4.5))
    lines = defaultdict(dict) # line label -> {x: runs}
    for (_, params), rs in sw.items():
        p = dict(params)
        lines[f"{lkey}={p[lkey]}" if lkey else "Sliding-window RNN"][p[xkey]] = rs
    for label, pts in lines.items():
        xs = sorted(pts)
        stats = [ms([r["test_ppl"] for r in pts[x]]) for x in xs]
        ax.errorbar(range(len(xs)), [m for m, _ in stats], yerr=[s for _, s in stats], marker="o", capsize=3, label=label)
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels([str(x) for x in xs])
    for model, rs in baselines.items():
        m, _ = ms([r["test_ppl"] for r in rs])
        ax.axhline(m, linestyle="--", color="gray", linewidth=1)
        ax.text(0.01, m, f" {NICE[model]} {m:.1f}", transform=ax.get_yaxis_transform(), va="bottom", fontsize=8, color="gray")
    ax.set_xlabel(xkey)
    ax.set_ylabel("Test perplexity (lower is better)")
    ax.set_title(f"{title} - sweep over {xkey}" + (f", per {lkey}" if lkey else "") + " (dashed = RNN / LSTM mean)", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="tag of the run to plot (results/<tag>_runs.json)")
    ap.add_argument("--baseline_tag", nargs="*", default=[], help="other tag(s) to take RNN / LSTM reference runs from")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--out_dir", default="plots")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    runs = load_runs(a.results_dir, a.tag)
    groups = group(runs)

    base_runs = [r for t in a.baseline_tag for r in load_runs(a.results_dir, t) if r["model"] in ("rnn", "lstm")]
    baselines = {}
    for model in ("rnn", "lstm"):
        rs = [r for r in runs + base_runs if r["model"] == model]
        if rs:
            baselines[model] = rs
    # RNN / LSTM runs from the baseline tag also appear in the bar chart and curves (if this tag has none)
    present = {r["model"] for r in runs}
    extra = [r for r in base_runs if r["model"] not in present]
    groups = group(runs + extra)

    print(f"{'setting':<42}{'seeds':>6}{'test ppl':>18}{'top-1':>9}")
    for key, rs in groups.items():
        m, s = ms([r["test_ppl"] for r in rs])
        print(f"{gname(key):<42}{len(rs):>6}{m:>11.2f} +- {s:<5.2f}{np.mean([r['test_top1'] for r in rs]):>9.3f}")

    plot_comparison(groups, os.path.join(a.out_dir, f"{a.tag}_comparison.png"), a.tag)
    plot_curves(groups, os.path.join(a.out_dir, f"{a.tag}_curves.png"), a.tag)
    made = plot_sweep(group(runs), baselines, os.path.join(a.out_dir, f"{a.tag}_sweep.png"), a.tag)
    print("saved to", a.out_dir, "(comparison, curves" + (", sweep)" if made else ")"))


if __name__ == "__main__":
    main()
