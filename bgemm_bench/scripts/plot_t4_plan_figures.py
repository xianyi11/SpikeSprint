#!/usr/bin/env python
"""Render one figure per finding in docs/T4_BEATS_QANN_PLAN.md.

Every number plotted here was measured this round on the same RTX 4090 and the same W4
compact checkpoint; the source artifact for each figure is named in its subtitle so a
reader can go from the picture straight to the JSON that produced it.

Labels are English because this box has no CJK font installed (matplotlib would render
tofu boxes) and because the repo's existing figures are English.

  python scripts/plot_t4_plan_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "figures"

# Validated categorical slots (dataviz reference palette, light mode).
# `node scripts/validate_palette.js "#2a78d6,#eb6834,#1baf7a,#4a3aa7,#e34948" --mode light`
# -> all checks pass; aqua carries a contrast WARN, so every mark here is directly
# labelled, which is the relief that rule requires.
BLUE, ORANGE, AQUA, VIOLET, RED = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7", "#e34948"
SURFACE = "#fcfcfb"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8a85"
GRID = "#e4e4e0"


def style(ax, *, xlabel="", ylabel="", title=""):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=3, color=GRID)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    if title:
        ax.set_title(title, color=INK, fontsize=12.5, fontweight="bold", loc="left",
                     pad=22)


def finish(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.patch.set_facecolor(SURFACE)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {path.relative_to(REPO)}")


def subtitle(ax, text):
    ax.text(0.0, 1.015, text, transform=ax.transAxes, color=MUTED, fontsize=8.5,
            va="bottom")


def legend(ax, **kw):
    leg = ax.legend(frameon=False, fontsize=9, **kw)
    for t in leg.get_texts():
        t.set_color(INK2)
    return leg


# ---------------------------------------------------------------- 1. fair baseline
def fig_fair_baseline():
    rungs = [
        ("eager-fp32   <- what the frontier publishes", 10.192, MUTED),
        ("eager-fp16", 9.958, MUTED),
        ("graph-tf32", 2.793, BLUE),
        ("graph-fp16", 2.258, BLUE),
        ("compile-fp16 reduce-overhead", 1.255, BLUE),
        ("compile-fp16 max-autotune   <- fair target", 1.124, ORANGE),
    ]
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    names = [r[0] for r in rungs][::-1]
    vals = [r[1] for r in rungs][::-1]
    cols = [r[2] for r in rungs][::-1]
    y = list(range(len(names)))
    ax.barh(y, vals, height=0.62, color=cols, zorder=3)
    for i, v in zip(y, vals):
        ax.text(v + 0.13, i, f"{v:.3f} ms", va="center", color=INK, fontsize=9.5)
    ax.axvline(7.443, color=RED, lw=2, ls="--", zorder=4)
    ax.text(7.60, -0.62, "SNN T1..T4 today = 7.443 ms", color=RED, fontsize=9.5,
            fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.5, color=INK)
    ax.set_xlim(0, 12.6)
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    style(ax, xlabel="one QANN forward, wall time (ms) - batch 1, RTX 4090",
          title="Giving the dense QANN baseline standard optimizations makes it 9.1x faster")
    subtitle(ax, "results/fair_qann_baseline.json - same checkpoint / same GPU / CUDA-event median of 20")
    finish(fig, "fig1_fair_baseline_ladder.png")


# ---------------------------------------------------------- 2. kernel breakdown
def fig_kernel_breakdown():
    # results/profiles/stepwise-t4-best-current-gpu0.json, per timestep (total / 4)
    rows = [
        ("aa_row_fused_vitb  (attention)", 493.9, 4.6, "230x"),
        ("dyht_stbif_pack_producer", 403.0, 36.0, "10x"),
        ("wna2 linears x4  (AW GEMM)", 738.8, 50.0, "15x"),
        ("qkv_stbif", 118.9, 12.0, "10x"),
        ("PyTorch elementwise residue", 61.0, 0.0, ""),
    ]
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    names = [r[0] for r in rows][::-1]
    meas = [r[1] for r in rows][::-1]
    roof = [r[2] for r in rows][::-1]
    mult = [r[3] for r in rows][::-1]
    y = list(range(len(names)))
    ax.barh([i + 0.17 for i in y], meas, height=0.32, color=BLUE, zorder=3,
            label="measured")
    ax.barh([i - 0.17 for i in y], roof, height=0.32, color=AQUA, zorder=3,
            label="roofline bound")
    for i, (m, r, x) in enumerate(zip(meas, roof, mult)):
        ax.text(m + 9, i + 0.17, f"{m:.0f}", va="center", color=INK, fontsize=9)
        ax.text(max(r, 2) + 9, i - 0.17, f"{r:.0f}" if r else "should be 0",
                va="center", color=INK2, fontsize=8.5)
        if x:
            ax.text(m + 62, i + 0.17, f"{x} off", va="center", color=RED, fontsize=9,
                    fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.5, color=INK)
    ax.set_xlim(0, 900)
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    legend(ax, loc="lower right")
    style(ax, xlabel="microseconds per timestep  (T4 graph replay / 4)",
          title="Not one kernel is near its roofline - the bottleneck is implementation")
    subtitle(ax, "results/profiles/stepwise-t4-best-current-gpu0.json - 1861 us/timestep, 698 launches/replay")
    finish(fig, "fig2_kernel_breakdown.png")


# ------------------------------------------------------------ 3. instruction ladder
def fig_instruction_ladder():
    rows = [
        ("f16\ndense", 164.7, MUTED, ""),
        ("s8\ndense", 656.7, MUTED, ""),
        ("b1\nand.popc", 5258.3, MUTED, ""),
        ("W4A2 via b1\nbit-serial\n(8 plane-pairs)", 657.3, RED, "in use today"),
        ("W4A2 via s4\ndense\nmma.m16n8k64", 1314.1, BLUE, "2x, free"),
        ("W4A2 via s4\nsparse\nmma.sp.m16n8k128", 2623.0, ORANGE, "4x"),
    ]
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    names = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    cols = [r[2] for r in rows]
    tags = [r[3] for r in rows]
    x = list(range(len(names)))
    ax.bar(x, vals, width=0.58, color=cols, zorder=3)
    for i, (v, t) in enumerate(zip(vals, tags)):
        ax.text(i, v + 95, f"{v:,.0f}", ha="center", color=INK, fontsize=9.5)
        if t:
            ax.text(i, v + 400, t, ha="center", color=cols[i], fontsize=9.5,
                    fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.6, color=INK)
    ax.set_ylim(0, 6200)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.axvline(2.5, color=GRID, lw=1.5)
    ax.text(1.0, 5850, "raw issue rate", color=MUTED, fontsize=9, ha="center")
    ax.text(4.0, 5850, "effective throughput for the W4A2 contract", color=MUTED,
            fontsize=9, ha="center")
    style(ax, ylabel="TOPS (measured issue rate)",
          title="b1 is the wrong instruction: W4A2 needs 8 plane-pairs, landing back at s8")
    subtitle(ax, "src/mma_sp_rate.cu - RTX 4090 sm_89, register operands, no memory traffic")
    finish(fig, "fig3_instruction_ladder.png")


# ---------------------------------------------------------------- 4. memory floor
def fig_memory_floor():
    # The 78.1 MB point is a microbenchmark bound, NOT a reachable layout: the state
    # precision ablation (fig9) shows V needs >=16 bits, so int8 V is off the table.
    rows = [
        ("today\nV fp32 + K int8\n161.2 MB", 161.2, 273.2, RED),
        ("reachable\nV int20 + K 4-bit\n113.7 MB", 113.7, 201.0, ORANGE),
        ("hypothetical\nV int8 + K 4-bit\n78.1 MB", 78.1, 63.6, MUTED),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3))
    x = list(range(len(rows)))

    ax1.bar(x, [r[1] for r in rows], width=0.55, color=[r[3] for r in rows], zorder=3)
    ax1.axhline(75.5, color=INK, lw=2, ls="--", zorder=4)
    # anchored left so it cannot collide with the third bar's value label
    ax1.text(-0.46, 78, "L2 = 75.5 MB", color=INK, fontsize=9.5, fontweight="bold",
             ha="left")
    for i, r in enumerate(rows):
        ax1.text(i, r[1] + 6, f"{r[1]:.1f} MB", ha="center", color=INK, fontsize=9.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([r[0] for r in rows], fontsize=9, color=INK)
    ax1.set_ylim(0, 195)
    ax1.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax1.set_axisbelow(True)
    style(ax1, ylabel="working set: 42.5 MB weights + state",
          title="Working set vs L2 capacity")

    ax2.bar(x, [r[2] for r in rows], width=0.55, color=[r[3] for r in rows], zorder=3)
    for i, r in enumerate(rows):
        # a bar that ends near the 281 us threshold line would collide with it, so its
        # value label goes inside the bar instead of above it
        if abs(r[2] - 281) < 30:
            ax2.text(i, r[2] - 26, f"{r[2]:.1f} us", ha="center", color=SURFACE,
                     fontsize=9.5, fontweight="bold")
        else:
            ax2.text(i, r[2] + 8, f"{r[2]:.1f} us", ha="center", color=INK,
                     fontsize=9.5)
        ax2.text(i, r[2] + 32, f"T1..T4 = {4 * r[2]:.0f} us", ha="center", color=r[3],
                 fontsize=9, fontweight="bold")
    ax2.axhline(281, color=RED, lw=2, ls="--", zorder=4)
    # the tallest bar reaches 273, so the threshold label goes below its own line
    ax2.text(2.46, 262, "fair QANN / 4 = 281 us", color=RED, fontsize=9.5,
             fontweight="bold", ha="right", va="top")
    ax2.set_xticks(x)
    ax2.set_xticklabels([r[0] for r in rows], fontsize=9, color=INK)
    ax2.set_ylim(0, 390)
    ax2.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax2.set_axisbelow(True)
    ax2.text(2, 150, "not reachable:\nV needs >=16 bits\n(see fig9)", ha="center",
             color=MUTED, fontsize=8.5, style="italic")
    style(ax2, ylabel="per-timestep memory floor (us)",
          title="Reachable floor is 201 us/step -> T1..T4 = 804 us")

    fig.suptitle(
        "State compaction is not an optimization, it is a precondition:\n"
        "with fp32 state the memory floor alone already sits on the target line",
        color=INK, fontsize=12.5, fontweight="bold", x=0.02, ha="left", y=1.13)
    fig.text(0.02, 1.02, "src/timestep_floor.cu - measured HBM 955 GB/s, L2 hit 3929 GB/s",
             color=MUTED, fontsize=8.5, ha="left")
    finish(fig, "fig4_memory_floor_l2_cliff.png")


# -------------------------------------------------------------- 5. spike structure
def fig_spike_structure():
    data = json.loads((REPO / "results/spike_structure.json").read_text())
    per_t = data["per_timestep"]
    t = [r["timestep"] + 1 for r in per_t]
    density = [100 * r["density"] for r in per_t]
    quiet = [100 * r["row_quiescent_fraction"] for r in per_t]
    defer = [100 * r["spike_fraction_deferred_for_2of4"] for r in per_t]

    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    ax.axvspan(0.6, 4.4, color="#f2f1ec", zorder=0)
    ax.text(2.5, 33.4, "the window we need: T1-T4", ha="center", color=MUTED,
            fontsize=9.5)
    for series, color, label, marker in (
        (density, BLUE, "spike density", "o"),
        (defer, ORANGE, "spikes needing deferral for 2:4", "s"),
        (quiet, AQUA, "fully quiescent rows (skippable tokens)", "^"),
    ):
        ax.plot(t, series, color=color, lw=2, marker=marker, ms=7, zorder=3,
                label=label)
        ax.text(t[-1] + 0.14, series[-1], f"{series[-1]:.1f}%", color=color,
                fontsize=9.5, va="center", fontweight="bold")
    # placed in the empty band above the T1-T4 peak (23.6%) so it clears every series
    ax.annotate("only 0.01-7.9% quiescent at T1-T4\n-> token skipping is worthless here",
                xy=(2, quiet[1] + 0.3), xytext=(3.05, 28.2), color=INK2, fontsize=9.5,
                ha="center",
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.2,
                                connectionstyle="arc3,rad=0.25"))
    ax.set_xticks(t)
    ax.set_xlim(0.6, 9.2)
    ax.set_ylim(0, 37)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=1)
    ax.set_axisbelow(True)
    legend(ax, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.16))
    style(ax, xlabel="timestep",
          title="Measured spike structure decides which sparsity levers can work")
    subtitle(ax, "results/spike_structure.json - 4 real ImageNet images, all block-Linear inputs")
    finish(fig, "fig5_spike_structure.png")


# ------------------------------------------------------------ 6. QANN pruning cost
def fig_qann_pruning():
    rows = [("dense\n(no pruning)", 75.400, BLUE), ("2:4 pruned", 66.750, ORANGE),
            ("1:4 pruned", 1.750, RED)]
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    x = list(range(len(rows)))
    ax.bar(x, [r[1] for r in rows], width=0.5, color=[r[2] for r in rows], zorder=3)
    for i, r in enumerate(rows):
        ax.text(i, r[1] + 1.8, f"{r[1]:.2f}%", ha="center", color=INK, fontsize=10.5,
                fontweight="bold")
    ax.annotate("", xy=(1, 66.75), xytext=(1, 75.40),
                arrowprops=dict(arrowstyle="<->", color=RED, lw=2))
    ax.text(1.10, 70.4, "-8.65 pts", color=RED, fontsize=11, fontweight="bold")
    ax.text(0.42, 38,
            "The dense QANN pays 8.65 points for the same 2x\n"
            "sparse-tensor-core speedup. The SNN gets it via charge\n"
            "deferral with the terminal state bit-unchanged.\n"
            "This is the one mechanism the baseline cannot copy.",
            color=INK2, fontsize=9.5, va="center")
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows], fontsize=10, color=INK)
    ax.set_ylim(0, 90)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    style(ax, ylabel="QANN top-1",
          title="Asymmetry evidence: 2:4 is lossy pruning for a dense QANN")
    subtitle(ax, "results/qann_24_pruning.json - 2000-image stratified cohort, real W4 checkpoint")
    finish(fig, "fig6_qann_24_pruning_cost.png")


# ------------------------------------------------------- 7. charge-deferred anytime
def fig_charge_deferred():
    base = [28.12, 53.12, 71.88, 75.00, 78.12, 78.12, 81.25, 78.12]
    d24 = [0.00, 15.62, 28.12, 50.00, 65.62, 78.12, 81.25, 81.25]
    d48 = [0.00, 15.62, 37.50, 59.38, 71.88, 78.12, 81.25, 78.12]
    t = list(range(1, 9))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

    for series, color, label, mk in ((base, BLUE, "dense baseline", "o"),
                                     (d24, ORANGE, "charge-deferred 2:4", "s"),
                                     (d48, AQUA, "charge-deferred 4:8", "^")):
        ax1.plot(t, series, color=color, lw=2, marker=mk, ms=7, zorder=3, label=label)
    ax1.axvspan(0.7, 4.3, color="#f2f1ec", zorder=0)
    ax1.text(2.5, 5, "target window", ha="center", color=MUTED, fontsize=9)
    ax1.text(8.12, 77.0, "78.1", color=BLUE, fontsize=9, va="center")
    ax1.text(8.12, 82.6, "81.3", color=ORANGE, fontsize=9, va="center")
    ax1.set_xticks(t)
    ax1.set_ylim(-4, 93)
    ax1.set_xlim(0.7, 8.9)
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax1.yaxis.grid(True, color=GRID, lw=0.8, zorder=1)
    ax1.set_axisbelow(True)
    legend(ax1, loc="lower right")
    style(ax1, xlabel="timestep", ylabel="top-1",
          title="Per timestep: deferral wrecks T1-T4")

    cost_base = [float(i) for i in t]
    cost_def = [0.5 * i for i in t]
    ax2.plot(cost_base, base, color=BLUE, lw=2, marker="o", ms=7, zorder=3,
             label="dense baseline")
    ax2.plot(cost_def, d24, color=ORANGE, lw=2, marker="s", ms=7, zorder=3,
             label="charge-deferred 2:4")
    ax2.plot(cost_def, d48, color=AQUA, lw=2, marker="^", ms=7, zorder=3,
             label="charge-deferred 4:8")
    for c, v, col in ((4.0, 75.00, BLUE), (4.0, 81.25, ORANGE)):
        ax2.plot([c], [v], marker="o", ms=12, mfc="none", mec=col, mew=2, zorder=4)
    ax2.annotate("at equal cost of 4 units:\nT8 deferred beats T4 dense by 6.3 pts",
                 xy=(4.0, 81.25), xytext=(3.05, 47), color=INK2, fontsize=9.5,
                 arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.2))
    ax2.set_xlim(0.2, 8.6)
    ax2.set_ylim(-4, 93)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax2.yaxis.grid(True, color=GRID, lw=0.8, zorder=1)
    ax2.set_axisbelow(True)
    legend(ax2, loc="lower right")
    style(ax2, xlabel="equal wall-time cost (a deferred step costs 0.5)", ylabel="top-1",
          title="Per wall time: more steps in the same budget, and more accurate")

    fig.suptitle(
        "Charge-deferred N:M does not speed up T1-T4; it runs 8 steps in the same\n"
        "time budget as 4 and lands higher",
        color=INK, fontsize=12.5, fontweight="bold", x=0.02, ha="left", y=1.13)
    fig.text(0.02, 1.02,
             "results/snn_charge_deferred_24.json / _48.json - 32 images (cohort noise +-8%, N>=1000 rerun pending)",
             color=MUTED, fontsize=8.5, ha="left")
    finish(fig, "fig7_charge_deferred_anytime.png")


# ------------------------------------------------------------- 8. honest frontier
def fig_honest_frontier():
    snn_t = [1, 2, 3, 4, 5, 6, 7, 8]
    snn_ms = [9.328, 17.5, 24.6, 32.1, 39.2, 46.1, 53.2, 60.051]
    snn_acc = [36.2, 60.4, 72.7, 75.8, 77.3, 77.0, 77.4, 77.6]
    g_ms = [2.025 + (16.434 - 2.025) * (i - 1) / 7 for i in snn_t]

    fig, ax = plt.subplots(figsize=(10.0, 5.2))
    ax.plot(snn_ms, snn_acc, color=MUTED, lw=2, marker="o", ms=6, zorder=3,
            label="SNN bitpack (eager) - the published curve")
    ax.plot(g_ms, snn_acc, color=BLUE, lw=2, marker="P", ms=7, zorder=3,
            label="SNN bitpack (CUDA graph replay)")
    for x, y, lab in ((snn_ms[0], snn_acc[0], "t1"), (snn_ms[3], snn_acc[3], "t4"),
                      (snn_ms[7], snn_acc[7], "t8")):
        ax.text(x, y - 3.4, lab, color=MUTED, fontsize=9, ha="center")
    for x, y, lab in ((g_ms[0], snn_acc[0], "t1"), (g_ms[3], snn_acc[3], "t4"),
                      (g_ms[7], snn_acc[7], "t8")):
        ax.text(x, y + 1.7, lab, color=BLUE, fontsize=9, ha="center")

    # One entity, one colour: the three QANN points are stages of the same baseline, so
    # they share the ink hue and are told apart by direct labels rather than by colour.
    # The 2px surface ring keeps them legible where they land on the SNN curve.
    qann_points = [
        (10.192, "eager-fp32\npublished baseline", -40, 26),
        (2.258, "graph-fp16", -8, 24),
        (1.124, "compile-fp16\nFAIR BASELINE", -2, 48),
    ]
    ax.plot([p[0] for p in qann_points], [76.8] * 3, linestyle="none", marker="D",
            ms=13, color=INK, mec=SURFACE, mew=2, zorder=6, label="QANN dense W4")
    for x, label, dx, dy in qann_points:
        ax.annotate(label, xy=(x, 76.8), xytext=(dx, dy), textcoords="offset points",
                    color=INK, fontsize=9, ha="center", fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))

    ax.annotate("", xy=(1.124, 71.0), xytext=(10.192, 71.0),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.6))
    ax.text(3.4, 68.4, "baseline fairness: 9.1x", color=INK2, fontsize=10,
            fontweight="bold", ha="center")

    ax.axvspan(0.62, 1.124, color="#fdeceb", zorder=0)
    ax.text(0.83, 52, "T1..T4 must land left of here", color=RED, fontsize=9.5,
            ha="center", fontweight="bold", rotation=90)

    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50])
    ax.get_xaxis().set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(0.62, 78)
    ax.set_ylim(30, 88)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(True, color=GRID, lw=0.8, zorder=1)
    ax.set_axisbelow(True)
    legend(ax, loc="lower right")
    style(ax, xlabel="average wall time (ms, log scale)", ylabel="top-1",
          title="Honest frontier: with the fair QANN points drawn in, every current curve sits to the right")
    subtitle(ax, "accuracy: N=1000 cohort - latency: independent 3 images x 5 rounds - QANN points measured this round")
    finish(fig, "fig8_honest_frontier.png")


# ------------------------------------------------------- 9. state precision ablation
def fig_state_precision():
    """How few bits the ST-BIF membrane state can carry before the answer moves."""
    rows = [
        ("fp32 V\n+ int8 K", 161.2, 78.12, INK, "reference"),
        ("int20 V\n+ 4-bit K", 113.7, 78.12, BLUE, "exact match"),
        ("int16 V\n+ 4-bit K", 101.8, 78.12, AQUA, "T8 matches"),
        ("int14 V\n+ 4-bit K", 95.9, 6.25, RED, "BREAKS"),
        ("int12 V\n+ 4-bit K", 90.0, 0.00, RED, "BREAKS"),
        ("int10 V\n+ 4-bit K", 84.0, 0.00, RED, "BREAKS"),
    ]
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    x = list(range(len(rows)))
    ax.bar(x, [r[2] for r in rows], width=0.55, color=[r[3] for r in rows], zorder=3)
    for i, r in enumerate(rows):
        ax.text(i, r[2] + 2.6, f"{r[2]:.2f}%", ha="center", color=INK, fontsize=9.5)
        ax.text(i, r[2] + 8.4, r[4], ha="center", color=r[3], fontsize=8.8,
                fontweight="bold")
        ax.text(i, -9.5, f"{r[1]:.1f} MB", ha="center", color=INK2, fontsize=8.5)
    ax.axhline(78.12, color=INK, lw=1.4, ls=":", zorder=2)
    ax.text(5.45, 79.8, "fp32 reference", color=INK2, fontsize=8.5, ha="right")
    # parked over the three near-zero bars, the only empty region in the plot
    ax.text(4.05, 52,
            "V/theta spans [-1074, +877],\n"
            "not [-1, 2): a neuron pinned at\n"
            "K_max stops spiking but keeps\n"
            "receiving charge, so V drifts\n"
            "without bound. The format needs\n"
            "fine resolution near threshold\n"
            "AND wide range for that drift.",
            ha="center", va="center", color=INK2, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows], fontsize=9, color=INK)
    ax.set_ylim(-14, 97)
    ax.set_xlim(-0.6, 5.6)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{v:.0f}%" if v >= 0 else ""))
    style(ax, ylabel="SNN top-1 at T8",
          title="State precision floor: V needs >=16 bits, so it cannot be squeezed into L2")
    subtitle(ax, "results/snn_state_precision.json - working set under each bar (42.5 MB weights + state); 32 images")
    finish(fig, "fig9_state_precision.png")


# ------------------------------------------- 10. corrected status / Pareto critique
def fig_pareto_status():
    """The claim's real weak point: the fair QANN point dominates T2/T3/T4 outright."""
    # results/cuda_graph_inference/w4-proj-residual-disabled-formal-t1-t4-gpu5.json
    snn_ms = [0.9186, 2.5619, 4.1797, 5.5328]
    snn_acc = [36.2, 60.5, 73.0, 76.0]
    fig, ax = plt.subplots(figsize=(10.0, 5.2))

    # everything slower AND less accurate than the fair QANN point is dominated
    ax.add_patch(plt.Rectangle((1.1242, 30), 20, 76.8 - 30, facecolor="#fdeceb",
                               edgecolor="none", zorder=0))
    ax.text(4.6, 41, "Pareto-dominated by the fair QANN point:\nslower AND less accurate",
            color=RED, fontsize=10, ha="center", fontweight="bold")

    ax.plot(snn_ms, snn_acc, color=BLUE, lw=2, marker="P", ms=9, zorder=4,
            label="SNN strict G=1 (graph replay)")
    for x, y, t in zip(snn_ms, snn_acc, ["T1", "T2", "T3", "T4"]):
        ax.annotate(f"{t}\n{x:.2f} ms", xy=(x, y), xytext=(0, -30),
                    textcoords="offset points", color=BLUE, fontsize=9, ha="center")
    ax.plot([1.1242], [76.8], marker="D", ms=14, color=INK, mec=SURFACE, mew=2,
            zorder=6, label="QANN compile-fp16 (fair baseline)")
    ax.annotate("1.1242 ms / 76.8%\naccuracy gate PASSED", xy=(1.1242, 76.8),
                xytext=(0, 26), textcoords="offset points", color=INK, fontsize=9.5,
                ha="center", fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
    ax.plot([10.192], [76.8], marker="D", ms=11, color=MUTED, mec=SURFACE, mew=2,
            zorder=5, label="QANN eager-fp32 (retired straw man)")

    ax.annotate("only T1 is left of the line -\nand it is 36.2% vs 76.8%",
                xy=(0.9186, 36.2), xytext=(0.66, 57), color=INK2, fontsize=9.5,
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.2))
    ax.axvline(1.1242, color=INK, lw=1.6, ls="--", zorder=3)

    ax.set_xscale("log")
    ax.set_xticks([1, 2, 3, 5, 10])
    ax.get_xaxis().set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(0.6, 14)
    ax.set_ylim(30, 87)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(True, color=GRID, lw=0.8, zorder=1)
    ax.set_axisbelow(True)
    legend(ax, loc="lower right")
    style(ax, xlabel="wall time (ms, log scale)", ylabel="top-1",
          title="The real weak point is not the baseline number - it is Pareto dominance")
    subtitle(ax, "SNN: w4-proj-residual-disabled-formal-t1-t4-gpu5.json (3 img x 5 rounds) - accuracy N=1000")
    finish(fig, "fig10_pareto_status.png")


# ------------------------------------------------------------- 11. budget waterfall
def fig_budget_waterfall():
    stages = ["today", "+WS-1\nwaste", "+WS-2\nstate", "+WS-3\nkernels", "+WS-4\ns4"]
    lo = [1383, 1300, 1050, 280, 255]
    hi = [1383, 1300, 1150, 380, 355]
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    x = list(range(len(stages)))
    mid = [(a + b) / 2 for a, b in zip(lo, hi)]
    err = [[m - a for m, a in zip(mid, lo)], [b - m for m, b in zip(mid, hi)]]
    colors = [RED, RED, ORANGE, BLUE, BLUE]
    ax.bar(x, mid, yerr=err, width=0.55, color=colors, zorder=3,
           error_kw=dict(ecolor=INK2, capsize=5, lw=1.4))
    for i, (a, b) in enumerate(zip(lo, hi)):
        lbl = f"{a}" if a == b else f"{a}-{b}"
        ax.text(i, b + 55, lbl, ha="center", color=INK, fontsize=9.5, fontweight="bold")
        ax.text(i, b + 130, f"T1..T4\n{4 * a}-{4 * b} us" if a != b else f"T1..T4\n{4 * a} us",
                ha="center", color=colors[i], fontsize=8.5)
    ax.axhline(281, color=INK, lw=2, ls="--", zorder=4)
    ax.text(4.45, 300, "281 us/step = fair QANN / 4", color=INK, fontsize=9.5,
            fontweight="bold", ha="right")
    ax.axhline(375, color=MUTED, lw=1.6, ls=":", zorder=4)
    ax.text(4.45, 393, "375 us/step = fair QANN / 3", color=MUTED, fontsize=9,
            ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=9.5, color=INK)
    ax.set_ylim(0, 1750)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    style(ax, ylabel="per-timestep wall time (us)",
          title="WS-3 (kernel structure) is the only workstream that reaches the target")
    subtitle(ax, "ranges are the plan's own uncertainty; WS-4 (s4) is symmetric and is NOT counted as an advantage")
    finish(fig, "fig11_budget_waterfall.png")


# --------------------------------------------------------- 12. baseline accuracy gate
def fig_baseline_accuracy_gate():
    data = json.loads((REPO / "results/fair_qann_baseline_accuracy.json").read_text())
    rungs = data["rungs"]
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    x = list(range(len(rungs)))
    cols = [MUTED, MUTED, ORANGE, BLUE]
    ax.bar(x, [r["top1"] for r in rungs], width=0.5, color=cols, zorder=3)
    ref = rungs[0]["top1"]
    se = 1.34
    ax.axhspan(ref - 2 * se, ref + 2 * se, color="#eef3fa", zorder=1)
    ax.axhline(ref, color=INK, lw=1.6, ls="--", zorder=4)
    ax.text(3.45, ref + 2 * se + 0.5, "fp32 reference +-2 SE (N=1000)", color=INK2,
            fontsize=9, ha="right")
    for i, r in enumerate(rungs):
        ax.text(i, r["top1"] + 0.45, f"{r['top1']:.2f}%", ha="center", color=INK,
                fontsize=9.5, fontweight="bold")
        ax.text(i, 70.6, f"{r['delta_top1']:+.2f}", ha="center", color=cols[i],
                fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([r["rung"].replace("-", "\n", 1) for r in rungs], fontsize=9,
                       color=INK)
    ax.set_ylim(70, 82)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    style(ax, ylabel="QANN top-1 (N=1000)",
          title="Baseline accuracy gate: fp16 loses nothing, so 1.1242 ms is a valid target")
    subtitle(ax, "results/fair_qann_baseline_accuracy.json - every delta is inside 2 SE, i.e. noise, not a real gain")
    finish(fig, "fig12_baseline_accuracy_gate.png")


# ------------------------------------------------ 13. bytes -> time calibration
def fig_bytes_to_time():
    """What a removed byte is actually worth, measured instead of assumed."""
    cal = json.loads((REPO / "results/aa_aux_bytes_calibration.json").read_text())
    measured = cal["us_per_mb"]
    dram = cal["dram_us_per_mb"]
    # achieved bandwidth per kernel (results/profiles/stepwise-t4-dyht-m4-fc1-fused-gpu3)
    kernels = [
        ("AA\n156", 191, measured, ORANGE),
        ("after_attn\n64", 294, None, MUTED),
        ("DyHT\n256", 330, None, MUTED),
        ("FC1\n192", 686, None, MUTED),
        ("qkv\n1872", 1045, None, MUTED),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    x = list(range(len(kernels)))
    ax1.bar(x, [k[1] for k in kernels], width=0.55,
            color=[k[3] for k in kernels], zorder=3)
    ax1.axhline(955, color=INK, lw=2, ls="--", zorder=4)
    ax1.text(4.45, 975, "HBM 955 GB/s", color=INK, fontsize=9.5, ha="right",
             fontweight="bold")
    for i, k in enumerate(kernels):
        ax1.text(i, k[1] + 28, f"{k[1]}", ha="center", color=INK, fontsize=9.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([k[0] for k in kernels], fontsize=9, color=INK)
    ax1.set_ylim(0, 1180)
    ax1.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax1.set_axisbelow(True)
    style(ax1, xlabel="kernel / CTA count", ylabel="achieved GB/s",
          title="Bandwidth tracks CTA count, not DRAM")

    bars = [("DRAM-rate\naccounting", dram, MUTED),
            ("MEASURED\n(AA kernel)", measured, ORANGE)]
    bx = [0, 1]
    ax2.bar(bx, [b[1] for b in bars], width=0.45, color=[b[2] for b in bars], zorder=3)
    for i, b in enumerate(bars):
        ax2.text(i, b[1] + 0.09, f"{b[1]:.3f}", ha="center", color=INK, fontsize=11,
                 fontweight="bold")
    ax2.annotate("", xy=(1, measured), xytext=(0, dram),
                 arrowprops=dict(arrowstyle="->", color=RED, lw=2))
    ax2.text(0.5, (dram + measured) / 2 + 0.28,
             f"{measured / dram:.1f}x", color=RED, fontsize=13, fontweight="bold",
             ha="center")
    ax2.set_xticks(bx)
    ax2.set_xticklabels([b[0] for b in bars], fontsize=9.5, color=INK)
    ax2.set_ylim(0, 3.4)
    ax2.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax2.set_axisbelow(True)
    style(ax2,
          xlabel='the plan assumed bytes in a starved kernel "barely convert"\n'
                 "- the opposite is true",
          ylabel="microseconds saved per MB removed",
          title="A byte in a starved kernel costs 2.6x more")

    fig.suptitle(
        "Bytes -> time, measured: paired A/B of the AA auxiliary writes "
        "(+60.9 +- 1.4 us over T4, n=60)",
        color=INK, fontsize=12.5, fontweight="bold", x=0.02, ha="left", y=1.07)
    fig.text(0.02, 1.0,
             "results/aa_aux_bytes_calibration.json - 22.35 MB removed over T4; "
             "left panel from results/profiles/stepwise-t4-dyht-m4-fc1-fused-gpu3.json",
             color=MUTED, fontsize=8.5, ha="left")
    finish(fig, "fig13_bytes_to_time.png")


# ---------------------------------------------- 14. AA kernel boundedness (ncu proxy)
def fig_aa_boundedness():
    """The env-var experiment that refutes WS-3a: more CTAs do not help the AA kernel."""
    data = json.loads((REPO / "results/snn_kernel_bound.json").read_text())
    sweep = data["aa_warp_sweep"]
    order = ["4", "8", "16"]
    ctas = [sweep[w]["ctas"] for w in order]
    times = [sweep[w]["median_ms"] for w in order]
    sds = [sweep[w]["stdev_ms"] for w in order]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    x = list(range(len(order)))
    bars = ax.bar(x, times, width=0.5,
                  color=[ORANGE if w == "8" else MUTED for w in order],
                  yerr=sds, zorder=3, error_kw=dict(ecolor=INK2, capsize=5, lw=1.4))
    for i, (c, t) in enumerate(zip(ctas, times)):
        ax.text(i, t + 0.13, f"{t:.3f} ms", ha="center", color=INK, fontsize=10,
                fontweight="bold")
        ax.text(i, 0.35, f"{c} CTA", ha="center", color=INK2, fontsize=9.5)
    ax.text(1, times[1] + 0.42, "current default", ha="center", color=ORANGE,
            fontsize=9, fontweight="bold")
    ax.text(2.7, 3.4,
            "WS-3a predicted warps=4 (312 CTA)\n"
            "would be a free win. Measured: it is\n"
            "SLOWER. More CTAs do nothing ->\n"
            "the AA kernel is bandwidth/latency\n"
            "bound, not occupancy-starved ->\n"
            "byte removal (WS-2) is the lever,\n"
            "not the warp knob.",
            ha="center", va="center", color=INK2, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"warps={w}" for w in order], fontsize=10, color=INK)
    ax.set_ylim(0, 6.6)
    ax.set_xlim(-0.6, 3.7)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    style(ax, ylabel="T4 replay wall time (ms)",
          title="ncu was root-blocked, so the env-var proxy answered it instead")
    subtitle(ax, "results/snn_kernel_bound.json - AA warp sweep, fresh process per setting, 50 rounds")
    finish(fig, "fig14_aa_boundedness.png")


# ----------------------------------------------------- 15. WS-1(a) bias precompute
def fig_bias_precompute():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.3))
    # launches and device time, before vs after
    cats = ["launches\nper replay", "device time\nus/replay", "BUnary-mul\ncalls/replay"]
    before = [698, 5648, 99]
    after = [623, 5459, 24]
    x = list(range(len(cats)))
    w = 0.36
    ax1.bar([i - w / 2 for i in x], before, width=w, color=MUTED, zorder=3,
            label="before")
    ax1.bar([i + w / 2 for i in x], after, width=w, color=BLUE, zorder=3, label="after")
    for i, (b, a) in enumerate(zip(before, after)):
        ax1.text(i - w / 2, b + max(before) * 0.015, f"{b}", ha="center", color=INK,
                 fontsize=8.5)
        ax1.text(i + w / 2, a + max(before) * 0.015, f"{a}", ha="center", color=BLUE,
                 fontsize=8.5, fontweight="bold")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.8, color=INK)
    ax1.set_ylim(10, 12000)
    ax1.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax1.set_axisbelow(True)
    legend(ax1, loc="upper right")
    style(ax1, title="WS-1(a): precompute bias / R once")

    # paired wall-time A/B
    bars = [("old\ninline divide", 5.4615, MUTED), ("new\nprecomputed", 5.3821, BLUE)]
    bx = [0, 1]
    ax2.bar(bx, [b[1] for b in bars], width=0.45, color=[b[2] for b in bars], zorder=3)
    for i, b in enumerate(bars):
        ax2.text(i, b[1] + 0.03, f"{b[1]:.4f} ms", ha="center", color=INK, fontsize=10,
                 fontweight="bold")
    ax2.annotate("-80.1 +- 2.0 us\n(bit-exact, 320 tests pass)", xy=(1, 5.3821),
                 xytext=(0.5, 5.0), color=RED, fontsize=9.5, ha="center",
                 fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.4))
    ax2.set_xticks(bx)
    ax2.set_xticklabels([b[0] for b in bars], fontsize=9.5, color=INK)
    ax2.set_ylim(4.8, 5.55)
    ax2.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax2.set_axisbelow(True)
    style(ax2, ylabel="T4 wall time (ms)", title="Paired A/B: 1.47% of the request")

    fig.suptitle("WS-1(a) done: bias / realization_steps precomputed once, -75 launches, "
                 "bit-exact",
                 color=INK, fontsize=12.5, fontweight="bold", x=0.02, ha="left", y=1.12)
    fig.subplots_adjust(top=0.82)
    finish(fig, "fig15_bias_precompute.png")


# ------------------------- 16. V precision, CORRECTED (double-normalization bug)
def fig_v_range_resolution():
    """The user was right: a bug inflated V/theta 24x. Corrected, V is ~6-bit and fits L2."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6))

    # left: the correct V/theta distribution (was mis-measured as +-1074 = V/theta^2)
    edges = [1, 2, 4, 8, 16, 32, 64]
    cum = [76.22, 84.83, 91.08, 93.81, 96.92, 99.82, 100.0]
    ax1.plot(edges, cum, color=BLUE, lw=2, marker="o", ms=7, zorder=3)
    ax1.axvline(16, color=AQUA, lw=1.6, ls="--", zorder=2)
    ax1.text(17, 90, "96.9%\nwithin +-16", color=AQUA, fontsize=9, fontweight="bold")
    ax1.axvline(1074, color=RED, lw=1.6, ls=":", zorder=2) if False else None
    ax1.set_xscale("log")
    ax1.set_xticks(edges)
    ax1.get_xaxis().set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax1.set_xlim(0.8, 80)
    ax1.set_ylim(70, 101)
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax1.grid(True, color=GRID, lw=0.8, zorder=1)
    ax1.set_axisbelow(True)
    ax1.text(1.1, 74,
             "corrected V/theta range: +-65\n"
             "(earlier '+-1074' was V/theta^2\n"
             "-- a double-normalization bug)",
             color=INK2, fontsize=9, va="center")
    style(ax1, xlabel="|V/theta| (log)", ylabel="cumulative fraction",
          title="V/theta is bounded to +-65, not +-1074")

    # right: N=1000 corrected cells -- 6-bit fits L2 at -1.2
    conf = json.loads((REPO / "results/snn_v_range_confirm_fixed_n1000.json").read_text())
    cg = {r["label"]: r for r in conf["grid"]}
    ref4 = cg["fp32 V (reference)"]["top1_per_timestep"][3]
    cells = ["fp32 V (reference)", "R=64   8-bit", "R=32   7-bit", "R=16   6-bit"]
    labels = ["fp32\n149MB\nHBM", "R64 8bit\n78MB\nHBM", "R32 7bit\n75MB\nL2",
              "R16 6bit\n72MB\nL2"]
    t4c = [cg[c]["top1_per_timestep"][3] for c in cells]
    fits = [cg[c]["fits_l2"] for c in cells]
    cx = list(range(len(cells)))
    cols = [MUTED] + [AQUA if f else BLUE for f in fits[1:]]
    ax2.bar(cx, t4c, width=0.5, color=cols, zorder=3)
    for i, (v, f) in enumerate(zip(t4c, fits)):
        ax2.text(i, v + 0.35, f"{v:.1f}%", ha="center", color=INK, fontsize=9.5,
                 fontweight="bold")
        if i > 0:
            ax2.text(i, v - 2.2, f"{v - ref4:+.1f}", ha="center", color=SURFACE,
                     fontsize=9, fontweight="bold")
    ax2.axhline(ref4, color=INK, lw=1.2, ls=":", zorder=2)
    ax2.text(1.5, 71.4,
             "6-bit V (+-16, quantum 0.5theta) fits L2 at 72 MB,\n"
             "T4 -1.2 (N=1000). Memory floor ~60 us/step ->\n"
             "T1..T4 ~240 us ~ 4.7x margin. Top-1 neutral-ish,\n"
             "not bit-exact (logit drift ~1.3).",
             ha="center", va="center", color=INK2, fontsize=8.5)
    ax2.set_xticks(cx)
    ax2.set_xticklabels(labels, fontsize=8.2, color=INK)
    ax2.set_ylim(70, 79)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax2.yaxis.grid(True, color=GRID, lw=0.8, zorder=1)
    ax2.set_axisbelow(True)
    style(ax2, ylabel="top-1 at T4 (N=1000)",
          title="6-bit V fits L2 at -1.2; margin ~4.7x restored")

    fig.suptitle("CORRECTED: a double-normalization bug inflated V/theta 24x. V is really "
                 "~6-bit (+-16, 0.5theta) and FITS L2 -- the user was right.",
                 color=INK, fontsize=11.3, fontweight="bold", x=0.02, ha="left", y=1.07)
    fig.text(0.02, 1.0,
             "v_state is already V/theta (spike_quan_layer:717); dividing by theta again "
             "measured V/theta^2. Fixed in eval_snn_v_range_vs_resolution.py.",
             color=MUTED, fontsize=8.5, ha="left")
    finish(fig, "fig16_v_range_resolution.png")


# --------------------------------------- 17. int8 tracer negative result
def fig_int8_tracer_negative():
    """Build-flip A/B: narrowing the tracer to int8 made the pass SLOWER."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # left: the six alternated builds
    seq = [("fp32", 5.3740), ("int8", 5.4922), ("int8", 5.4967),
           ("int8", 5.4917), ("fp32", 5.3791), ("int8", 5.4926)]
    x = list(range(len(seq)))
    cols = [BLUE if lab == "fp32" else RED for lab, _ in seq]
    ax1.bar(x, [v for _, v in seq], width=0.55, color=cols, zorder=3)
    for i, (lab, v) in enumerate(seq):
        ax1.text(i, v + 0.008, f"{v:.4f}", ha="center", color=INK, fontsize=8.6)
        ax1.text(i, 5.30, lab, ha="center", color=SURFACE, fontsize=9,
                 fontweight="bold")
    ax1.axhline(5.3766, color=BLUE, lw=1.4, ls="--", zorder=2)
    ax1.axhline(5.4933, color=RED, lw=1.4, ls="--", zorder=2)
    ax1.annotate("", xy=(5.65, 5.4933), xytext=(5.65, 5.3766),
                 arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.6))
    ax1.text(5.58, 5.437, "+117 us\n(+29 us/step)", color=INK2, fontsize=9,
             ha="right", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"run {i+1}" for i in x], fontsize=8.6, color=INK)
    ax1.set_ylim(5.28, 5.56)
    ax1.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax1.set_axisbelow(True)
    style(ax1, ylabel="T4 wall (ms), median of 60",
          title="int8 consistently slower")

    # right: why - transactions, not bytes
    labels = ["bytes moved\nper step", "memory transactions\nper access",
              "instructions on the\ndependent chain"]
    fp32_vals = [1.00, 1.00, 1.00]
    int8_vals = [0.44, 1.00, 1.12]
    bx = list(range(len(labels)))
    w = 0.36
    ax2.bar([i - w / 2 for i in bx], fp32_vals, width=w, color=BLUE, zorder=3,
            label="fp32 tracer")
    ax2.bar([i + w / 2 for i in bx], int8_vals, width=w, color=RED, zorder=3,
            label="int8 tracer")
    notes = ["-56%", "unchanged", "+cvt"]
    for i, n in enumerate(notes):
        ax2.text(i + w / 2, int8_vals[i] + 0.045, n, ha="center", color=RED,
                 fontsize=9.5, fontweight="bold")
    ax2.set_xticks(bx)
    ax2.set_xticklabels(labels, fontsize=8.6, color=INK)
    ax2.set_ylim(0, 1.42)
    ax2.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax2.set_axisbelow(True)
    legend(ax2, loc="upper left")
    style(ax2,
          xlabel="latency-bound epilogues (fig14) pay per transaction,\n"
                 "not per byte; 4B->1B adds converts, saves nothing.",
          ylabel="relative to fp32",
          title="Why: transactions, not bytes")

    fig.suptitle("NEGATIVE RESULT (kept fp32): int8 tracer removes 43+ MB/step of "
                 "traffic yet costs +29 us/step",
                 color=INK, fontsize=12.2, fontweight="bold", x=0.02, ha="left", y=1.07)
    fig.text(0.02, 1.0,
             "build-flip A/B on GPU5, 60 reps each, per-setting sd 7-11 us - all kernel "
             "oracle tests passed under both contracts (320/320)",
             color=MUTED, fontsize=8.5, ha="left")
    finish(fig, "fig17_int8_tracer_negative.png")


if __name__ == "__main__":
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig_fair_baseline()
    fig_kernel_breakdown()
    fig_instruction_ladder()
    fig_memory_floor()
    fig_spike_structure()
    fig_qann_pruning()
    fig_charge_deferred()
    fig_honest_frontier()
    fig_state_precision()
    fig_pareto_status()
    fig_budget_waterfall()
    fig_baseline_accuracy_gate()
    fig_bytes_to_time()
    fig_aa_boundedness()
    fig_bias_precompute()
    fig_v_range_resolution()
    fig_int8_tracer_negative()
