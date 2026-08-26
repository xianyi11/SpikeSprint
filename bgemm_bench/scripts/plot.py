#!/usr/bin/env python3
"""Plot sparsity-sweep results: time & speedup vs sparsity per kernel."""
import sys
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV = sys.argv[1] if len(sys.argv) > 1 else "results/sweep.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results"

SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
# entity -> (label, color, linestyle, marker); colors validated (dataviz)
SERIES = {
    "gemm_fp16_tc":            ("cuBLAS HGEMM fp16",        "#2a78d6", "-",  "o"),
    "gemm_int8_tc":            ("cuBLAS INT8 s8s32",        "#eb6834", "-",  "s"),
    "spmm_csr_fp16":           ("cuSPARSE SpMM csr",        "#1baf7a", "-",  "D"),
    "spmm_24_fp16_tc":         ("cuSPARSELt 2:4 fp16",      "#4a3aa7", "-",  "v"),
    "bgemm_b1_tc_sparse":      ("BGEMM b1 sparse s32",      "#e87ba4", "-",  "P"),
    "bgemm_b1_tc_sparse_fused":("BGEMM b1 sparse fused u1", "#e87ba4", "--", "X"),
    "bgemm_b1_tc":             ("BGEMM b1 dense s32",       "#008300", "-",  "o"),
    "bgemm_b1_tc_fused":       ("BGEMM b1 dense fused u1",  "#008300", "--", "^"),
}
XTICKS = [0.0, 0.5, 0.75, 0.9, 0.95, 0.98, 0.99]


def style_ax(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.grid(axis="y", color="#e4e3df", lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=8)


def xpos(s):  # spread the high-sparsity tail: x = 1 - s on inverted log axis
    return [max(1.0 - v, 0.008) for v in s]


def facet_plot(df, M, value, ylabel, fname, title):
    acts, pats = ["binary", "ternary"], ["random", "colblock"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    for r, act in enumerate(acts):
        for c, pat in enumerate(pats):
            ax = axes[r][c]
            style_ax(ax)
            sub = df[(df.M == M) & (df.act == act) & (df.pattern == pat)]
            for k, (lab, col, ls, mk) in SERIES.items():
                s = sub[sub.kernel == k].sort_values("s_target")
                if s.empty:
                    continue
                ax.plot(xpos(s.s_target), s[value], ls, color=col, marker=mk,
                        ms=4.5, lw=1.8, label=lab, markeredgecolor=SURFACE,
                        markeredgewidth=0.5)
            ax.set_xscale("log")
            ax.invert_xaxis()
            ax.set_yscale("log")
            ax.set_xticks(xpos(XTICKS))
            ax.set_xticklabels([f"{v:.0%}" for v in XTICKS])
            ax.minorticks_off()
            ax.set_title(f"{act} act · {pat} pattern", fontsize=10, color=INK,
                         pad=6)
            if r == 1:
                ax.set_xlabel("activation sparsity (zero fraction)",
                              fontsize=9, color=INK2)
            if c == 0:
                ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle(title, fontsize=12, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    path = os.path.join(OUT, fname)
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def main():
    df = pd.read_csv(CSV)
    df = df[df.kernel != "pack_act_f16_to_b1"].copy()
    # speedup vs the HGEMM baseline of the same config
    base = df[df.kernel == "gemm_fp16_tc"][
        ["act", "pattern", "s_target", "M", "N", "K", "ms_median"]
    ].rename(columns={"ms_median": "ms_base"})
    df = df.merge(base, on=["act", "pattern", "s_target", "M", "N", "K"],
                  how="left")
    df["speedup"] = df.ms_base / df.ms_median

    for M in sorted(df.M.unique()):
        K = df[df.M == M].K.iloc[0]
        N = df[df.M == M].N.iloc[0]
        shape = f"{M}x{N}x{K}"
        facet_plot(df, M, "ms_median", "median time (ms, log)",
                   f"fig_time_{M}.png",
                   f"Activation-vs-FP16-weight GEMM · {shape} · RTX 4090 (sm_89)")
        facet_plot(df, M, "speedup", "speedup vs cuBLAS HGEMM (log)",
                   f"fig_speedup_{M}.png",
                   f"Speedup over dense fp16 GEMM · {shape} · RTX 4090 (sm_89)")

    # console summary at the SNN-typical operating point
    for M in sorted(df.M.unique()):
        print(f"\n== speedup vs HGEMM at s=0.90, M={M} ==")
        sub = df[(df.M == M) & (df.s_target == 0.90)]
        piv = sub.pivot_table(index="kernel", columns=["act", "pattern"],
                              values="speedup")
        print(piv.round(2).to_string())


if __name__ == "__main__":
    main()
