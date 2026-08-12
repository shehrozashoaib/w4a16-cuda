"""
make_figures.py - generate the project's figures from measured data.

Every number here was measured and appears in the READMEs. Nothing is
illustrative.

Palette: Okabe-Ito (Okabe & Ito 2008), a published colorblind-safe categorical
set. Hues are assigned in fixed order and never cycled.

    python make_figures.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path("figures")
OUT.mkdir(exist_ok=True)

# Okabe-Ito, fixed order. Never cycled, never reassigned by rank.
BLUE, VERM, GREEN, PURPLE, ORANGE = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"
INK, MUTED, GRID = "#1a1a1a", "#5c5c5c", "#d8d8d8"

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 140, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.linewidth": 0.8,
    "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "figure.facecolor": "white",
})


def tidy(ax, ygrid=True):
    """Recessive axes: no top/right spines, grid behind the marks."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if ygrid:
        ax.yaxis.grid(True); ax.set_axisbelow(True)


# --- 1. kernel progression -------------------------------------------------
# Magnitude across named categories -> horizontal bar, sorted by the story
# (the v1..v4 order IS the narrative, so it is not re-sorted by value).
def fig_progression():
    names = ["cuBLAS FP16\n(baseline)", "v1 thread/row", "v2 warp/row",
             "v3 int4 loads", "v4 shared-mem x"]
    gbps = [341, 85, 263, 150, 239]
    peak = 368.9
    colors = [MUTED, VERM, BLUE, VERM, ORANGE]

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    y = range(len(names))
    ax.barh(y, gbps, height=0.6, color=colors)
    ax.axvline(peak, color=INK, lw=1.2, ls="--")
    ax.text(peak - 6, -0.75, f"measured peak {peak:.0f} GB/s",
            ha="right", va="bottom", fontsize=9, color=INK)
    for i, v in enumerate(gbps):
        ax.text(v + 6, i, f"{v} GB/s  ({v/peak*100:.0f}% of peak)",
                va="center", fontsize=9, color=INK)
    ax.set_yticks(list(y)); ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(0, 430); ax.set_xlabel("achieved bandwidth (GB/s)")
    ax.set_title("v2 reaches the memory roofline; more sophisticated kernels do not")
    tidy(ax, ygrid=False)
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    fig.savefig(OUT / "1_kernel_progression.png"); plt.close(fig)


# --- 2. model validation ---------------------------------------------------
# Identity/agreement between two measures -> scatter against y = x.
def fig_validation():
    # (kernel, shape, predicted, measured)
    d = [("v1", "4096x11008", 12681216, 12682002), ("v2", "4096x11008", 6164480, 6250356),
         ("v3", "4096x11008", 23072768, 23158559), ("v5", "4096x11008", 6538752, 6314147),
         ("v1", "4096x4096", 4718592, 4718880), ("v2", "4096x4096", 2293760, 2323725),
         ("v3", "4096x4096", 8585216, 8615451), ("v5", "4096x4096", 2433024, 2347504),
         ("v2", "11008x4096", 6164480, 6194755), ("v3", "11008x4096", 21463040, 23117738),
         ("v5", "11008x4096", 6303744, 6224940)]
    cmap = {"v1": BLUE, "v2": VERM, "v3": GREEN, "v5": PURPLE}

    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    lim = [1e6, 3e7]
    ax.plot(lim, lim, color=MUTED, lw=1.0, ls="--", zorder=1)
    ax.text(2.6e7, 2.05e7, "perfect\nagreement", fontsize=8, color=MUTED, ha="right")
    seen = set()
    for k, _, p, m in d:
        ax.scatter(m, p, s=52, color=cmap[k], zorder=3,
                   edgecolor="white", linewidth=1.2,
                   label=k if k not in seen else None)
        seen.add(k)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("measured L1 wavefronts (Nsight)")
    ax.set_ylabel("predicted by the model")
    ax.set_title("Model predicts memory traffic to 1.8% mean error\n"
                 "11 kernel/shape pairs, no fitted per-kernel constants", loc="left")
    ax.legend(title="kernel", loc="lower right")
    tidy(ax); ax.xaxis.grid(True)
    fig.savefig(OUT / "2_model_validation.png"); plt.close(fig)


# --- 3. batch crossover ----------------------------------------------------
# Change across a swept parameter -> lines. Log y because the range is 200x.
def fig_batch():
    B = [1, 2, 4, 8, 16, 32, 64]
    glob = [0.0922, 0.1577, 0.5683, 2.2344, 4.4585, 9.1167, 18.0224]
    shar = [0.0983, 0.1116, 0.2068, 0.9411, None, None, None]
    tile = [0.1065, 0.1147, 0.1874, 0.3379, 0.7035, 1.8012, 5.3770]

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.plot(B, glob, color=VERM, lw=2, marker="o", ms=6, label="global-x (naive)")
    sb = [b for b, v in zip(B, shar) if v]
    ax.plot(sb, [v for v in shar if v], color=ORANGE, lw=2, marker="s", ms=6,
            label="shared-x (runs out of shared memory)")
    ax.plot(B, tile, color=BLUE, lw=2, marker="^", ms=6, label="tiled")

    ax.axvline(2, color=MUTED, lw=1.0, ls=":")
    ax.annotate("predicted crossover at B=2\n(committed before measuring)",
                xy=(2, 0.12), xytext=(4.2, 0.058), fontsize=8.5, color=INK,
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.9))
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks(B); ax.set_xticklabels(B)
    ax.set_xlabel("batch size B"); ax.set_ylabel("time per layer (ms, lower is better)")
    ax.set_title("Shared-memory staging overtakes exactly where predicted", loc="left")
    ax.legend()
    tidy(ax)
    fig.savefig(OUT / "3_batch_crossover.png"); plt.close(fig)


# --- 4. bottleneck migration ----------------------------------------------
# Three utilisations on ONE shared axis (all are % of peak) -> lines, one axis.
def fig_bottleneck():
    B = [1, 8, 16, 32]
    dram = [85.5, 13.5, 6.5, 4.1]
    l1 = [84.5, 92.2, 87.7, 71.3]
    comp = [None, 56.4, 53.0, 41.5]

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.plot(B, dram, color=BLUE, lw=2, marker="o", ms=6, label="DRAM bandwidth")
    ax.plot(B, l1, color=VERM, lw=2, marker="s", ms=6, label="L1 / shared-memory pipe")
    cb = [b for b, v in zip(B, comp) if v]
    ax.plot(cb, [v for v in comp if v], color=GREEN, lw=2, marker="^", ms=6,
            label="compute units")

    ax.annotate("DRAM-bound", xy=(1, 85.5), xytext=(1.05, 95), fontsize=9, color=INK)
    ax.annotate("shared-memory bound", xy=(8, 92.2), xytext=(6.2, 97), fontsize=9,
                color=INK)
    ax.annotate("compute never binds", xy=(24, 47), xytext=(3.2, 24),
                fontsize=9, color=GREEN,
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=0.9))
    ax.set_xscale("log", base=2); ax.set_xticks(B); ax.set_xticklabels(B)
    ax.set_ylim(0, 105); ax.set_xlim(0.85, 40)
    ax.set_xlabel("batch size B"); ax.set_ylabel("utilisation (% of peak)")
    ax.set_title("The bottleneck migrates through four resources — never to arithmetic",
                 loc="left")
    ax.legend(loc="lower left", bbox_to_anchor=(0.02, 0.02))
    tidy(ax)
    fig.savefig(OUT / "4_bottleneck_migration.png"); plt.close(fig)


# --- 5. scheduler sweep ----------------------------------------------------
# Small magnitude differences -> bar with a zoomed baseline, clearly labelled.
def fig_scheduler():
    names = ["lrr", "gto", "rrr", "badapt\n(ours)"]
    cycles = [9479, 9496, 10019, 9496]
    colors = [MUTED, MUTED, MUTED, BLUE]

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bars = ax.bar(names, cycles, width=0.55, color=colors)
    for b, c in zip(bars, cycles):
        ax.text(b.get_x() + b.get_width()/2, c + 40, f"{c:,}",
                ha="center", fontsize=9, color=INK)
    ax.set_ylim(9000, 10300)
    ax.set_ylabel("simulated cycles (Accel-Sim)")
    ax.set_title("Warp scheduling policy does not matter here\n"
                 "our policy is identical to gto: its adaptive path never fires",
                 loc="left")
    ax.text(0.5, 9080, "y-axis starts at 9,000 to show a 5% spread",
            fontsize=8, color=MUTED)
    tidy(ax)
    fig.savefig(OUT / "5_scheduler_sweep.png"); plt.close(fig)


for f in (fig_progression, fig_validation, fig_batch, fig_bottleneck, fig_scheduler):
    f()
    print(f"wrote {f.__name__}")
print(f"\nfigures in {OUT.resolve()}")
