"""Reproduce all revised publication figures from compact summary JSONs in data/.

Runs on CPU in ~3 seconds with only numpy + matplotlib:
    python3 scripts/generate_figures.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
OUT = REPO / "paper" / "figures"

BLUE, ORANGE, TEAL, GRAY, PURPLE, RED = (
    "#2a78d6",
    "#eb6834",
    "#1b9e77",
    "#7c7b77",
    "#7570b3",
    "#c93b3b",
)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 8.8,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})


def load_all() -> dict[str, dict[str, Any]]:
    names = {
        "core": "fair_core_and_nfds.json",
        "dose": "fair_dose_sweep.json",
        "rich": "fair_richness_and_horizon.json",
        "iid": "fair_iid_noise_and_limits.json",
        "corr": "fair_correlated_noise.json",
        "bracket": "fair_ou_bracket.json",
        "opt": "fair_monomorphic_opt.json",
        "gen": "generality.json",
    }
    return {k: json.loads((DATA / fn).read_text(encoding="utf-8")) for k, fn in names.items()}


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def ci_half(block: dict[str, Any]) -> float:
    ci = block.get("ci95")
    return 0.5 * (ci[1] - ci[0]) if ci else 0.0


def boot_ratio(a: list[float], b: list[float], seed: int = 123, n_boot: int = 20_000) -> tuple[float, float, float]:
    aa, bb = np.asarray(a, float), np.asarray(b, float)
    r = float(np.mean(aa) / np.mean(bb))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(aa), size=(n_boot, len(aa)))
    bs = np.mean(aa[idx], axis=1) / np.mean(bb[idx], axis=1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return r, float(lo), float(hi)


def make_fig_system() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel A: V0.2 sensorimotor geometry
    ax1.set_xlim(-1.2, 11.2)
    ax1.set_ylim(-4.6, 5.2)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title("A. Fair-V0.2 bilateral olfactory forager", fontsize=9, loc="left")

    fx, fy = 8.4, 1.6
    for rad, alpha in [(3.4, 0.08), (2.3, 0.14), (1.35, 0.22)]:
        ax1.add_patch(mpatches.Circle((fx, fy), rad, color=TEAL, alpha=alpha, lw=0))
    ax1.add_patch(mpatches.Circle((fx, fy), 0.75, fill=False, edgecolor=TEAL, linestyle="--", lw=1.0))
    ax1.scatter([fx], [fy], color=TEAL, s=55, zorder=5)
    ax1.text(fx, fy - 1.35, "Food ($r_{\\mathrm{eat}}=2$)\n$\\sigma_{\\mathrm{smell}}=10$", ha="center", va="top", fontsize=7.2, color=TEAL)

    ax_x, ax_y = 2.0, 0.0
    ang = math.radians(15)
    d_s = 3.2
    ax1.add_patch(mpatches.Circle((ax_x, ax_y), 0.45, color=BLUE, zorder=5))
    ax1.annotate(
        "",
        xy=(ax_x + 2.2 * math.cos(ang), ax_y + 2.2 * math.sin(ang)),
        xytext=(ax_x, ax_y),
        arrowprops=dict(arrowstyle="->", color=INK, lw=1.2),
    )
    for sgn, lbl, dy in [(+1, "$S_L$ (+30°)", 0.45), (-1, "$S_R$ (−30°)", -0.7)]:
        sa = ang + sgn * math.radians(30)
        sx, sy = ax_x + d_s * math.cos(sa), ax_y + d_s * math.sin(sa)
        ax1.plot([ax_x, sx], [ax_y, sy], color=INK2, lw=0.9, ls=":")
        ax1.scatter([sx], [sy], color=ORANGE, s=28, zorder=6)
        ax1.text(sx + 0.2, sy + dy, lbl, fontsize=7.4, color=INK)

    ax1.text(
        5.0,
        -3.55,
        "$\\Delta\\theta = \\theta_{\\max}\\tanh(w_L S_L + w_R S_R + b + \\varepsilon_t)$\n"
        "$v = v_{\\max}\\,\\sigma(g_v),\\;\\mathrm{burn}=0.5+0.5v$",
        ha="center",
        va="center",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f7f5", edgecolor=GRID),
    )

    # Panel B: Scramble-interference contrast
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 5.4)
    ax2.axis("off")
    ax2.set_title("B. Scramble interference vs. coherent de-synchronization", fontsize=9, loc="left")

    ax2.add_patch(mpatches.FancyBboxPatch((0.15, 2.95), 9.7, 2.15, boxstyle="round,pad=0.12", facecolor="#fff7f4", edgecolor="#f2c4b3", lw=0.9))
    ax2.text(0.42, 4.78, "Frozen clones ($b=0$): 27.5% contested, $N=77.2$", fontsize=7.2, fontweight="bold", color=ORANGE)
    ax2.scatter([8.7], [3.95], color=TEAL, s=60, zorder=5)
    for y0 in (3.25, 3.95, 4.45):
        t = np.linspace(0, 1, 40)
        xs = 0.8 + 7.5 * t
        ys = y0 + (3.95 - y0) * (1 - np.exp(-3.2 * t))
        ax2.plot(xs, ys, color=ORANGE, lw=1.35, alpha=0.85)
        ax2.scatter([0.8], [y0], color=ORANGE, s=18)

    ax2.add_patch(mpatches.FancyBboxPatch((0.15, 0.25), 9.7, 2.35, boxstyle="round,pad=0.12", facecolor="#f4f8ff", edgecolor="#b8d0f2", lw=0.9))
    ax2.text(0.42, 2.28, "Diverse population (fair V0.2): 15.7% contested, $N=217.2$", fontsize=7.1, fontweight="bold", color=BLUE)
    for fx2, fy2 in [(5.5, 1.9), (8.7, 1.35), (6.8, 0.68)]:
        ax2.scatter([fx2], [fy2], color=TEAL, s=48, zorder=5)
    for (y0, bend, col) in [(1.7, 0.48, BLUE), (1.2, -0.05, TEAL), (0.7, -0.45, PURPLE)]:
        t = np.linspace(0, 1, 40)
        xs = 0.8 + 7.4 * t
        ys = np.clip(y0 + bend * np.sin(math.pi * t) + 0.15 * bend * t, 0.45, 2.1)
        ax2.plot(xs, ys, color=col, lw=1.4)
        ax2.scatter([0.8], [y0], color=col, s=18)

    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_system")


def make_fig_dose(data: dict[str, dict[str, Any]]) -> None:
    c = data["dose"]["conditions"]
    sigmas = [0.00, 0.02, 0.05, 0.10, 0.20]
    keys = ["dose_sigma_0p00", "dose_sigma_0p02", "dose_sigma_0p05", "dose_sigma_0p10", "dose_sigma_0p20"]
    ns = [c[k]["n_tail"]["mean"] for k in keys]
    n_err = [ci_half(c[k]["n_tail"]) for k in keys]
    g_surv = [c[k]["g_surv_final"]["mean"] for k in keys]
    df10 = [c[k]["func_eff_richness_l010"]["mean"] for k in keys]
    df25 = [c[k]["func_eff_richness_l025"]["mean"] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.95))

    # Panel A: Carrying capacity vs sigma_mut (fair V0.2)
    ax1.errorbar(sigmas, ns, yerr=n_err, color=BLUE, marker="o", ms=5.5, lw=1.8, capsize=3)
    ax1.axhline(data["opt"]["conditions"]["baseline_opt_mono"]["n_tail"]["mean"], color=GRAY, ls="--", lw=1.0,
                label="4-gene opt. mono ($N=146.7$)")
    ax1.annotate("92% of gain\nat $\\sigma_{\\mathrm{mut}}=0.02$", xy=(0.02, ns[1]), xytext=(0.06, 178),
                 fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
    ax1.set_xlabel("Mutation scale $\\sigma_{\\mathrm{mut}}$ (fair V0.2, 8 seeds)")
    ax1.set_ylabel("Equilibrium carrying capacity $N$")
    ax1.set_title("A. Rapid saturation of carrying capacity", fontsize=9, loc="left")
    ax1.set_ylim(60, 232)
    ax1.grid(axis="y", color=GRID, lw=0.6)
    ax1.legend(frameon=False, fontsize=7.5, loc="lower right")

    # Panel B: Genotypic count vs functional diversity (fixes reviewer critique visually)
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    l1 = ax2.plot(sigmas, df10, color=TEAL, marker="s", ms=5.2, lw=1.8, label="Functional $^1D^Z$ ($\\ell=0.10$)")
    l2 = ax2.plot(sigmas, df25, color=PURPLE, marker="^", ms=5.0, lw=1.5, ls="--", label="Functional $^1D^Z$ ($\\ell=0.25$)")
    l3 = ax2_r.plot(sigmas, g_surv, color=ORANGE, marker="o", ms=4.5, lw=1.4, ls=":", label="Genotypic count $G_{\\mathrm{surv}}$ (right)")

    ax2.set_xlabel("Mutation scale $\\sigma_{\\mathrm{mut}}$")
    ax2.set_ylabel("Effective functional richness $^1D^Z$", color=TEAL)
    ax2_r.set_ylabel("Unique rounded genotypes $G_{\\mathrm{surv}}$", color=ORANGE)
    ax2.set_title("B. Functional vs. genotypic diversity", fontsize=9, loc="left")
    ax2.set_ylim(0, 17.5)
    ax2_r.set_ylim(0, 260)
    ax2.grid(axis="y", color=GRID, lw=0.6)
    lines = l1 + l2 + l3
    ax2.legend(lines, [l.get_label() for l in lines], frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID, fontsize=6.9, loc="center right")

    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_dose")


def make_fig_stationarity(data: dict[str, dict[str, Any]]) -> None:
    core = data["core"]["conditions"]
    opt = data["opt"]["conditions"]
    rich = data["rich"]["conditions"]
    corr = data["corr"]["conditions"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Fair-V0.2 baseline trajectories (0..800k steps)
    series = [
        (corr["ou_tau_5_sigma_4p5"], "OU noise ($\\tau_c=5,\\,\\sigma=4.5$)", RED, "-"),
        (rich["frozen_dev_pool"], "Dev. full pool ($\\sigma_{\\mathrm{mut}}=0$)", TEAL, "--"),
        (core["mutating"], "Mutating ($\\sigma_{\\mathrm{mut}}=0.1$)", BLUE, "-"),
        (rich["frozen_k64_heritable"], "Heritable $K=64$ ($\\sigma_{\\mathrm{mut}}=0$)", PURPLE, "-."),
        (opt["baseline_opt_mono"], "4-gene opt. mono", "#444444", "-"),
        (core["two_morph_frozen"], "Two-morph frozen", ORANGE, ":"),
        (core["frozen_reduced"], "Frozen clone ($b=0$)", GRAY, "-"),
    ]
    for cond_obj, lbl, col, ls in series:
        ts = cond_obj["timeseries"]
        x = np.asarray(ts["step"], float) / 1000.0
        y = np.asarray(ts["n_mean"], float)
        sd = np.asarray(ts["n_sd"], float)
        ax1.plot(x, y, color=col, ls=ls, lw=1.45, label=lbl)
        ax1.fill_between(x, y - sd, y + sd, color=col, alpha=0.10, lw=0)

    ax1.axvspan(700, 800, color="#ecebe7", alpha=0.7, zorder=0)
    ax1.text(750, 66, "Tail\nwindow", ha="center", va="bottom", fontsize=7.0, color=INK2)
    ax1.set_xlabel("Simulation step ($\\times 10^3$)")
    ax1.set_ylabel("Population size $N(t)$")
    ax1.set_title("A. Fair-V0.2 baseline stationarity (8 seeds, mean ± SD)", fontsize=8.9, loc="left")
    ax1.set_xlim(0, 800)
    ax1.set_ylim(60, 240)
    ax1.grid(axis="y", color=GRID, lw=0.6)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID, fontsize=6.4, ncol=2, loc="lower left", bbox_to_anchor=(0.01, 0.14))

    # Panel B: Abundant regrow=3 non-stationary speed-reduction drift vs stationary opt_mono
    ts_m = opt["regrow3_mutating_ts"]["timeseries"]
    ts_o = opt["regrow3_opt_mono"]["timeseries"]
    xm = np.asarray(ts_m["step"], float) / 1000.0
    ym = np.asarray(ts_m["n_mean"], float)
    sdm = np.asarray(ts_m["n_sd"], float)
    xo = np.asarray(ts_o["step"], float) / 1000.0
    yo = np.asarray(ts_o["n_mean"], float)
    sdo = np.asarray(ts_o["n_sd"], float)

    ax2.plot(xm, ym, color=BLUE, lw=1.6, label="Mutating $\\tau=3$ (drift $+26.3$/100k)")
    ax2.fill_between(xm, ym - sdm, ym + sdm, color=BLUE, alpha=0.14, lw=0)
    ax2.plot(xo, yo, color=ORANGE, lw=1.5, ls="--", label="4-gene opt. mono (stationary)")
    ax2.fill_between(xo, yo - sdo, yo + sdo, color=ORANGE, alpha=0.14, lw=0)
    ax2.axvspan(700, 800, color="#ecebe7", alpha=0.7, zorder=0)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    bm = np.asarray(ts_m["burn_mean"], float)
    ax2_r.plot(xm, bm, color=TEAL, lw=1.2, ls=":", label="Mutating burn/agent (right)")
    ax2_r.set_ylabel("Burn / agent", color=TEAL)
    ax2_r.set_ylim(1.0, 1.65)

    ax2.set_xlabel("Simulation step ($\\times 10^3$)")
    ax2.set_ylabel("Population size $N(t)$")
    ax2.set_title("B. Non-stationary drift in abundant $\\tau=3$", fontsize=8.9, loc="left")
    ax2.set_xlim(0, 800)
    ax2.set_ylim(80, 620)
    ax2.grid(axis="y", color=GRID, lw=0.6)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, frameon=False, fontsize=6.7, loc="upper left")

    fig.tight_layout(w_pad=1.4)
    save(fig, "fig_stationarity")


def make_fig_nfds(data: dict[str, dict[str, Any]]) -> None:
    c = data["core"]["conditions"]
    seeds = c["two_morph_frozen"]["seeds"]
    s50 = np.asarray(c["two_morph_frozen"]["pos_share_tail_values"], float)
    s10 = np.asarray(c["nfds_init_10pct_pos"]["pos_share_tail_values"], float)
    s90 = np.asarray(c["nfds_init_90pct_pos"]["pos_share_tail_values"], float)
    r = float(np.corrcoef(s10, s90)[0, 1])
    max_d = float(np.max(np.abs(s10 - s90)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85), gridspec_kw={"width_ratios": [1.3, 1.0]})

    x = np.arange(len(seeds))
    ax1.scatter(x, s50, color=GRAY, s=55, marker="o", label="50% init (fair)", zorder=3)
    ax1.scatter(x - 0.14, s10, color=BLUE, s=42, marker="^", label="10% pos init", zorder=4)
    ax1.scatter(x + 0.14, s90, color=ORANGE, s=42, marker="v", label="90% pos init", zorder=4)
    ax1.axhline(0.10, color=BLUE, ls=":", lw=0.8, alpha=0.55)
    ax1.axhline(0.90, color=ORANGE, ls=":", lw=0.8, alpha=0.55)
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(s) for s in seeds], fontsize=7.8)
    ax1.set_xlabel("Paired seed")
    ax1.set_ylabel("Tail positive-morph share")
    ax1.set_ylim(0.05, 0.95)
    ax1.set_title("A. Fair-V0.2 invasion from rarity (8/8 seeds)", fontsize=9, loc="left")
    ax1.grid(axis="y", color=GRID, lw=0.6)
    ax1.legend(frameon=False, fontsize=7.3, loc="upper right", ncol=3)

    ax2.plot([0.35, 0.70], [0.35, 0.70], color=GRAY, ls="--", lw=1.0)
    ax2.scatter(s10, s90, color=TEAL, s=48, zorder=4)
    ax2.set_xlabel("Equilibrium share from 10% start")
    ax2.set_ylabel("Equilibrium share from 90% start")
    ax2.set_xlim(0.36, 0.67)
    ax2.set_ylim(0.36, 0.67)
    ax2.set_aspect("equal")
    ax2.set_title("B. Path-independent NFDS agreement", fontsize=9, loc="left")
    ax2.grid(color=GRID, lw=0.6)
    ax2.text(0.38, 0.635, f"$r = {r:.4f}$\n$\\max|\\Delta| = {max_d:.3f}$", fontsize=8.0,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#f7f7f5", edgecolor=GRID))

    fig.tight_layout(w_pad=1.4)
    save(fig, "fig_nfds")


def make_fig_richness(data: dict[str, dict[str, Any]]) -> None:
    core = data["core"]["conditions"]
    rich = data["rich"]["conditions"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.0))

    # Panel A: Carrying capacity vs functional richness ^1D^Z (fair V0.2)
    pts = [
        ("Clone", core["frozen_reduced"], GRAY, "o"),
        ("2-morph", core["two_morph_frozen"], ORANGE, "o"),
        ("K=4", rich["frozen_k4_heritable"], BLUE, "o"),
        ("K=8", rich["frozen_k8_heritable"], BLUE, "o"),
        ("K=16", rich["frozen_k16_heritable"], BLUE, "o"),
        ("K=64", rich["frozen_k64_heritable"], BLUE, "o"),
        ("Dev pool", rich["frozen_dev_pool"], TEAL, "D"),
        ("Mutating", core["mutating"], PURPLE, "s"),
    ]
    herit_x, herit_y = [], []
    for lbl, obj, col, mk in pts:
        df = obj["func_eff_richness_l010"]["mean"]
        n = obj["n_tail"]["mean"]
        err = ci_half(obj["n_tail"])
        if lbl in ("Clone", "2-morph", "K=4", "K=8", "K=16", "K=64"):
            herit_x.append(df)
            herit_y.append(n)
        ax1.errorbar([df], [n], yerr=[err], color=col, marker=mk, ms=6.0, capsize=2.8, zorder=4)
        dx, dy = 0.25, -5.0
        if lbl == "K=8":
            dx, dy = -0.35, -13.0
        elif lbl == "K=16":
            dx, dy = 0.3, -10.0
        elif lbl == "K=64":
            dx, dy = 0.35, 3.0
        elif lbl == "Dev pool":
            dx, dy = -2.8, 5.5
        elif lbl == "Mutating":
            dx, dy = -2.5, -13.5
        elif lbl == "Clone":
            dx, dy = 0.35, 1.5
        ax1.text(df + dx, n + dy, lbl, fontsize=7.2, color=col, fontweight="bold" if lbl in ("Dev pool", "Mutating") else "normal")

    ax1.plot(herit_x, herit_y, color=BLUE, lw=1.4, alpha=0.7, zorder=2)
    ax1.set_xlabel("Functional policy richness $^1D^Z$ ($\\ell=0.10$, fair V0.2)")
    ax1.set_ylabel("Equilibrium carrying capacity $N$")
    ax1.set_title("A. Carrying capacity vs. functional diversity", fontsize=9, loc="left")
    ax1.set_xlim(0.5, 14.0)
    ax1.set_ylim(68, 232)
    ax1.grid(color=GRID, lw=0.6)

    # Panel B: 3.2M-step long-horizon finite-horizon diversity erosion (K=64 heritable)
    traj = rich["frozen_k64_heritable_3p2m"]["div_trajectory"]
    steps_m = np.asarray([pt["step"] / 1e6 for pt in traj], float)
    g_mean = np.asarray([pt["g_surv_final"]["mean"] for pt in traj], float)
    g_sd = np.asarray([pt["g_surv_final"]["sd"] for pt in traj], float)
    df_mean = np.asarray([pt["func_eff_richness_l010"]["mean"] for pt in traj], float)
    df_sd = np.asarray([pt["func_eff_richness_l010"]["sd"] for pt in traj], float)

    # Skip step 0 (64) on linear y-axis or use log-ish / clipped view? Use log2/semilog-y to show 64 -> 9.8 -> 6.75 cleanly!
    ax2.plot(steps_m, g_mean, color=BLUE, lw=1.7, marker="o", ms=3.0, markevery=4, label="Surviving genotypes $G_{\\mathrm{surv}}(t)$")
    ax2.fill_between(steps_m, np.maximum(g_mean - g_sd, 1.0), g_mean + g_sd, color=BLUE, alpha=0.14, lw=0)
    ax2.plot(steps_m, df_mean, color=TEAL, lw=1.7, ls="--", marker="s", ms=3.0, markevery=4, label="Functional richness $^1D^Z(t)$")
    ax2.fill_between(steps_m, np.maximum(df_mean - df_sd, 1.0), df_mean + df_sd, color=TEAL, alpha=0.14, lw=0)
    ax2.axvline(0.8, color=GRAY, ls=":", lw=1.0)
    ax2.text(0.84, 34, "800k\n($G=7.4$)", fontsize=7.1, color=INK2)
    ax2.annotate("$3.2\\mathrm{M}$:\n$G=6.75\\pm 0.71$\n$^1D^Z=4.72$", xy=(3.2, g_mean[-1]), xytext=(2.15, 16.0),
                 fontsize=7.2, color=INK, arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8),
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#f7f7f5", edgecolor=GRID))
    ax2.set_yscale("log")
    ax2.set_yticks([2, 4, 7, 12, 24, 64])
    ax2.get_yaxis().set_major_formatter(plt.ScalarFormatter())
    ax2.set_xlabel("Simulation step ($\\times 10^6$, $K=64$ heritable, $\\sigma_{\\mathrm{mut}}=0$)")
    ax2.set_ylabel("Diversity (log scale)")
    ax2.set_title("B. Finite-horizon erosion over 3.2M steps", fontsize=9, loc="left")
    ax2.set_xlim(-0.05, 3.3)
    ax2.set_ylim(2.5, 76)
    ax2.grid(color=GRID, lw=0.6)
    ax2.legend(frameon=False, fontsize=7.2, loc="upper right")

    fig.tight_layout(w_pad=1.4)
    save(fig, "fig_richness")


def make_fig_noise_vs_scramble(data: dict[str, dict[str, Any]]) -> None:
    core = data["core"]["conditions"]
    rich = data["rich"]["conditions"]
    iid = data["iid"]["conditions"]
    corr = data["corr"]["conditions"]
    br = data["bracket"]["conditions"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.15))

    # Panel A: N vs Contested food fraction (all Fair V0.2!)
    # 1. i.i.d. step noise curve (sigma = 0 .. 25) + Rademacher & Uniform limits
    iid_order = [
        ("0", core["frozen_reduced"]),
        ("0.5", iid["frozen_step_noise_0p5"]),
        ("1.5", iid["frozen_step_noise_1p5"]),
        ("2.5", iid["frozen_step_noise_2p5"]),
        ("5", iid["frozen_step_noise_5p0"]),
        ("7.5", iid["frozen_step_noise_7p5"]),
        ("10", iid["frozen_step_noise_10p0"]),
        ("12.5", iid["frozen_step_noise_12p5"]),
        ("25", iid["frozen_step_noise_25p0"]),
    ]
    ix = [100 * o["contested_food_frac_tail"]["mean"] for _, o in iid_order]
    iy = [o["n_tail"]["mean"] for _, o in iid_order]
    ax1.plot(ix, iy, color=ORANGE, marker="o", ms=4.5, lw=1.6, label="i.i.d. per-step noise ($\\sigma=0..25$)")

    # Exact Rademacher limit & uniform walk
    rad = iid["rademacher_bang_bang"]
    uni = iid["uniform_blind_walk"]
    ax1.scatter([100 * rad["contested_food_frac_tail"]["mean"]], [rad["n_tail"]["mean"]],
                color=ORANGE, marker="X", s=55, zorder=5, label="Rademacher ($\\sigma\\to\\infty$) & Uniform")
    ax1.scatter([100 * uni["contested_food_frac_tail"]["mean"]], [uni["n_tail"]["mean"]],
                color=GRAY, marker="P", s=48, zorder=5)
    ax1.annotate("Rademacher / Uniform\n(177.6 / 177.9)", xy=(7.53, 177.7), xytext=(13.6, 152),
                 fontsize=6.8, color=INK2, arrowprops=dict(arrowstyle="->", color=INK2, lw=0.75))
    ax1.annotate("i.i.d. best tested\n($\\sigma=10$: 207.7)", xy=(11.01, 207.7), xytext=(15.8, 180),
                 fontsize=6.8, color=ORANGE, arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.75))

    # 2. Smooth deterministic phenotypic diversity curve
    div_order = [
        core["frozen_reduced"],
        core["two_morph_frozen"],
        rich["frozen_k4_heritable"],
        rich["frozen_k8_heritable"],
        rich["frozen_k64_heritable"],
        core["mutating"],
        rich["frozen_dev_pool"],
    ]
    dx = [100 * o["contested_food_frac_tail"]["mean"] for o in div_order]
    dy = [o["n_tail"]["mean"] for o in div_order]
    ax1.plot(dx, dy, color=BLUE, marker="s", ms=4.5, lw=1.7, label="Deterministic diversity (clone $\\to$ dev pool)")

    # 3. OU correlated noise highlights (sigma=4.5 across tau=5, 25, 100, 500, inf)
    ou_pts = [
        corr["ou_tau_5_sigma_4p5"],
        corr["ou_tau_25_sigma_4p5"],
        corr["ou_tau_100_sigma_4p5"],
        corr["ou_tau_500_sigma_4p5"],
        corr["ou_tau_inf_sigma_4p5"],
    ]
    ox = [100 * o["contested_food_frac_tail"]["mean"] for o in ou_pts]
    oy = [o["n_tail"]["mean"] for o in ou_pts]
    ax1.scatter(ox, oy, color=RED, marker="*", s=65, zorder=6, label="OU correlated noise ($\\sigma=4.5$)")
    ax1.annotate("OU $\\tau_c=5$\n(227.9)", xy=(12.72, 227.9), xytext=(18.5, 224),
                 fontsize=7.1, fontweight="bold", color=RED, arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))

    ax1.invert_xaxis()  # lower scramble to the right
    ax1.set_xlabel("Contested food bites (%)  [lower scramble $\\rightarrow$]")
    ax1.set_ylabel("Equilibrium carrying capacity $N$")
    ax1.set_title("A. Carrying capacity vs. scramble contention", fontsize=9, loc="left")
    ax1.set_xlim(29.0, 6.0)
    ax1.set_ylim(70, 238)
    ax1.grid(color=GRID, lw=0.6)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID, fontsize=6.3, loc="lower right")

    # Panel B: Complete 10-point bracketed inverted-U in correlation timescale tau_c
    tau_labels = ["0\n(i.i.d.)", "1", "2", "3", "5", "10", "25", "100", "500", "$\\infty$"]
    xs = np.arange(len(tau_labels))

    # sigma = 4.5 (full 10-point curve: tau=0 from iid 5.0, then 1,2,3,5,10,25,100,500,inf)
    y_45 = [
        iid["frozen_step_noise_5p0"]["n_tail"]["mean"],
        br["ou_tau_1_sigma_4p5"]["n_tail"]["mean"],
        br["ou_tau_2_sigma_4p5"]["n_tail"]["mean"],
        br["ou_tau_3_sigma_4p5"]["n_tail"]["mean"],
        corr["ou_tau_5_sigma_4p5"]["n_tail"]["mean"],
        br["ou_tau_10_sigma_4p5"]["n_tail"]["mean"],
        corr["ou_tau_25_sigma_4p5"]["n_tail"]["mean"],
        corr["ou_tau_100_sigma_4p5"]["n_tail"]["mean"],
        corr["ou_tau_500_sigma_4p5"]["n_tail"]["mean"],
        corr["ou_tau_inf_sigma_4p5"]["n_tail"]["mean"],
    ]
    # sigma = 2.5 at tau in {0, 2, 5, 25, 100, 500}
    x_25 = [0, 2, 4, 6, 7, 8]
    y_25 = [
        iid["frozen_step_noise_2p5"]["n_tail"]["mean"],
        br["ou_tau_2_sigma_2p5"]["n_tail"]["mean"],
        corr["ou_tau_5_sigma_2p5"]["n_tail"]["mean"],
        corr["ou_tau_25_sigma_2p5"]["n_tail"]["mean"],
        corr["ou_tau_100_sigma_2p5"]["n_tail"]["mean"],
        corr["ou_tau_500_sigma_2p5"]["n_tail"]["mean"],
    ]
    # sigma = 10.0 at tau in {0, 5, 25, 100, 500}
    x_10 = [0, 4, 6, 7, 8]
    y_10 = [
        iid["frozen_step_noise_10p0"]["n_tail"]["mean"],
        corr["ou_tau_5_sigma_10p0"]["n_tail"]["mean"],
        corr["ou_tau_25_sigma_10p0"]["n_tail"]["mean"],
        corr["ou_tau_100_sigma_10p0"]["n_tail"]["mean"],
        corr["ou_tau_500_sigma_10p0"]["n_tail"]["mean"],
    ]

    ax2.axvline(4, color=RED, ls=":", lw=0.9, alpha=0.55)
    ax2.plot(xs, y_45, color=RED, marker="o", ms=5.0, lw=1.9, label="OU $\\sigma_{\\mathrm{ou}}=4.5$ ($\\tau=0$: $\\sigma=5$)")
    ax2.plot(x_25, y_25, color=TEAL, marker="s", ms=4.5, lw=1.5, ls="--", label="OU $\\sigma_{\\mathrm{ou}}=2.5$")
    ax2.plot(x_10, y_10, color=PURPLE, marker="^", ms=4.5, lw=1.4, ls=":", label="OU $\\sigma_{\\mathrm{ou}}=10.0$")

    ax2.axhline(rich["frozen_dev_pool"]["n_tail"]["mean"], color=BLUE, ls="--", lw=1.1, label="Dev. full pool ($N=218.1$)")
    ax2.axhline(core["mutating"]["n_tail"]["mean"], color=INK2, ls=":", lw=1.0, label="Mutating ($N=217.2$)")
    ax2.annotate("Peak $\\tau_c=5\\approx\\sigma_{\\mathrm{smell}}/v$\n($227.91\\pm 0.14$)", xy=(4, y_45[4]), xytext=(5.3, 229.0),
                 fontsize=6.6, color=RED, fontweight="bold", arrowprops=dict(arrowstyle="->", color=RED, lw=0.75))

    ax2.set_xticks(xs)
    ax2.set_xticklabels(tau_labels, fontsize=7.2)
    ax2.set_xlabel("Noise correlation time $\\tau_c$ (steps)")
    ax2.set_ylabel("Equilibrium carrying capacity $N$")
    ax2.set_title("B. Bracketed inverted-U in correlation time $\\tau_c$", fontsize=8.9, loc="left")
    ax2.set_ylim(174, 236)
    ax2.grid(axis="y", color=GRID, lw=0.6)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID, fontsize=6.2, loc="lower right")

    fig.tight_layout(w_pad=1.4)
    save(fig, "fig_noise_vs_scramble")


def make_fig_generality(data: dict[str, dict[str, Any]]) -> None:
    core = data["core"]["conditions"]
    opt = data["opt"]["conditions"]
    gen = data["gen"]["conditions"]

    regimes = [
        ("Short\n($\\sigma=5$)", gen["smell5_frozen_reduced"], opt["smell5_opt_mono"], gen["smell5_mutating"]),
        ("Base\n($\\sigma=10$)", core["frozen_reduced"], opt["baseline_opt_mono"], core["mutating"]),
        ("Long\n($\\sigma=20$)", gen["smell20_frozen_reduced"], opt["smell20_opt_mono"], gen["smell20_mutating"]),
        ("Scarce\n($\\tau=15$)", gen["regrow15_frozen_reduced"], opt["regrow15_opt_mono"], gen["regrow15_mutating"]),
        ("Patchy\n(4-patch)", gen["patchy_frozen_reduced"], opt["patchy_opt_mono"], gen["patchy_mutating"]),
        ("Abund.$^*$\n($\\tau=3$)", gen["regrow3_frozen_reduced"], opt["regrow3_opt_mono"], gen["regrow3_mutating"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.15), gridspec_kw={"width_ratios": [1.25, 1.0]})

    x = np.arange(len(regimes))
    w = 0.25
    c_vals = [r[1]["n_tail"]["mean"] for r in regimes]
    o_vals = [r[2]["n_tail"]["mean"] for r in regimes]
    m_vals = [r[3]["n_tail"]["mean"] for r in regimes]
    c_err = [ci_half(r[1]["n_tail"]) for r in regimes]
    o_err = [ci_half(r[2]["n_tail"]) for r in regimes]
    m_err = [ci_half(r[3]["n_tail"]) for r in regimes]

    ax1.bar(x - w, c_vals, width=w, yerr=c_err, capsize=2, color=GRAY, label="Frozen clone")
    ax1.bar(x, o_vals, width=w, yerr=o_err, capsize=2, color=ORANGE, label="4-gene opt. mono")
    ax1.bar(x + w, m_vals, width=w, yerr=m_err, capsize=2, color=BLUE, label="Mutating ($\\sigma_{\\mathrm{mut}}=0.1$)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([r[0] for r in regimes], fontsize=7.2)
    ax1.set_ylabel("Tail carrying capacity $N$")
    ax1.set_title("A. Fair-V0.2 generality vs. 4-gene opt. monocultures", fontsize=8.8, loc="left")
    ax1.grid(axis="y", color=GRID, lw=0.6)
    ax1.legend(frameon=False, fontsize=7.0, loc="upper left")

    # Panel B: Paired ratios with 95% bootstrap CIs
    r_mc, lo_mc, hi_mc = [], [], []
    r_mo, lo_mo, hi_mo = [], [], []
    for _, rc, ro, rm in regimes:
        a, b, c = boot_ratio(rm["n_values"], rc["n_values"])
        r_mc.append(a); lo_mc.append(a - b); hi_mc.append(c - a)
        a2, b2, c2 = boot_ratio(rm["n_values"], ro["n_values"])
        r_mo.append(a2); lo_mo.append(a2 - b2); hi_mo.append(c2 - a2)

    y = np.arange(len(regimes))
    ax2.axvline(1.0, color=INK2, ls="--", lw=0.9)
    ax2.errorbar(r_mc, y + 0.14, xerr=[lo_mc, hi_mc], fmt="o", color=BLUE, ms=5, capsize=2.5, label="Mutating / Clone")
    ax2.errorbar(r_mo, y - 0.14, xerr=[lo_mo, hi_mo], fmt="s", color=ORANGE, ms=4.8, capsize=2.5, label="Mutating / 4-gene opt. mono")
    for idx in range(len(regimes)):
        ax2.text(r_mo[idx] + hi_mo[idx] + 0.12, y[idx] - 0.24, f"{r_mo[idx]:.2f}×", fontsize=7.0, color=ORANGE)
    ax2.set_yticks(y)
    ax2.set_yticklabels([r[0].replace("\n", " ") for r in regimes], fontsize=7.2)
    ax2.invert_yaxis()
    ax2.set_xlabel("Paired carrying-capacity ratio (95% CI)")
    ax2.set_title("B. Overyielding ratios (6/6 > 1×)", fontsize=8.8, loc="left")
    ax2.set_xlim(0.7, 5.65)
    ax2.grid(axis="x", color=GRID, lw=0.6)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor=GRID, fontsize=6.9, loc="upper right")

    fig.tight_layout(w_pad=1.3)
    save(fig, "fig_generality")


def main() -> None:
    data = load_all()
    make_fig_system()
    make_fig_dose(data)
    make_fig_stationarity(data)
    make_fig_nfds(data)
    make_fig_richness(data)
    make_fig_noise_vs_scramble(data)
    make_fig_generality(data)
    print(f"Generated 7 publication figure pairs in {OUT}")


if __name__ == "__main__":
    main()
