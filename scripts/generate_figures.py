"""Reproduce all publication figures from compact summary JSONs in data/.

Runs on CPU in ~3 seconds with only numpy + matplotlib:
    python scripts/generate_figures.py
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

BLUE, ORANGE, TEAL, GRAY, PURPLE = "#2a78d6", "#eb6834", "#1b9e77", "#7c7b77", "#7570b3"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 9,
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
        "core": "core_and_dose.json",
        "fair": "fair_mechanics.json",
        "nfds": "noise_and_nfds.json",
        "rich": "richness_and_noise_ceiling.json",
        "tail": "noise_tail_and_diag.json",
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


def make_fig_system() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel A: V0.2 sensorimotor geometry
    ax1.set_xlim(-1.2, 11.2)
    ax1.set_ylim(-4.6, 5.2)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title("A. V0.2 bilateral olfactory forager", fontsize=9, loc="left")

    # Food + Gaussian smell field contours
    fx, fy = 8.4, 1.6
    for rad, alpha in [(3.4, 0.08), (2.3, 0.14), (1.35, 0.22)]:
        ax1.add_patch(mpatches.Circle((fx, fy), rad, color=TEAL, alpha=alpha, lw=0))
    ax1.add_patch(mpatches.Circle((fx, fy), 0.75, fill=False, edgecolor=TEAL, linestyle="--", lw=1.0))
    ax1.scatter([fx], [fy], color=TEAL, s=55, zorder=5)
    ax1.text(fx, fy - 1.35, "Food ($r_{\\mathrm{eat}}=2$)\n$\\sigma_{\\mathrm{smell}}=10$", ha="center", va="top", fontsize=7.2, color=TEAL)

    # Agent body + heading + bilateral sensors (+/- 30 deg, d_s = 5)
    ax_x, ax_y = 2.0, 0.0
    ang = math.radians(15)
    d_s = 3.2
    ax1.add_patch(mpatches.Circle((ax_x, ax_y), 0.45, color=BLUE, zorder=5))
    ax1.annotate("", xy=(ax_x + 2.2 * math.cos(ang), ax_y + 2.2 * math.sin(ang)), xytext=(ax_x, ax_y),
                 arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))
    for sgn, lbl, dy in [(+1, "$S_L$ (+30°)", 0.45), (-1, "$S_R$ (−30°)", -0.7)]:
        sa = ang + sgn * math.radians(30)
        sx, sy = ax_x + d_s * math.cos(sa), ax_y + d_s * math.sin(sa)
        ax1.plot([ax_x, sx], [ax_y, sy], color=BLUE, lw=1.1, linestyle=":")
        ax1.scatter([sx], [sy], color=ORANGE, s=30, zorder=6)
        ax1.text(sx + 0.15, sy + dy, lbl, fontsize=7.5, color=INK)

    ax1.text(0.0, -3.5, "$\\Delta\\theta = \\theta_{\\max}\\tanh(w_L S_L + w_R S_R + b + \\varepsilon_t)$\n$v = v_{\\max}\\,\\sigma(g_v),\\quad \\mathrm{burn} = 0.5 + 0.5v$",
             fontsize=7.6, color=INK, bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f7f5", edgecolor=GRID))

    # Panel B: Clumping monoculture vs diverging phenotypic multiplicity
    ax2.set_xlim(0, 10.6)
    ax2.set_ylim(0, 6.2)
    ax2.axis("off")
    ax2.set_title("B. Scramble interference vs. diverging trajectories", fontsize=9, loc="left")

    # Top half: Homogeneous clones clumping
    ax2.add_patch(mpatches.FancyBboxPatch((0.2, 3.25), 10.2, 2.65, boxstyle="round,pad=0.15", facecolor="#fff7f4", edgecolor="#f0d4c8", lw=0.9))
    ax2.text(0.45, 5.52, "Frozen clone ($K=1$): clumping (26.8% contested)", fontsize=7.0, color=ORANGE, fontweight="bold")
    food_top = [(7.5, 4.45), (3.1, 4.95), (9.4, 4.9)]
    for x, y in food_top:
        ax2.scatter([x], [y], color=TEAL, s=35, zorder=4)
    # 3 clones all converging onto the same food (7.5, 4.45)
    for sy in [3.75, 4.35, 4.95]:
        t = np.linspace(0, 1, 30)
        px = 1.4 + (7.25 - 1.4) * t
        py = sy + (4.45 - sy) * (t ** 0.7)
        ax2.plot(px, py, color=ORANGE, lw=1.3, alpha=0.85)
        ax2.scatter([1.4], [sy], color=ORANGE, s=22, zorder=5)
    ax2.text(8.15, 3.85, "1 winner,\n2 wasted", ha="center", va="center", fontsize=6.9, color=ORANGE)

    # Bottom half: Phenotypic multiplicity diverging
    ax2.add_patch(mpatches.FancyBboxPatch((0.2, 0.2), 10.2, 2.65, boxstyle="round,pad=0.15", facecolor="#f4f8fe", edgecolor="#c8dcf5", lw=0.9))
    ax2.text(0.45, 2.48, "Multiplicity ($K_{\\mathrm{eff}}\\gg 1$): spread (15.6% contested)", fontsize=7.0, color=BLUE, fontweight="bold")
    food_bot = [(7.8, 1.4), (4.6, 2.1), (6.4, 0.65)]
    for x, y in food_bot:
        ax2.scatter([x], [y], color=TEAL, s=35, zorder=4)
    # 3 distinct agents curving to 3 different food items
    t = np.linspace(0, 1, 30)
    curves = [
        (1.4 + 3.1 * t, 1.85 + 0.25 * np.sin(np.pi * t) + 0.25 * t, BLUE),
        (1.4 + 6.2 * t, 1.3 + 0.1 * t + 0.18 * np.sin(1.2 * np.pi * t), TEAL),
        (1.4 + 4.8 * t, 0.8 - 0.15 * t - 0.25 * np.sin(np.pi * t), PURPLE),
    ]
    for px, py, col in curves:
        ax2.plot(px, py, color=col, lw=1.4)
        ax2.scatter([px[0]], [py[0]], color=col, s=22, zorder=5)
    ax2.text(9.05, 0.82, "distributed\ncoverage", ha="center", va="center", fontsize=6.9, color=BLUE)

    fig.tight_layout(w_pad=0.9)
    save(fig, "fig_system")


def make_fig_dose(data: dict[str, dict[str, Any]]) -> None:
    rows = data["core"]["v02_part3_dose_8seeds"]["rows"]
    sig = [r["sigma_mut"] for r in rows]
    mean = [r["n_mean"] for r in rows]
    half = [0.5 * (r["ci95"][1] - r["ci95"][0]) for r in rows]
    frozen = data["core"]["v02_part1_8seeds"]["conditions"]["frozen_reduced"]["n_mean"]

    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.axhline(frozen, color=INK2, linewidth=1.0, linestyle=(0, (3, 2)))
    ax.text(0.20, frozen + 6, f"frozen clone (N = {frozen:.1f})", ha="right", va="bottom", color=INK2, fontsize=7.8)
    ax.errorbar(sig, mean, yerr=half, color=BLUE, linewidth=2.0, marker="o", markersize=5, capsize=2.5)
    ax.annotate("σ = 0.02: 198.4\n(86% of full gain)", (0.02, 198.37), xytext=(0.045, 165),
                arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8), fontsize=7.5, color=INK)
    ax.set_xlim(-0.008, 0.212)
    ax.set_ylim(0, 240)
    ax.set_xticks(sig)
    ax.set_xticklabels(["0", "0.02", "0.05", "0.1", "0.2"])
    ax.set_xlabel("Mutation rate $\\sigma_{\\mathrm{mut}}$")
    ax.set_ylabel("Carrying capacity $N$")
    fig.tight_layout()
    save(fig, "fig_dose")


def make_fig_richness(data: dict[str, dict[str, Any]]) -> None:
    rich = data["rich"]["conditions"]
    fair = data["fair"]["conditions"]
    part4 = data["fair"]["part4_existing_digest"]

    heritable_pts = [
        ("Single morph", 1.0, part4["morph_pos_frozen"]["n_tail"]["mean"], ci_half(part4["morph_pos_frozen"]["n_tail"])),
        ("K=2", 1.97, part4["two_morph_frozen"]["n_tail"]["mean"], ci_half(part4["two_morph_frozen"]["n_tail"])),
        ("K=4", rich["frozen_k4_heritable"]["shannon_eff_genotypes_final"]["mean"], rich["frozen_k4_heritable"]["n_tail"]["mean"], ci_half(rich["frozen_k4_heritable"]["n_tail"])),
        ("K=8", rich["frozen_k8_heritable"]["shannon_eff_genotypes_final"]["mean"], rich["frozen_k8_heritable"]["n_tail"]["mean"], ci_half(rich["frozen_k8_heritable"]["n_tail"])),
        ("K=16", rich["frozen_k16_heritable"]["shannon_eff_genotypes_final"]["mean"], rich["frozen_k16_heritable"]["n_tail"]["mean"], ci_half(rich["frozen_k16_heritable"]["n_tail"])),
        ("K=64", rich["frozen_k64_heritable"]["shannon_eff_genotypes_final"]["mean"], rich["frozen_k64_heritable"]["n_tail"]["mean"], ci_half(rich["frozen_k64_heritable"]["n_tail"])),
    ]
    dev_k = rich["frozen_dev_pool"]["shannon_eff_genotypes_final"]["mean"]
    dev_n = rich["frozen_dev_pool"]["n_tail"]["mean"]
    dev_e = ci_half(rich["frozen_dev_pool"]["n_tail"])
    mut_n = fair["mutating"]["n_tail"]["mean"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1.35, 1.0]})

    ax1.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.axhline(mut_n, color=ORANGE, linewidth=1.1, linestyle="--", label=f"Mutating σ=0.1 (N={mut_n:.1f})")
    ax1.axvspan(5.4, 7.6, color="#e8f1fb", alpha=0.8, zorder=0)
    ax1.text(8.5, 168, "heritable drift\nceiling (~7)", ha="left", va="center", fontsize=7.5, color=BLUE)

    xs = [p[1] for p in heritable_pts]
    ys = [p[2] for p in heritable_pts]
    es = [p[3] for p in heritable_pts]
    ax1.errorbar(xs, ys, yerr=es, color=BLUE, linewidth=1.8, marker="o", markersize=5, capsize=2.5, label="Frozen heritable (K=1..64)")
    ax1.errorbar([1.0], [81.39], yerr=[0.45], color=GRAY, marker="s", markersize=5, capsize=2.5, linestyle="none", label="Frozen clone (bias=0)")
    ax1.errorbar([dev_k], [dev_n], yerr=[dev_e], color=TEAL, marker="D", markersize=6, capsize=2.5, linestyle="none", label=f"Zero-mut. dev pool (N={dev_n:.1f})")

    offsets = [(6, -3), (8, -4), (7, -8), (-22, 7), (-2, 8), (6, -3)]
    for (lbl, x, y, _), (dx, dy) in zip(heritable_pts, offsets):
        if lbl in ("Single morph", "K=2", "K=4", "K=8", "K=64"):
            ax1.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.2, color=INK2)
    ax1.annotate("Dev pool\n($K_{\\mathrm{eff}}=120$)", (dev_k, dev_n), xytext=(-54, -26), textcoords="offset points", fontsize=7.2, color=TEAL, fontweight="bold")

    ax1.set_xscale("log")
    ax1.set_xlim(0.8, 220)
    ax1.set_ylim(70, 232)
    ax1.set_xlabel("Effective surviving richness $K_{\\mathrm{eff}} = e^H$ (log scale)")
    ax1.set_ylabel("Carrying capacity $N$")
    ax1.set_title("A. Richness–carrying capacity curve ($\\sigma_{\\mathrm{mut}} = 0$)", fontsize=9, loc="left")
    ax1.legend(frameon=False, fontsize=7.2, loc="lower right")

    labels = ["K=2", "K=4", "K=8", "K=16", "K=64", "Dev\npool"]
    bvars = [
        fair["two_morph_frozen"]["bias_var_tail"]["mean"],
        rich["frozen_k4_heritable"]["bias_var_tail"]["mean"],
        rich["frozen_k8_heritable"]["bias_var_tail"]["mean"],
        rich["frozen_k16_heritable"]["bias_var_tail"]["mean"],
        rich["frozen_k64_heritable"]["bias_var_tail"]["mean"],
        rich["frozen_dev_pool"]["bias_var_tail"]["mean"],
    ]
    ns = [
        part4["two_morph_frozen"]["n_tail"]["mean"],
        rich["frozen_k4_heritable"]["n_tail"]["mean"],
        rich["frozen_k8_heritable"]["n_tail"]["mean"],
        rich["frozen_k16_heritable"]["n_tail"]["mean"],
        rich["frozen_k64_heritable"]["n_tail"]["mean"],
        rich["frozen_dev_pool"]["n_tail"]["mean"],
    ]
    x = np.arange(len(labels))
    ax2.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.bar(x, ns, width=0.58, color=[BLUE, BLUE, BLUE, BLUE, BLUE, TEAL], alpha=0.85)
    ax2.set_ylim(0, 245)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylabel("Carrying capacity $N$", color=BLUE)
    ax2.set_title("B. Flat trait variance, rising $N$", fontsize=9, loc="left")

    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.spines["right"].set_color(ORANGE)
    ax2b.plot(x, bvars, color=ORANGE, marker="o", linewidth=1.8, markersize=4.5)
    ax2b.set_ylim(0, 40)
    ax2b.set_ylabel("Turning-bias variance", color=ORANGE)
    ax2b.tick_params(axis="y", colors=ORANGE)

    fig.tight_layout(w_pad=1.6)
    save(fig, "fig_richness")


def make_fig_noise_vs_scramble(data: dict[str, dict[str, Any]]) -> None:
    fair = data["fair"]["conditions"]
    nfds = data["nfds"]["conditions"]
    rich = data["rich"]["conditions"]
    tail = data["tail"]["conditions"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Standard V0.2 smooth individuality vs full 8-point inverted-U motor-noise curve
    smooth_pts = [
        ("Clone", tail["std_frozen_reduced_diag"]),
        ("K=2", nfds["nfds_init_10pct_pos"]),
        ("K=4", rich["frozen_k4_heritable"]),
        ("K=8", rich["frozen_k8_heritable"]),
        ("K=64", rich["frozen_k64_heritable"]),
        ("Mutating", tail["std_mutating_diag"]),
        ("Dev pool", rich["frozen_dev_pool"]),
    ]
    noise_pts = [
        ("σ=0", tail["std_frozen_reduced_diag"]),
        ("σ=0.5", nfds["frozen_step_noise_0p5"]),
        ("σ=1.5", rich["frozen_step_noise_1p5"]),
        ("σ=2.5", nfds["frozen_step_noise_2p5"]),
        ("σ=5", rich["frozen_step_noise_5p0"]),
        ("σ=10", tail["frozen_step_noise_10p0"]),
        ("σ=25", tail["frozen_step_noise_25p0"]),
        ("Blind", tail["blind_random_walk"]),
    ]

    ax1.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax1.set_axisbelow(True)
    sx = [p[1]["contested_food_frac_tail"]["mean"] * 100.0 for p in smooth_pts]
    sy = [p[1]["n_tail"]["mean"] for p in smooth_pts]
    ax1.plot(sx, sy, color=BLUE, marker="o", linewidth=1.8, markersize=5, label="Smooth diversity ($K=1\\dots\\infty$)")

    nx = [p[1]["contested_food_frac_tail"]["mean"] * 100.0 for p in noise_pts]
    ny = [p[1]["n_tail"]["mean"] for p in noise_pts]
    ax1.plot(nx, ny, color=ORANGE, marker="s", linewidth=1.8, markersize=4.8, linestyle="--", label="Noisy clone (per-step $\\sigma_{\\mathrm{step}}$)")

    for lbl, x, y, dx, dy in [
        ("Clone", sx[0], sy[0], 7, -3),
        ("K=2", sx[1], sy[1], 7, -3),
        ("K=4", sx[2], sy[2], -22, 4),
        ("K=64", sx[4], sy[4], 6, -9),
        ("Mut / Dev pool\n(216–218)", sx[6], sy[6], -66, 2),
    ]:
        ax1.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.9, color=BLUE)

    for lbl, x, y, dx, dy in [
        ("σ=0.5", nx[1], ny[1], 6, -10),
        ("σ=2.5", nx[3], ny[3], 6, -10),
        ("Peak σ=10\n(207.6)", nx[5], ny[5], -10, 8),
        ("σ=25", nx[6], ny[6], 6, -3),
        ("Blind\n(178.0)", nx[7], ny[7], -22, -23),
    ]:
        ax1.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.9, color=ORANGE)

    ax1.set_xlim(28.5, 4.5)
    ax1.set_ylim(64, 246)
    ax1.set_xlabel("Contested food bites (%) — lower scramble to right →")
    ax1.set_ylabel("Carrying capacity $N$")
    ax1.set_title("A. Inverted-U motor noise vs. smooth diversity", fontsize=9, loc="left")
    ax1.legend(frameon=False, fontsize=6.8, loc="lower right")

    # Panel B: Original vs Fair V0.2
    cats = ["Frozen\nclone", "Best\nmono.", "Two-\nmorph", "Mutating"]
    orig_n = [81.39, 114.01, 146.76, 215.89]
    fair_n = [
        fair["frozen_reduced"]["n_tail"]["mean"],
        fair["best_monomorphic_bias_m2p4"]["n_tail"]["mean"],
        fair["two_morph_frozen"]["n_tail"]["mean"],
        fair["mutating"]["n_tail"]["mean"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    ax2.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.bar(x - w / 2, orig_n, width=w, color=GRAY, alpha=0.75, label="Original V0.2")
    ax2.bar(x + w / 2, fair_n, width=w, color=BLUE, alpha=0.9, label="Fair V0.2 (random ties)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8)
    ax2.set_ylim(0, 248)
    ax2.set_ylabel("Carrying capacity $N$")
    ax2.set_title("B. Fair mechanics strengthens gap", fontsize=9, loc="left")
    ax2.legend(frameon=False, fontsize=7.2, loc="upper left")
    ax2.text(3 + w / 2, fair_n[3] + 5, "2.81×", ha="center", va="bottom", fontsize=7.5, color=BLUE, fontweight="bold")

    fig.tight_layout(w_pad=1.4)
    save(fig, "fig_noise_vs_scramble")


def make_fig_nfds(data: dict[str, dict[str, Any]]) -> None:
    nfds = data["nfds"]["conditions"]
    part4 = data["fair"]["part4_existing_digest"]

    p10 = np.array(nfds["nfds_init_10pct_pos"]["pos_share_tail_values"])
    p50 = np.array(part4["two_morph_frozen"]["pos_share_tail_values"])
    p90 = np.array(nfds["nfds_init_90pct_pos"]["pos_share_tail_values"])
    seeds = nfds["nfds_init_10pct_pos"]["seeds"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.5), gridspec_kw={"width_ratios": [1.25, 1.0]})

    x = np.arange(len(seeds))
    ax1.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.axhline(0.10, color=BLUE, linestyle=":", linewidth=0.9, alpha=0.7)
    ax1.axhline(0.90, color=ORANGE, linestyle=":", linewidth=0.9, alpha=0.7)
    ax1.scatter(x - 0.14, p10, color=BLUE, s=30, marker="^", label="Start 10% pos")
    ax1.scatter(x, p50, color=GRAY, s=26, marker="o", label="Start 50% pos")
    ax1.scatter(x + 0.14, p90, color=ORANGE, s=30, marker="v", label="Start 90% pos")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(s) for s in seeds], fontsize=7.5, rotation=30)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlabel("Replication seed")
    ax1.set_ylabel("Tail positive-morph share")
    ax1.set_title("A. Invasion from rarity (8/8 seeds)", fontsize=9, loc="left")
    ax1.legend(frameon=False, fontsize=7.2, loc="lower right")

    r = float(np.corrcoef(p10, p90)[0, 1])
    ax2.grid(True, color=GRID, linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.plot([0.38, 0.74], [0.38, 0.74], color=INK2, linestyle="--", linewidth=0.9)
    ax2.scatter(p10, p90, color=BLUE, s=36, zorder=3)
    ax2.text(0.40, 0.70, f"r = {r:.4f}\nmax |Δ| = {np.max(np.abs(p10 - p90)):.3f}", fontsize=7.8, color=INK)
    ax2.set_xlim(0.38, 0.74)
    ax2.set_ylim(0.38, 0.74)
    ax2.set_xlabel("Tail share from 10% start")
    ax2.set_ylabel("Tail share from 90% start")
    ax2.set_title("B. Path-independent NFDS equilibrium", fontsize=9, loc="left")

    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_nfds")


def make_fig_generality(data: dict[str, dict[str, Any]]) -> None:
    gen = data["gen"]["conditions"]
    pr = data["gen"]["paired_ratios"]
    fair = data["fair"]["conditions"]
    fpr = data["fair"]["paired_ratios"]

    regimes = [
        ("Smell\n$\\sigma=5$", "smell5"),
        ("Base\n$\\sigma=10$", "base"),
        ("Smell\n$\\sigma=20$", "smell20"),
        ("Scarce\n$\\tau=15$", "regrow15"),
        ("Patchy\n(4×)", "patchy"),
        ("Fast*\n$\\tau=3$", "regrow3"),
    ]

    r_clone, e_clone, r_mono, e_mono = [], [], [], []
    n_clone, n_mono, n_mut = [], [], []
    for _, key in regimes:
        if key == "base":
            rc = fpr["mutating_over_frozen_reduced"]
            rm = fpr["mutating_over_best_monomorphic"]
            n_clone.append(fair["frozen_reduced"]["n_tail"]["mean"])
            n_mono.append(fair["best_monomorphic_bias_m2p4"]["n_tail"]["mean"])
            n_mut.append(fair["mutating"]["n_tail"]["mean"])
        else:
            rc = pr[f"{key}_mut_over_frozen"]
            rm = pr[f"{key}_mut_over_best_mono"]
            n_clone.append(gen[f"{key}_frozen_reduced"]["n_tail"]["mean"])
            n_mono.append(gen[f"{key}_best_mono"]["n_tail"]["mean"])
            n_mut.append(gen[f"{key}_mutating"]["n_tail"]["mean"])
        r_clone.append(rc["ratio"])
        e_clone.append(0.5 * (rc["ci95"][1] - rc["ci95"][0]))
        r_mono.append(rm["ratio"])
        e_mono.append(0.5 * (rm["ci95"][1] - rm["ci95"][0]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.3, 2.75), gridspec_kw={"width_ratios": [1.1, 1.1]})
    x = np.arange(len(regimes))
    labels = [r[0] for r in regimes]

    w = 0.26
    ax1.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.bar(x - w, n_clone, width=w, color=GRAY, alpha=0.8, label="Frozen clone")
    ax1.bar(x, n_mono, width=w, color=ORANGE, alpha=0.85, label="Best monomorphic")
    ax1.bar(x + w, n_mut, width=w, color=BLUE, alpha=0.92, label="Mutating ($\\sigma=0.1$)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.3)
    ax1.set_ylim(0, 590)
    ax1.set_ylabel("Carrying capacity $N$")
    ax1.set_title("A. Carrying capacity across ecological regimes", fontsize=9, loc="left")
    ax1.legend(frameon=False, fontsize=7.2, loc="upper left")

    w2 = 0.34
    ax2.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.axhline(1.0, color=INK2, linestyle=":", linewidth=0.9)
    ax2.bar(x - w2 / 2, r_clone, yerr=e_clone, width=w2, color=BLUE, alpha=0.9, capsize=2.2, label="Mutating / Frozen clone")
    ax2.bar(x + w2 / 2, r_mono, yerr=e_mono, width=w2, color=TEAL, alpha=0.9, capsize=2.2, label="Mutating / Best mono.")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.3)
    ax2.set_ylim(0, 5.8)
    ax2.set_ylabel("Carrying-capacity ratio")
    ax2.set_title("B. Transgressive overyielding holds 6/6 regimes", fontsize=9, loc="left")
    ax2.legend(frameon=False, fontsize=7.2, loc="upper left")

    fig.tight_layout(w_pad=1.4)
    save(fig, "fig_generality")


def main() -> None:
    data = load_all()
    make_fig_system()
    make_fig_dose(data)
    make_fig_richness(data)
    make_fig_noise_vs_scramble(data)
    make_fig_nfds(data)
    make_fig_generality(data)
    print("Generated all 6 standalone figures in", OUT.resolve())


if __name__ == "__main__":
    main()
