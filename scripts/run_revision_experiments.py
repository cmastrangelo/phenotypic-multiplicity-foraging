"""Paper 1 Revision Runner: Standardized Fair-V0.2 Mechanistic Controls, Correlated Motor Noise,
Long-Horizon Diversity Erosion, Independent 4-Gene Monomorphic Optimization, Functional Diversity,
and Stationarity Time Series.

All modes run under fair V0.2 mechanics (randomized food tie-breaking + randomized parent/free-slot
birth ordering) without mutating foraging_v02/env.py.

Modes (--mode):
  1. fair-core-and-nfds        : Core baselines + two-morph & NFDS 10%/90% invasion + dev dimorphism (8 seeds)
  2. fair-dose-sweep           : Mutation-rate sweep sigma_mut in {0, 0.02, 0.05, 0.1, 0.2} (8 seeds)
  3. fair-richness-and-horizon : K in {4, 8, 16, 64} + dev full pool (800k) + K=64 long-horizon (3.2M) (8 seeds)
  4. fair-iid-noise-and-limits : i.i.d. step noise (0.5..25.0) + exact Rademacher limit + separate uniform walk (8 seeds)
  5. fair-correlated-noise     : OU AR(1) temporally correlated noise grid (tau_c x sigma_ou) + lifetime-const bias (8 seeds)
  6. fair-monomorphic-opt      : Independent 4-gene monomorphic optimization (baseline + 5 generality regimes)
                                 on search seeds 3101-3102, verified on held-out evaluation seeds (800k steps)
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

V02_REDUCED = (4.870, -4.870, 0.0, 6.960, 0.0)
V02_BEST_BIAS = (4.870, -4.870, -2.4, 6.960, 0.0)
DEFAULT_SEEDS = [1101, 1102, 1103, 1104, 1105, 1106, 1107, 1108]
DOSE_SEEDS = [2101, 2102, 2103, 2104, 2105, 2106, 2107, 2108]
OPT_SEARCH_SEEDS = [3101, 3102]
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}

# Deterministic 8x8 = 64-point sensory probe grid (S_L, S_R) covering empirical smell encounters
_PROBE_LEVELS = np.array([0.0, 0.08, 0.20, 0.40, 0.70, 1.10, 1.60, 2.30], dtype=np.float64)
_SL_GRID, _SR_GRID = np.meshgrid(_PROBE_LEVELS, _PROBE_LEVELS, indexing="ij")
PROBE_SL = _SL_GRID.ravel()
PROBE_SR = _SR_GRID.ravel()

# 4-gene optimization box bounds for (w_L, w_R, b, g_v)
MONO_BOUNDS_LOW = np.array([-12.0, -14.0, -10.0, -4.0], dtype=np.float64)
MONO_BOUNDS_HIGH = np.array([14.0, 12.0, 10.0, 8.0], dtype=np.float64)


def sanitize_json(obj: Any) -> Any:
    """Recursively replace NaN/Inf floats with None for strict RFC-8259 / Postgres JSONB compatibility."""
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _load_jobs_module():
    jid = os.environ.get("JOB_ID")
    path = Path(os.environ.get("GAMES_AI_REPO", "/home/aiwa/games-ai")) / "compute" / "jobs.py"
    if not jid or not path.is_file():
        return None, None
    try:
        spec = importlib.util.spec_from_file_location("compute_jobs", path)
        jobs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(jobs)
        return jid, jobs
    except Exception as exc:
        print(f"[paper1_v02_revision] no job progress reporting: {exc}", flush=True)
        return None, None


def make_reporter():
    jid, jobs = _load_jobs_module()

    def report(detail: str, results: dict[str, Any] | None = None) -> None:
        print(f"{time.strftime('%F %T')} {detail}", flush=True)
        if not jid or jobs is None:
            return
        try:
            fields: dict[str, Any] = {"detail": detail[:300]}
            if results is not None:
                fields["results"] = sanitize_json(results)
                fields["stage"] = "done"
            jobs.update(jid, **fields)
        except Exception:
            pass

    return report


def git_head() -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip() or None
    except Exception:
        return None


def mean_sd_ci(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray([v for v in vals if v is not None and math.isfinite(float(v))], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "ci95": None}
    mean = float(np.mean(arr))
    if n == 1:
        return {"n": 1, "mean": mean, "sd": 0.0, "ci95": None}
    sd = float(np.std(arr, ddof=1))
    t_crit = T975.get(n - 1, 1.96)
    half = t_crit * sd / math.sqrt(n)
    return {"n": n, "mean": mean, "sd": sd, "ci95": [mean - half, mean + half]}


def bootstrap_ratio_ci(num: list[float], den: list[float], seed: int = 123, n_boot: int = 20_000) -> dict[str, Any]:
    a = np.asarray(num, dtype=np.float64)
    b = np.asarray(den, dtype=np.float64)
    ratio = float(np.mean(a) / np.mean(b))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    boots = np.mean(a[idx], axis=1) / np.mean(b[idx], axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"ratio": ratio, "ci95": [float(lo), float(hi)], "diff": float(np.mean(a - b))}


def ou_params(ou_tau: float, ou_sigma: float) -> tuple[float, float]:
    """Compute exact stationary AR(1)/OU transition parameters (rho, innov_sd)."""
    if ou_sigma <= 0.0 or ou_tau <= 0.0:
        return 0.0, 0.0
    if math.isinf(ou_tau):
        return 1.0, 0.0
    rho = math.exp(-1.0 / float(ou_tau))
    innov_sd = float(ou_sigma) * math.sqrt(max(0.0, 1.0 - rho * rho))
    return float(rho), float(innov_sd)


def evenly_spaced_pos_slots(n_live: int, pos_frac: float) -> set[int]:
    n_pos = int(round(n_live * pos_frac))
    if n_pos <= 0:
        return set()
    if n_pos >= n_live:
        return set(range(n_live))
    return {int(math.floor((k + 0.5) * n_live / n_pos)) for k in range(n_pos)}


def assign_morph_genomes_np(
    genomes: np.ndarray,
    alive: np.ndarray,
    morph_neg: np.ndarray,
    morph_pos: np.ndarray,
    pos_frac: float,
) -> np.ndarray:
    out = np.asarray(genomes, dtype=np.float32).copy()
    live = np.flatnonzero(np.asarray(alive, dtype=bool))
    pos_ranks = evenly_spaced_pos_slots(len(live), pos_frac)
    for rank, slot in enumerate(live):
        out[slot] = morph_pos if rank in pos_ranks else morph_neg
    out[:, 4] = 0.0
    return out


def _find_fair_mutating_snapshot(output_dir: Path, seed: int) -> Path | None:
    """Prefer fair-mechanics 800k mutating snapshots; fall back cleanly to standard V0.2."""
    candidates = [
        output_dir / "v02_revision" / "fair-core-and-nfds" / f"seed_{seed}" / "mutating" / "snapshots" / "step_0800000.npz",
        output_dir / "v02_controls" / "fair-mechanics" / f"seed_{seed}" / "mutating" / "snapshots" / "step_0800000.npz",
        output_dir / "v02" / f"seed_{seed}" / "mutating" / "snapshots" / "step_0800000.npz",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def load_fair_morphs_and_mean(output_dir: Path, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Load fair-evolved negative morph, positive morph, and evolved mean genome for a seed."""
    snap = _find_fair_mutating_snapshot(output_dir, seed)
    if snap is not None:
        z = np.load(snap)
        g = np.asarray(z["genomes"], dtype=np.float32)[np.asarray(z["alive"], dtype=bool)]
        if len(g) > 0:
            mean_g = np.mean(g, axis=0).astype(np.float32)
            mean_g[4] = 0.0
            neg_g = g[g[:, 2] < 0.0]
            pos_g = g[g[:, 2] > 0.0]
            if len(neg_g) > 0 and len(pos_g) > 0:
                neg = np.mean(neg_g, axis=0).astype(np.float32)
                pos = np.mean(pos_g, axis=0).astype(np.float32)
                neg[4] = 0.0
                pos[4] = 0.0
                return neg, pos, mean_g, str(snap)
    neg = np.asarray((4.870, -4.870, -2.4, 6.960, 0.0), dtype=np.float32)
    pos = np.asarray((4.870, -4.870, +2.4, 6.960, 0.0), dtype=np.float32)
    mean_g = np.asarray((4.583, -4.559, -0.146, 7.050, 0.0), dtype=np.float32)
    return neg, pos, mean_g, "fallback_symmetric_pm2p4"


def load_fair_evolved_pool(output_dir: Path, seed: int, pool_size: int = 256) -> tuple[np.ndarray, str]:
    """Load bias-sorted empirical 256-genome pool from the seed's fair-evolved 800k mutating snapshot."""
    snap = _find_fair_mutating_snapshot(output_dir, seed)
    if snap is not None:
        z = np.load(snap)
        g = np.asarray(z["genomes"], dtype=np.float32)[np.asarray(z["alive"], dtype=bool)]
        if len(g) > 0:
            order = np.argsort(g[:, 2])
            g = g[order].copy()
            g[:, 4] = 0.0
            idx = np.floor((np.arange(pool_size) + 0.5) * len(g) / pool_size).astype(int)
            idx = np.clip(idx, 0, len(g) - 1)
            return g[idx].astype(np.float32), str(snap)
    biases = np.linspace(-4.5, 4.5, pool_size, dtype=np.float32)
    pool = np.tile(np.asarray(V02_REDUCED, dtype=np.float32), (pool_size, 1))
    pool[:, 2] = biases
    pool[:, 4] = 0.0
    return pool, "fallback_uniform_pm4p5"


def sample_k_genotypes(pool: np.ndarray, k: int) -> np.ndarray:
    idx = np.floor((np.arange(k) + 0.5) * len(pool) / k).astype(int)
    idx = np.clip(idx, 0, len(pool) - 1)
    out = pool[idx].astype(np.float32).copy()
    out[:, 4] = 0.0
    return out


def assign_k_genotypes_np(genomes: np.ndarray, alive: np.ndarray, k_genomes: np.ndarray) -> np.ndarray:
    out = np.asarray(genomes, dtype=np.float32).copy()
    live = np.flatnonzero(np.asarray(alive, dtype=bool))
    k = len(k_genomes)
    for rank, slot in enumerate(live):
        out[slot] = k_genomes[rank % k]
    out[:, 4] = 0.0
    return out


def compute_diversity_metrics(final_genomes: np.ndarray) -> dict[str, Any]:
    """Distinguish genotypic richness (unique rounded IDs) from functional policy diversity.

    Functional diversity evaluates every live agent's deterministic policy (normalized turn on a
    64-point sensory probe grid + normalized speed) and computes:
      - func_mean_pairwise_dist : mean RMS behavioral distance between distinct live agents
      - func_dispersion         : mean behavioral distance to the population policy centroid (FDis)
      - func_eff_richness_l010  : Leinster-Cobbold effective functional richness ^1D^Z (scale l=0.10)
      - func_eff_richness_l025  : Leinster-Cobbold effective functional richness ^1D^Z (scale l=0.25)
    """
    n = int(final_genomes.shape[0])
    if n == 0:
        return {
            "g_surv_final": 0,
            "g_eff_shannon_final": 0.0,
            "g_eff_simpson_final": 0.0,
            "func_mean_pairwise_dist": 0.0,
            "func_dispersion": 0.0,
            "func_eff_richness_l010": 0.0,
            "func_eff_richness_l025": 0.0,
        }

    g = np.asarray(final_genomes[:, :4], dtype=np.float64)
    # 1. Genotypic richness (discrete IDs rounded to 1e-5)
    rounded = np.round(g, 5)
    _, counts = np.unique(rounded, axis=0, return_counts=True)
    probs = counts.astype(np.float64) / float(n)
    shannon = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))
    simpson_inv = float(1.0 / np.sum(probs * probs))

    # 2. Functional diversity in policy space on the 64-point sensory grid
    # turn_norm: (N, 64) in [-1, 1]; speed_norm: (N, 1) in (0, 1)
    lin = g[:, 0:1] * PROBE_SL[None, :] + g[:, 1:2] * PROBE_SR[None, :] + g[:, 2:3]
    turn_norm = np.tanh(np.clip(lin, -40.0, 40.0))
    speed_norm = 1.0 / (1.0 + np.exp(-np.clip(g[:, 3:4], -40.0, 40.0)))

    # Scale turn features by 1/sqrt(M) so ||feat_i - feat_j||_2 == sqrt(mean_k (du_k)^2 + dv^2)
    m = float(PROBE_SL.size)
    feats = np.concatenate([turn_norm / math.sqrt(m), speed_norm], axis=1)
    centroid = np.mean(feats, axis=0, keepdims=True)
    fdis = float(np.mean(np.linalg.norm(feats - centroid, axis=1)))

    # Pairwise Euclidean distance matrix in policy space
    sq = np.sum(feats * feats, axis=1, keepdims=True)
    dist_sq = np.maximum(sq + sq.T - 2.0 * (feats @ feats.T), 0.0)
    dist = np.sqrt(dist_sq)
    mean_pw = float(np.sum(dist) / (n * (n - 1))) if n > 1 else 0.0

    # Leinster-Cobbold effective richness ^1D^Z = exp(-sum_i p_i ln((Z p)_i)), uniform p_i = 1/n
    p = np.full(n, 1.0 / float(n), dtype=np.float64)

    def _lc_richness(scale: float) -> float:
        z = np.exp(-dist / scale)
        zp = np.maximum(z @ p, 1e-15)
        return float(math.exp(-float(np.sum(p * np.log(zp)))))

    return {
        "g_surv_final": int(counts.size),
        "g_eff_shannon_final": float(math.exp(shannon)),
        "g_eff_simpson_final": simpson_inv,
        "func_mean_pairwise_dist": mean_pw,
        "func_dispersion": fdis,
        "func_eff_richness_l010": _lc_richness(0.10),
        "func_eff_richness_l025": _lc_richness(0.25),
    }


def stationarity_stats(window_rows: list[dict[str, Any]], tail_windows: int = 200) -> dict[str, Any]:
    """Compute stationarity diagnostics from per-window population time series."""
    n_win = len(window_rows)
    if n_win == 0:
        return {
            "n_mid_mean": float("nan"),
            "n_late_mean": float("nan"),
            "n_tail_mean": float("nan"),
            "n_tail_drift_per_100k": float("nan"),
            "n_tail_cv": float("nan"),
        }
    steps = np.asarray([float(r["step_end"]) for r in window_rows], dtype=np.float64)
    pops = np.asarray([float(r["population_mean"]) for r in window_rows], dtype=np.float64)

    half = n_win // 2
    q3 = (3 * n_win) // 4
    mid_slice = pops[half:q3] if q3 > half else pops
    late_slice = pops[q3:] if n_win > q3 else pops
    tail_slice = pops[-min(tail_windows, n_win):]

    # OLS slope over second half in agents per 100k steps
    x = steps[half:] / 100_000.0
    y = pops[half:]
    if x.size >= 2 and float(np.std(x)) > 1e-12:
        xc = x - np.mean(x)
        slope = float(np.sum(xc * (y - np.mean(y))) / np.sum(xc * xc))
    else:
        slope = 0.0

    t_mean = float(np.mean(tail_slice))
    t_sd = float(np.std(tail_slice, ddof=1)) if tail_slice.size > 1 else 0.0
    cv = t_sd / t_mean if t_mean > 1e-9 else float("nan")
    return {
        "n_mid_mean": float(np.mean(mid_slice)),
        "n_late_mean": float(np.mean(late_slice)),
        "n_tail_mean": t_mean,
        "n_tail_drift_per_100k": slope,
        "n_tail_cv": cv,
    }


def downsample_timeseries(window_rows: list[dict[str, Any]], target_points: int = 80) -> dict[str, list[float]]:
    """Downsample window rows into ~target_points block-averaged time-series points."""
    n_win = len(window_rows)
    if n_win == 0:
        return {"step": [], "n": [], "s": [], "burn": [], "contested": [], "disp": []}
    stride = max(1, n_win // target_points)
    out: dict[str, list[float]] = {"step": [], "n": [], "s": [], "burn": [], "contested": [], "disp": []}
    for i in range(0, n_win, stride):
        chunk = window_rows[i : i + stride]
        out["step"].append(int(chunk[-1]["step_end"]))
        out["n"].append(round(float(np.mean([float(r["population_mean"]) for r in chunk])), 3))
        out["s"].append(round(float(np.mean([float(r["standing_food_mean"]) for r in chunk])), 3))
        burns = [float(r["burn_per_agent"]) for r in chunk if math.isfinite(float(r.get("burn_per_agent", float("nan"))))]
        out["burn"].append(round(float(np.mean(burns)), 4) if burns else None)
        out["contested"].append(round(float(np.mean([float(r.get("food_contested_frac", 0.0)) for r in chunk])), 4))
        disps = [float(r["agent_dispersion_mean"]) for r in chunk if math.isfinite(float(r.get("agent_dispersion_mean", float("nan"))))]
        out["disp"].append(round(float(np.mean(disps)), 3) if disps else None)
    return out


def aggregate_timeseries(ts_list: list[dict[str, list[Any]]]) -> dict[str, Any] | None:
    """Aggregate per-seed downsampled trajectories into mean +/- SD curves."""
    valid = [t for t in ts_list if t and t.get("step")]
    if not valid:
        return None
    min_len = min(len(t["step"]) for t in valid)
    steps = valid[0]["step"][:min_len]
    agg: dict[str, Any] = {"step": steps}
    for key in ("n", "s", "burn", "contested", "disp"):
        mat = np.array([[float(t[key][j]) if t[key][j] is not None else np.nan for j in range(min_len)] for t in valid], dtype=np.float64)
        means = np.nanmean(mat, axis=0)
        sds = np.nanstd(mat, axis=0, ddof=1) if len(valid) > 1 else np.zeros(min_len)
        agg[f"{key}_mean"] = [round(float(v), 4) if math.isfinite(v) else None for v in means]
        agg[f"{key}_sd"] = [round(float(v), 4) if math.isfinite(v) else None for v in sds]
    return agg


def aggregate_div_trajectories(div_lists: list[list[dict[str, Any]]]) -> list[dict[str, Any]] | None:
    """Aggregate periodic diversity checkpoints across seeds."""
    valid = [d for d in div_lists if d]
    if not valid:
        return None
    by_step: dict[int, list[dict[str, Any]]] = {}
    for traj in valid:
        for pt in traj:
            by_step.setdefault(int(pt["step"]), []).append(pt)
    out = []
    for step in sorted(by_step):
        pts = by_step[step]
        entry: dict[str, Any] = {"step": step, "n_seeds": len(pts)}
        for k in ("population", "g_surv_final", "g_eff_shannon_final", "func_eff_richness_l010", "func_eff_richness_l025", "func_dispersion"):
            vals = [float(p[k]) for p in pts if p.get(k) is not None and math.isfinite(float(p[k]))]
            if vals:
                entry[k] = mean_sd_ci(vals)
        out.append(entry)
    return out


def generate_lhs_candidates(n_samples: int, seed: int = 3101) -> np.ndarray:
    """Generate structured anchor + Latin Hypercube 4-gene candidates (w_L, w_R, b, g_v)."""
    anchors = np.array([
        [4.870, -4.870, 0.0, 6.960],     # V02_REDUCED
        [4.870, -4.870, -2.4, 6.960],    # V02_BEST_BIAS
        [4.870, -4.870, +2.4, 6.960],    # opposite bias
        [4.870, -4.870, -4.0, 6.960],    # stronger bias
        [2.000, -2.000, -2.0, 6.960],    # weaker smell sensitivity
        [8.000, -8.000, -2.4, 6.960],    # stronger smell sensitivity
        [4.870, -4.870, -2.4, 0.500],    # slower speed (lower metabolic burn)
        [4.870, -4.870, 0.0, -0.500],    # low speed, zero bias
    ], dtype=np.float64)
    n_lhs = max(0, n_samples - len(anchors))
    if n_lhs == 0:
        return anchors[:n_samples].astype(np.float32)
    rng = np.random.default_rng(seed)
    u = np.zeros((n_lhs, 4), dtype=np.float64)
    for d in range(4):
        perm = rng.permutation(n_lhs)
        u[:, d] = (perm + rng.uniform(0.0, 1.0, size=n_lhs)) / float(n_lhs)
    lhs = MONO_BOUNDS_LOW[None, :] + u * (MONO_BOUNDS_HIGH - MONO_BOUNDS_LOW)[None, :]
    return np.vstack([anchors, lhs]).astype(np.float32)


def sample_es_offspring(
    elites: np.ndarray,
    n_offspring: int,
    rng: np.random.Generator,
    min_std: float = 0.08,
    scale: float = 1.0,
) -> np.ndarray:
    """Separable elite-weighted Gaussian ES step in 4-gene space."""
    k = len(elites)
    weights = np.log(k + 0.5) - np.log(np.arange(1, k + 1, dtype=np.float64))
    weights /= np.sum(weights)
    mean = np.sum(elites * weights[:, None], axis=0)
    var = np.sum(weights[:, None] * (elites - mean[None, :]) ** 2, axis=0)
    std = np.maximum(np.sqrt(var) * scale, min_std)
    # Include the elite mean directly as candidate 0
    offspring = rng.normal(mean[None, :], std[None, :], size=(n_offspring, 4))
    offspring[0] = mean
    offspring = np.clip(offspring, MONO_BOUNDS_LOW[None, :], MONO_BOUNDS_HIGH[None, :])
    return offspring.astype(np.float32)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclude nested dicts/lists from flat CSV
    flat_rows = [
        {k: v for k, v in r.items() if not isinstance(v, (dict, list))}
        for r in rows
    ]
    fields = sorted({k for r in flat_rows for k in r})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(flat_rows)


def tail_mean(rows: list[dict[str, Any]], key: str, tail_windows: int = 200) -> float:
    tail = rows[-min(tail_windows, len(rows)):]
    vals = [float(r[key]) for r in tail if key in r and r[key] is not None and math.isfinite(float(r[key]))]
    return float(np.mean(vals)) if vals else float("nan")


def tail_max_abs(rows: list[dict[str, Any]], key: str) -> float:
    vals = [abs(float(r[key])) for r in rows if key in r and r[key] is not None and math.isfinite(float(r[key]))]
    return float(max(vals)) if vals else float("nan")


def _base_spec(**overrides: Any) -> dict[str, Any]:
    spec: dict[str, Any] = dict(
        name="",
        sigma_mut=0.0,
        fixed=None,
        init="reduced",
        fair_eat=True,
        fair_births=True,
        step_turn_noise=0.0,
        ou_tau=0.0,
        ou_sigma=0.0,
        rademacher_turn=False,
        uniform_turn=False,
        dev_dimorphism=False,
        dev_pool_mode=False,
        pos_frac=None,
        k_genotypes=None,
        patchy_food=False,
        smell_sigma=10.0,
        regrow_delay=5,
        n_max=512,
        total_steps=None,
        div_check_every=None,
    )
    spec.update(overrides)
    return spec


def condition_specs(mode: str) -> list[dict[str, Any]]:
    if mode == "fair-core-and-nfds":
        return [
            _base_spec(name="mutating", sigma_mut=0.1, init="reduced"),
            _base_spec(name="frozen_reduced", sigma_mut=0.0, fixed=V02_REDUCED, init="reduced"),
            _base_spec(name="frozen_evolved_mean", sigma_mut=0.0, init="evolved_mean"),
            _base_spec(name="morph_neg_frozen", sigma_mut=0.0, init="morph_mix", pos_frac=0.0),
            _base_spec(name="morph_pos_frozen", sigma_mut=0.0, init="morph_mix", pos_frac=1.0),
            _base_spec(name="two_morph_frozen", sigma_mut=0.0, init="morph_mix", pos_frac=0.5),
            _base_spec(name="nfds_init_10pct_pos", sigma_mut=0.0, init="morph_mix", pos_frac=0.1),
            _base_spec(name="nfds_init_90pct_pos", sigma_mut=0.0, init="morph_mix", pos_frac=0.9),
            _base_spec(name="frozen_dev_dimorphism", sigma_mut=0.0, init="morph_mix", pos_frac=0.5, dev_dimorphism=True),
        ]

    if mode == "fair-dose-sweep":
        return [
            _base_spec(name="dose_sigma_0p00", sigma_mut=0.00, fixed=V02_REDUCED, init="reduced"),
            _base_spec(name="dose_sigma_0p02", sigma_mut=0.02, init="reduced"),
            _base_spec(name="dose_sigma_0p05", sigma_mut=0.05, init="reduced"),
            _base_spec(name="dose_sigma_0p10", sigma_mut=0.10, init="reduced"),
            _base_spec(name="dose_sigma_0p20", sigma_mut=0.20, init="reduced"),
        ]

    if mode == "fair-richness-and-horizon":
        return [
            _base_spec(name="frozen_k4_heritable", init="k_pool", k_genotypes=4, div_check_every=100_000),
            _base_spec(name="frozen_k8_heritable", init="k_pool", k_genotypes=8, div_check_every=100_000),
            _base_spec(name="frozen_k16_heritable", init="k_pool", k_genotypes=16, div_check_every=100_000),
            _base_spec(name="frozen_k64_heritable", init="k_pool", k_genotypes=64, div_check_every=100_000),
            _base_spec(name="frozen_dev_pool", init="k_pool", k_genotypes=64, dev_pool_mode=True, div_check_every=100_000),
            _base_spec(name="frozen_k64_heritable_3p2m", init="k_pool", k_genotypes=64, total_steps=3_200_000, div_check_every=100_000),
        ]

    if mode == "fair-iid-noise-and-limits":
        blind_genome = (0.0, 0.0, 0.0, 6.960, 0.0)
        specs = []
        for s_val, tag in [
            (0.5, "0p5"), (1.5, "1p5"), (2.5, "2p5"), (5.0, "5p0"),
            (7.5, "7p5"), (10.0, "10p0"), (12.5, "12p5"), (25.0, "25p0"),
        ]:
            specs.append(_base_spec(name=f"frozen_step_noise_{tag}", fixed=V02_REDUCED, init="reduced", step_turn_noise=s_val))
        specs.append(_base_spec(name="rademacher_bang_bang", fixed=blind_genome, init="blind", rademacher_turn=True))
        specs.append(_base_spec(name="uniform_blind_walk", fixed=blind_genome, init="blind", uniform_turn=True))
        return specs

    if mode == "fair-correlated-noise":
        specs = []
        for tau, tau_tag in [(5.0, "5"), (25.0, "25"), (100.0, "100"), (500.0, "500")]:
            for sig, sig_tag in [(2.5, "2p5"), (4.5, "4p5"), (10.0, "10p0")]:
                specs.append(_base_spec(
                    name=f"ou_tau_{tau_tag}_sigma_{sig_tag}",
                    fixed=V02_REDUCED,
                    init="reduced",
                    ou_tau=tau,
                    ou_sigma=sig,
                ))
        # Lifetime-constant random Gaussian bias at birth (tau -> inf, sigma = 4.5 -> Var(b) = 20.25)
        specs.append(_base_spec(
            name="ou_tau_inf_sigma_4p5",
            fixed=V02_REDUCED,
            init="reduced",
            ou_tau=float("inf"),
            ou_sigma=4.5,
        ))
        return specs

    if mode == "fair-ou-bracket":
        specs = []
        for tau, tau_tag in [(1.0, "1"), (2.0, "2"), (3.0, "3"), (10.0, "10")]:
            specs.append(_base_spec(
                name=f"ou_tau_{tau_tag}_sigma_4p5",
                fixed=V02_REDUCED,
                init="reduced",
                ou_tau=tau,
                ou_sigma=4.5,
            ))
        specs.append(_base_spec(
            name="ou_tau_2_sigma_2p5",
            fixed=V02_REDUCED,
            init="reduced",
            ou_tau=2.0,
            ou_sigma=2.5,
        ))
        return specs

    raise ValueError(f"Unknown standard mode: {mode}")


def generality_regimes() -> list[dict[str, Any]]:
    return [
        dict(name="baseline", smell_sigma=10.0, regrow_delay=5, patchy_food=False, n_max=512, eval_seeds=DEFAULT_SEEDS),
        dict(name="smell5", smell_sigma=5.0, regrow_delay=5, patchy_food=False, n_max=512, eval_seeds=[1101, 1102, 1103, 1104]),
        dict(name="smell20", smell_sigma=20.0, regrow_delay=5, patchy_food=False, n_max=512, eval_seeds=[1101, 1102, 1103, 1104]),
        dict(name="regrow15", smell_sigma=10.0, regrow_delay=15, patchy_food=False, n_max=512, eval_seeds=[1101, 1102, 1103, 1104]),
        dict(name="regrow3", smell_sigma=10.0, regrow_delay=3, patchy_food=False, n_max=768, eval_seeds=[1101, 1102, 1103, 1104]),
        dict(name="patchy", smell_sigma=10.0, regrow_delay=5, patchy_food=True, n_max=512, eval_seeds=[1101, 1102, 1103, 1104]),
    ]


def build_jax_runners():
    """Construct JIT-compiled fair-V0.2 runners (full window + fast batched monomorphic evaluator)."""
    import jax
    import jax.numpy as jnp
    from foraging_v02.config import ConfigV02
    from foraging_v02.env import (
        StateV02,
        WindowResult,
        _agent_dispersion,
        _regrow,
        _sense_food,
        init_state as init_state_v02,
        toroidal_distance,
    )

    def _eat_fair(state: StateV02, pos: jax.Array, config: ConfigV02, fair_eat: bool):
        food_dist = toroidal_distance(pos[:, None, :], state.food_positions[None, :, :], config.world_size)
        can_eat = (food_dist <= config.eat_radius) & state.alive[:, None] & state.food_alive[None, :]
        n_eaters = jnp.sum(can_eat.astype(jnp.int32), axis=0)
        has_eater = n_eaters > 0
        contested = jnp.sum((n_eaters >= 2).astype(jnp.int32))
        if fair_eat:
            rng, eat_key = jax.random.split(state.rng)
            state = state._replace(rng=rng)
            priority = jax.random.uniform(eat_key, (config.n_max, config.n_food), dtype=jnp.float32) + 1.0
            winner_idx = jnp.argmax(jnp.where(can_eat, priority, 0.0), axis=0)
        else:
            winner_idx = jnp.argmax(can_eat.astype(jnp.int32), axis=0)
        agent_idx = jnp.arange(config.n_max, dtype=jnp.int32)[:, None]
        winner_mask = can_eat & has_eater[None, :] & (agent_idx == winner_idx[None, :])
        eaten_count = jnp.sum(winner_mask, axis=1).astype(jnp.int32)
        food_alive = state.food_alive & ~has_eater
        food_timer = jnp.where(has_eater, config.regrow_delay, state.food_timer)
        return state, eaten_count, food_alive, food_timer, jnp.sum(has_eater).astype(jnp.int32), contested

    def _births_fair(
        state: StateV02,
        ou_noise: jax.Array,
        energy: jax.Array,
        config: ConfigV02,
        morph_neg: jax.Array,
        morph_pos: jax.Array,
        dev_pool: jax.Array,
        ou_sigma: jax.Array,
        fair_births: bool,
        dev_dimorphism: bool,
        dev_pool_mode: bool,
        ou_enabled: bool,
    ):
        wants = state.alive & (energy >= config.repro_threshold)
        free = ~state.alive
        if fair_births:
            rng, p_key, f_key, mut_key, heading_key, dev_key, ou_key = jax.random.split(state.rng, 7)
            p_scores = jnp.where(wants, jax.random.uniform(p_key, (config.n_max,), dtype=jnp.float32), 2.0)
            f_scores = jnp.where(free, jax.random.uniform(f_key, (config.n_max,), dtype=jnp.float32), 2.0)
            parent_order = jnp.argsort(p_scores)
            free_order = jnp.argsort(f_scores)
        else:
            rng, mut_key, heading_key, dev_key, ou_key = jax.random.split(state.rng, 5)
            parent_order = jnp.argsort(~wants, stable=True)
            free_order = jnp.argsort(~free, stable=True)

        n_wants = jnp.sum(wants)
        n_free = jnp.sum(free)
        n_births = jnp.minimum(jnp.minimum(n_wants, n_free), config.b_max).astype(jnp.int32)
        capped = (jnp.minimum(n_wants, n_free) >= config.b_max) & (config.b_max > 0)

        birth_i = jnp.arange(config.b_max, dtype=jnp.int32)
        active_birth = birth_i < n_births
        parent_idx = parent_order[: config.b_max]
        child_idx = free_order[: config.b_max]

        if dev_pool_mode:
            pool_idx = jax.random.randint(dev_key, (config.b_max,), 0, dev_pool.shape[0])
            child_genomes = dev_pool[pool_idx]
            child_genomes = child_genomes.at[:, 4].set(0.0)
        elif dev_dimorphism:
            is_pos_child = jax.random.bernoulli(dev_key, p=0.5, shape=(config.b_max,))
            child_genomes = jnp.where(is_pos_child[:, None], morph_pos[None, :], morph_neg[None, :])
            child_genomes = child_genomes.at[:, 4].set(0.0)
        else:
            mutation = jax.random.normal(mut_key, (config.b_max, config.genome_dim), dtype=jnp.float32) * config.sigma_mut
            mutation = mutation.at[:, 4].set(0.0)
            child_genomes = state.genomes[parent_idx] + mutation
            child_genomes = child_genomes.at[:, 4].set(0.0)

        if ou_enabled:
            child_ou = jax.random.normal(ou_key, (config.b_max,), dtype=jnp.float32) * ou_sigma
            ou_noise = ou_noise.at[child_idx].set(jnp.where(active_birth, child_ou, ou_noise[child_idx]))

        child_heading = jax.random.uniform(heading_key, (config.b_max,), minval=-jnp.pi, maxval=jnp.pi, dtype=jnp.float32)
        child_energy = energy[parent_idx] * config.repro_phi
        parent_energy = energy[parent_idx] * (1.0 - config.repro_phi)

        genomes = state.genomes.at[child_idx].set(jnp.where(active_birth[:, None], child_genomes, state.genomes[child_idx]))
        pos = state.pos.at[child_idx].set(jnp.where(active_birth[:, None], state.pos[parent_idx], state.pos[child_idx]))
        heading = state.heading.at[child_idx].set(jnp.where(active_birth, child_heading, state.heading[child_idx]))
        energy = energy.at[parent_idx].set(jnp.where(active_birth, parent_energy, energy[parent_idx]))
        energy = energy.at[child_idx].set(jnp.where(active_birth, child_energy, energy[child_idx]))
        alive = state.alive.at[child_idx].set(jnp.where(active_birth, True, state.alive[child_idx]))
        age = state.age.at[child_idx].set(jnp.where(active_birth, 0, state.age[child_idx]))
        lineage_depth = state.lineage_depth.at[child_idx].set(
            jnp.where(active_birth, state.lineage_depth[parent_idx] + 1, state.lineage_depth[child_idx])
        )
        lineage_root = state.lineage_root.at[child_idx].set(
            jnp.where(active_birth, state.lineage_root[parent_idx], state.lineage_root[child_idx])
        )
        n_offspring = state.n_offspring.at[parent_idx].add(active_birth.astype(jnp.int32))
        n_offspring = state.n_offspring.at[child_idx].set(jnp.where(active_birth, 0, n_offspring[child_idx]))

        parent_slots = jnp.where(active_birth, parent_idx, -1)
        child_slots = jnp.where(active_birth, child_idx, -1)

        new_state = state._replace(
            rng=rng,
            genomes=genomes,
            pos=pos,
            heading=heading,
            energy=energy,
            alive=alive,
            age=age,
            lineage_depth=lineage_depth,
            lineage_root=lineage_root,
            n_offspring=n_offspring,
        )
        return new_state, ou_noise, n_births, capped.astype(jnp.int32), parent_slots, child_slots

    def _regrow_control(state: StateV02, config: ConfigV02, patchy_food: bool) -> StateV02:
        if not patchy_food:
            return _regrow(state, config)
        rng, center_key, offset_key = jax.random.split(state.rng, 3)
        centers = jnp.asarray(
            [[25.0, 25.0], [25.0, 75.0], [75.0, 25.0], [75.0, 75.0]],
            dtype=jnp.float32,
        ) * (config.world_size / 100.0)
        c_idx = jax.random.randint(center_key, (config.n_food,), 0, 4)
        offsets = jax.random.normal(offset_key, (config.n_food, 2), dtype=jnp.float32) * (0.10 * config.world_size)
        random_positions = (centers[c_idx] + offsets) % config.world_size
        dead = ~state.food_alive
        timer = jnp.where(dead, jnp.maximum(state.food_timer - 1, 0), 0)
        regrow_now = dead & (timer == 0)
        food_alive = state.food_alive | regrow_now
        food_positions = jnp.where(regrow_now[:, None], random_positions, state.food_positions)
        food_timer = jnp.where(food_alive, 0, timer)
        return state._replace(rng=rng, food_alive=food_alive, food_positions=food_positions, food_timer=food_timer)

    def _step_revision(
        state: StateV02,
        ou_noise: jax.Array,
        config: ConfigV02,
        morph_neg: jax.Array,
        morph_pos: jax.Array,
        dev_pool: jax.Array,
        step_turn_noise: jax.Array,
        ou_rho: jax.Array,
        ou_innov_sd: jax.Array,
        ou_sigma: jax.Array,
        fair_eat: bool,
        fair_births: bool,
        dev_dimorphism: bool,
        dev_pool_mode: bool,
        rademacher_turn: bool,
        uniform_turn: bool,
        patchy_food: bool,
        iid_noise_enabled: bool,
        ou_enabled: bool,
        compute_full_frame: bool,
    ):
        state = _regrow_control(state, config, patchy_food)
        left_smell, right_smell = _sense_food(state, config)
        neutral_ref = jnp.asarray(config.neutral_ref_genome, dtype=jnp.float32)
        controller_genomes = jnp.where(config.neutral_genome_mode, neutral_ref[None, :], state.genomes)

        if rademacher_turn:
            rng, noise_key = jax.random.split(state.rng)
            state = state._replace(rng=rng)
            sign = jnp.where(jax.random.bernoulli(noise_key, p=0.5, shape=(config.n_max,)), 1.0, -1.0).astype(jnp.float32)
            turn = sign * config.max_turn
        elif uniform_turn:
            rng, noise_key = jax.random.split(state.rng)
            state = state._replace(rng=rng)
            turn = jax.random.uniform(
                noise_key, (config.n_max,), minval=-config.max_turn, maxval=config.max_turn, dtype=jnp.float32
            )
        else:
            if ou_enabled:
                rng, noise_key = jax.random.split(state.rng)
                state = state._replace(rng=rng)
                ou_noise = ou_rho * ou_noise + ou_innov_sd * jax.random.normal(noise_key, (config.n_max,), dtype=jnp.float32)
                noise = ou_noise
            elif iid_noise_enabled:
                rng, noise_key = jax.random.split(state.rng)
                state = state._replace(rng=rng)
                noise = jax.random.normal(noise_key, (config.n_max,), dtype=jnp.float32) * step_turn_noise
            else:
                noise = 0.0
            turn = jnp.tanh(
                controller_genomes[:, 0] * left_smell
                + controller_genomes[:, 1] * right_smell
                + controller_genomes[:, 2]
                + noise
            ) * config.max_turn

        speed = (
            jax.nn.sigmoid(controller_genomes[:, 3]) * config.max_speed
            if config.evolve_speed
            else jnp.ones((config.n_max,), dtype=jnp.float32)
        )
        new_heading_raw = state.heading + turn
        direction = jnp.stack([jnp.cos(new_heading_raw), jnp.sin(new_heading_raw)], axis=1)
        new_pos_raw = (state.pos + speed[:, None] * direction) % config.world_size
        pos = jnp.where(state.alive[:, None], new_pos_raw, state.pos)
        heading = jnp.where(state.alive, new_heading_raw, state.heading)

        state, eaten_count, food_alive, food_timer, food_eaten_total, contested_food = _eat_fair(
            state, pos, config, fair_eat
        )
        burn = jnp.where(
            state.alive,
            config.metabolic_base + config.move_cost * speed + config.age_cost * state.age.astype(jnp.float32),
            0.0,
        )
        energy_pre_death = state.energy - burn + eaten_count.astype(jnp.float32) * config.food_energy
        died_now = state.alive & (energy_pre_death <= 0.0)
        death_energy = jnp.sum(jnp.where(died_now, energy_pre_death, 0.0))
        alive_after_death = state.alive & ~died_now
        energy_after_death = jnp.where(alive_after_death, energy_pre_death, 0.0)
        age = jnp.where(alive_after_death, state.age + 1, state.age)

        state = state._replace(
            step=state.step + 1,
            pos=pos,
            heading=heading,
            energy=energy_after_death,
            alive=alive_after_death,
            age=age,
            food_alive=food_alive,
            food_timer=food_timer,
        )
        state, ou_noise, births, capped, parent_slots, child_slots = _births_fair(
            state, ou_noise, energy_after_death, config, morph_neg, morph_pos, dev_pool,
            ou_sigma, fair_births, dev_dimorphism, dev_pool_mode, ou_enabled,
        )
        population = jnp.sum(state.alive).astype(jnp.float32)
        if not compute_full_frame:
            return (state, ou_noise), (population, jnp.sum(state.food_alive).astype(jnp.float32), jnp.sum(burn))

        death_slots = jnp.where(died_now, jnp.arange(config.n_max, dtype=jnp.int32), -1)
        death_offspring_counts = jnp.where(died_now, state.n_offspring, 0)
        energy_live = jnp.where(state.alive, state.energy, 0.0)
        energy_mean = jnp.where(population > 0, jnp.sum(energy_live) / population, 0.0)
        energy_std = jnp.where(
            population > 0,
            jnp.sqrt(jnp.sum(jnp.where(state.alive, (state.energy - energy_mean) ** 2, 0.0)) / population),
            0.0,
        )
        age_live = jnp.where(state.alive, state.age, 0)
        lineage_live = jnp.where(state.alive, state.lineage_depth, 0)
        sample_dispersion = (state.step % 10) == 0
        dispersion = jnp.where(sample_dispersion, _agent_dispersion(state, config), jnp.nan)
        frame = (
            population,
            births.astype(jnp.float32),
            jnp.sum(died_now).astype(jnp.float32),
            capped.astype(jnp.float32),
            jnp.sum(state.energy),
            energy_mean,
            energy_std,
            jnp.sum(state.food_alive).astype(jnp.float32),
            food_eaten_total.astype(jnp.float32),
            jnp.sum(burn),
            death_energy,
            jnp.where(population > 0, jnp.sum(age_live) / population, 0.0),
            jnp.max(age_live),
            jnp.where(population > 0, jnp.sum(lineage_live) / population, 0.0),
            jnp.max(lineage_live),
            dispersion,
            parent_slots,
            child_slots,
            births,
            death_slots,
            death_offspring_counts,
            contested_food.astype(jnp.float32),
        )
        return (state, ou_noise), frame

    @partial(
        jax.jit,
        static_argnames=(
            "config", "fair_eat", "fair_births", "dev_dimorphism", "dev_pool_mode",
            "rademacher_turn", "uniform_turn", "patchy_food", "iid_noise_enabled", "ou_enabled",
        ),
    )
    def run_window_revision(
        state: StateV02,
        ou_noise: jax.Array,
        config: ConfigV02,
        morph_neg: jax.Array,
        morph_pos: jax.Array,
        dev_pool: jax.Array,
        step_turn_noise: jax.Array,
        ou_rho: jax.Array,
        ou_innov_sd: jax.Array,
        ou_sigma: jax.Array,
        fair_eat: bool = True,
        fair_births: bool = True,
        dev_dimorphism: bool = False,
        dev_pool_mode: bool = False,
        rademacher_turn: bool = False,
        uniform_turn: bool = False,
        patchy_food: bool = False,
        iid_noise_enabled: bool = False,
        ou_enabled: bool = False,
    ) -> tuple[WindowResult, jax.Array, jax.Array]:
        def body(carry, _):
            s, ou = carry
            return _step_revision(
                s, ou, config, morph_neg, morph_pos, dev_pool,
                step_turn_noise, ou_rho, ou_innov_sd, ou_sigma,
                fair_eat, fair_births, dev_dimorphism, dev_pool_mode,
                rademacher_turn, uniform_turn, patchy_food, iid_noise_enabled, ou_enabled,
                True,
            )

        (final_state, final_ou), frames = jax.lax.scan(body, (state, ou_noise), xs=None, length=config.metric_window)
        (
            population, births, deaths, capped, energy_total, energy_mean, energy_std,
            standing_food, food_eaten, burn, death_energy, age_mean, age_max, depth_mean,
            depth_max, dispersion, parent_slots, child_slots, birth_counts, death_slots,
            death_offspring_counts, contested_food,
        ) = frames
        win = WindowResult(
            state=final_state,
            population=population,
            births=births,
            deaths=deaths,
            births_capped=capped,
            energy_total=energy_total,
            energy_mean=energy_mean,
            energy_std=energy_std,
            standing_food=standing_food,
            food_eaten=food_eaten,
            metabolic_burn=burn,
            death_energy=death_energy,
            age_mean=age_mean,
            age_max=age_max,
            lineage_depth_mean=depth_mean,
            lineage_depth_max=depth_max,
            agent_dispersion=dispersion,
            birth_parent_slots=parent_slots,
            birth_child_slots=child_slots,
            birth_counts=birth_counts,
            death_slots=death_slots,
            death_offspring_counts=death_offspring_counts,
        )
        return win, final_ou, contested_food

    @partial(jax.jit, static_argnames=("config", "patchy_food", "n_windows", "tail_windows"))
    def eval_monomorphic_batch(
        genomes_batch: jax.Array,  # (B, 5)
        keys_batch: jax.Array,     # (B, 2) PRNG keys
        patchy_food_pos: jax.Array,  # (B, n_food, 2)
        config: ConfigV02,
        patchy_food: bool,
        n_windows: int,
        tail_windows: int,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Fast vmapped evaluation of B monomorphic genomes on identical fair-V0.2 physics."""
        dummy_morph = jnp.zeros((5,), dtype=jnp.float32)
        dummy_pool = jnp.zeros((2, 5), dtype=jnp.float32)
        zero_s = jnp.asarray(0.0, dtype=jnp.float32)

        def eval_one(genome_5: jax.Array, rng_key: jax.Array, init_food_pos: jax.Array):
            st = init_state_v02(config, rng_key)
            g = jnp.where(st.alive[:, None], genome_5[None, :], st.genomes)
            st = st._replace(genomes=g)
            if patchy_food:
                st = st._replace(food_positions=init_food_pos)
            ou = jnp.zeros((config.n_max,), dtype=jnp.float32)

            def step_body(carry, _):
                s, o = carry
                return _step_revision(
                    s, o, config, dummy_morph, dummy_morph, dummy_pool,
                    zero_s, zero_s, zero_s, zero_s,
                    True, True, False, False, False, False, patchy_food, False, False, False,
                )

            def win_body(carry, _):
                carry, (pop, sf, brn) = jax.lax.scan(step_body, carry, xs=None, length=config.metric_window)
                return carry, (jnp.mean(pop), jnp.mean(sf), jnp.sum(brn) / jnp.maximum(jnp.sum(pop), 1.0))

            _, (win_pop, win_sf, win_burn) = jax.lax.scan(win_body, (st, ou), xs=None, length=n_windows)
            return (
                jnp.mean(win_pop[-tail_windows:]),
                jnp.mean(win_sf[-tail_windows:]),
                jnp.mean(win_burn[-tail_windows:]),
            )

        return jax.vmap(eval_one)(genomes_batch, keys_batch, patchy_food_pos)

    return run_window_revision, eval_monomorphic_batch


def _patchy_food_np(seed: int, n_food: int, world_size: float) -> np.ndarray:
    rng_np = np.random.default_rng(int(seed) + 777)
    centers = np.array([[25.0, 25.0], [25.0, 75.0], [75.0, 25.0], [75.0, 75.0]], dtype=np.float32) * (world_size / 100.0)
    c_idx = rng_np.integers(0, 4, size=n_food)
    offsets = rng_np.normal(0.0, 0.10 * world_size, size=(n_food, 2)).astype(np.float32)
    return ((centers[c_idx] + offsets) % world_size).astype(np.float32)


def run_single_condition(
    run_window_revision,
    spec: dict[str, Any],
    seed: int,
    mode: str,
    base_dir: Path,
    default_steps: int,
    metric_window: int,
    snapshot_every: int,
    morph_neg_np: np.ndarray,
    morph_pos_np: np.ndarray,
    evolved_mean_np: np.ndarray,
    dev_pool_np: np.ndarray,
    morph_source: str,
    pool_source: str,
    force: bool = False,
    fixed_override: tuple[float, float, float, float, float] | None = None,
) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp
    from foraging_v02.config import ConfigV02, save_config as save_config_v02
    from foraging_v02.env import init_state as init_state_v02
    from foraging_v02.metrics import summarize_window as summarize_window_v02
    from foraging_v02.snapshot import save_snapshot as save_snapshot_v02

    cond = spec["name"]
    run_dir = base_dir / f"seed_{seed}" / cond
    summary_path = run_dir / "summary.json"
    if summary_path.is_file() and not force:
        return json.loads(summary_path.read_text(encoding="utf-8"))

    total_steps = int(spec["total_steps"]) if spec.get("total_steps") is not None else int(default_steps)
    fixed_g = fixed_override if fixed_override is not None else spec.get("fixed")
    if spec["init"] == "evolved_mean":
        fixed_g = tuple(float(x) for x in evolved_mean_np)

    # When sigma_mut == 0 and no developmental pool/dimorphism, state.genomes stays exact copy of init genome;
    # keep neutral_genome_mode=False for per-seed evolved_mean / custom_fixed to share one JIT compile.
    use_neutral = (fixed_g is not None) and (spec["init"] not in ("evolved_mean", "custom_fixed"))
    config = replace(
        ConfigV02(),
        master_seed=int(seed),
        output_dir=str(base_dir),
        total_steps=total_steps,
        metric_window=int(metric_window),
        snapshot_every=int(snapshot_every),
        repro_threshold=300.0,
        smell_sigma=float(spec.get("smell_sigma", 10.0)),
        regrow_delay=int(spec.get("regrow_delay", 5)),
        n_max=int(spec.get("n_max", 512)),
        sigma_mut=float(spec["sigma_mut"]),
        neutral_genome_mode=use_neutral,
        neutral_ref_genome=fixed_g if use_neutral else ConfigV02().neutral_ref_genome,
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    save_config_v02(config, run_dir / "config.json")
    state = init_state_v02(config, jax.random.PRNGKey(config.master_seed))

    if spec["init"] == "reduced":
        g = np.asarray(state.genomes, dtype=np.float32).copy()
        g[np.asarray(state.alive, dtype=bool)] = np.asarray(V02_REDUCED, dtype=np.float32)
        state = state._replace(genomes=jnp.asarray(g))
    elif spec["init"] == "evolved_mean":
        g = np.asarray(state.genomes, dtype=np.float32).copy()
        g[np.asarray(state.alive, dtype=bool)] = np.asarray(evolved_mean_np, dtype=np.float32)
        state = state._replace(genomes=jnp.asarray(g))
    elif spec["init"] in ("blind", "custom_fixed"):
        g = np.asarray(state.genomes, dtype=np.float32).copy()
        g[np.asarray(state.alive, dtype=bool)] = np.asarray(fixed_g, dtype=np.float32)
        state = state._replace(genomes=jnp.asarray(g))
    elif spec["init"] == "morph_mix":
        g = assign_morph_genomes_np(state.genomes, state.alive, morph_neg_np, morph_pos_np, float(spec["pos_frac"]))
        state = state._replace(genomes=jnp.asarray(g))
    elif spec["init"] == "k_pool":
        k_gens = sample_k_genotypes(dev_pool_np, int(spec["k_genotypes"]))
        g = assign_k_genotypes_np(state.genomes, state.alive, k_gens)
        state = state._replace(genomes=jnp.asarray(g))

    if bool(spec.get("patchy_food", False)):
        patchy_pos = _patchy_food_np(seed, config.n_food, config.world_size)
        state = state._replace(food_positions=jnp.asarray(patchy_pos, dtype=jnp.float32))

    ou_tau = float(spec.get("ou_tau", 0.0))
    ou_sigma = float(spec.get("ou_sigma", 0.0))
    ou_enabled = ou_sigma > 0.0 and ou_tau > 0.0
    ou_rho_f, ou_innov_f = ou_params(ou_tau, ou_sigma) if ou_enabled else (0.0, 0.0)
    if ou_enabled:
        rng_ou = np.random.default_rng(int(seed) + 9901)
        ou_noise = jnp.asarray(rng_ou.normal(0.0, ou_sigma, size=(config.n_max,)), dtype=jnp.float32)
    else:
        ou_noise = jnp.zeros((config.n_max,), dtype=jnp.float32)

    step_turn_noise = float(spec.get("step_turn_noise", 0.0))
    iid_noise_enabled = (step_turn_noise > 0.0) and not ou_enabled

    morph_neg = jnp.asarray(morph_neg_np, dtype=jnp.float32)
    morph_pos = jnp.asarray(morph_pos_np, dtype=jnp.float32)
    dev_pool = jnp.asarray(dev_pool_np, dtype=jnp.float32)
    step_noise_arr = jnp.asarray(step_turn_noise, dtype=jnp.float32)
    ou_rho_arr = jnp.asarray(ou_rho_f, dtype=jnp.float32)
    ou_innov_arr = jnp.asarray(ou_innov_f, dtype=jnp.float32)
    ou_sigma_arr = jnp.asarray(ou_sigma, dtype=jnp.float32)

    prev_energy = float(np.asarray(jnp.sum(state.energy)))
    window_rows: list[dict[str, Any]] = []
    div_trajectory: list[dict[str, Any]] = []
    div_check_every = spec.get("div_check_every")

    save_snapshot_v02(run_dir, cond, state)
    if div_check_every:
        init_g = np.asarray(state.genomes, dtype=np.float32)[np.asarray(state.alive, dtype=bool)]
        div_trajectory.append({"step": 0, "population": int(init_g.shape[0]), **compute_diversity_metrics(init_g)})

    n_windows = config.total_steps // config.metric_window
    for i in range(n_windows):
        win, ou_noise, contested_arr = run_window_revision(
            state,
            ou_noise,
            config,
            morph_neg,
            morph_pos,
            dev_pool,
            step_noise_arr,
            ou_rho_arr,
            ou_innov_arr,
            ou_sigma_arr,
            fair_eat=bool(spec["fair_eat"]),
            fair_births=bool(spec["fair_births"]),
            dev_dimorphism=bool(spec["dev_dimorphism"]),
            dev_pool_mode=bool(spec.get("dev_pool_mode", False)),
            rademacher_turn=bool(spec.get("rademacher_turn", False)),
            uniform_turn=bool(spec.get("uniform_turn", False)),
            patchy_food=bool(spec.get("patchy_food", False)),
            iid_noise_enabled=iid_noise_enabled,
            ou_enabled=ou_enabled,
        )
        state = win.state
        metrics = summarize_window_v02(config, win, i * config.metric_window, prev_energy)
        prev_energy = metrics["energy_total"]
        pop_sum = float(np.sum(np.asarray(win.population, dtype=np.float64)))
        burn_sum = float(np.sum(np.asarray(win.metabolic_burn, dtype=np.float64)))
        food_sum = float(np.sum(np.asarray(win.food_eaten, dtype=np.float64)))
        cont_sum = float(np.sum(np.asarray(contested_arr, dtype=np.float64)))
        metrics["burn_per_agent"] = burn_sum / pop_sum if pop_sum > 0 else float("nan")
        metrics["food_contested_sum"] = cont_sum
        metrics["food_contested_frac"] = cont_sum / food_sum if food_sum > 0 else 0.0
        metrics["bias_var"] = float(metrics["bias_std"]) ** 2
        window_rows.append(metrics)

        step_end = int(metrics["step_end"])
        if step_end % config.snapshot_every == 0 or step_end == config.total_steps:
            save_snapshot_v02(run_dir, cond, state)
        if div_check_every and (step_end % int(div_check_every) == 0 or step_end == config.total_steps):
            live_g = np.asarray(state.genomes, dtype=np.float32)[np.asarray(state.alive, dtype=bool)]
            div_trajectory.append({"step": step_end, "population": int(live_g.shape[0]), **compute_diversity_metrics(live_g)})

    write_csv(run_dir / "windows.csv", window_rows)

    final_alive = np.asarray(state.alive, dtype=bool)
    final_genomes = np.asarray(state.genomes, dtype=np.float32)[final_alive]
    n_final = int(final_genomes.shape[0])
    pos_bias_share_final = float(np.mean(final_genomes[:, 2] > 0.0)) if n_final > 0 else 0.0
    span = float(morph_pos_np[2] - morph_neg_np[2])
    pos_share_tail = None
    if spec["init"] == "morph_mix" and abs(span) > 1e-6:
        tail_s = [
            (float(r["bias_mean"]) - float(morph_neg_np[2])) / span
            for r in window_rows[-min(200, len(window_rows)):]
            if float(r["population_mean"]) > 0
        ]
        pos_share_tail = float(np.mean(tail_s)) if tail_s else None

    st_stats = stationarity_stats(window_rows, tail_windows=200)
    div_stats = compute_diversity_metrics(final_genomes)

    row: dict[str, Any] = {
        "mode": mode,
        "seed": int(seed),
        "condition": cond,
        "run_dir": str(run_dir),
        "total_steps": total_steps,
        "n_tail": tail_mean(window_rows, "population_mean"),
        "standing_food_tail": tail_mean(window_rows, "standing_food_mean"),
        "burn_per_agent_tail": tail_mean(window_rows, "burn_per_agent"),
        "dispersion_tail": tail_mean(window_rows, "agent_dispersion_mean"),
        "contested_food_frac_tail": tail_mean(window_rows, "food_contested_frac"),
        "bias_var_tail": tail_mean(window_rows, "bias_var"),
        "births_per_step_tail": tail_mean(window_rows, "births_per_step"),
        "audit_max_abs": tail_max_abs(window_rows, "energy_audit_residual"),
        "slot_frac_max": max(float(r["population_frac_of_nmax"]) for r in window_rows),
        "final_agents": n_final,
        "pos_bias_share_final": pos_bias_share_final,
        "pos_share_tail": pos_share_tail,
        "morph_source": pool_source if spec["init"] == "k_pool" else morph_source,
        "fair_eat": bool(spec["fair_eat"]),
        "fair_births": bool(spec["fair_births"]),
        "step_turn_noise": step_turn_noise,
        "ou_tau": "inf" if math.isinf(ou_tau) else ou_tau,
        "ou_sigma": ou_sigma,
        "rademacher_turn": bool(spec.get("rademacher_turn", False)),
        "uniform_turn": bool(spec.get("uniform_turn", False)),
        "dev_dimorphism": bool(spec["dev_dimorphism"]),
        "dev_pool_mode": bool(spec.get("dev_pool_mode", False)),
        "k_genotypes": spec.get("k_genotypes"),
        "init_pos_frac": spec["pos_frac"],
        **st_stats,
        **div_stats,
        "timeseries": downsample_timeseries(window_rows, target_points=80),
        "div_trajectory": div_trajectory if div_trajectory else None,
        "status": "done",
    }
    if fixed_g is not None:
        row["fixed_genome"] = [round(float(x), 5) for x in fixed_g]
    row = sanitize_json(row)
    summary_path.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return row


def summarize_revision_report(
    mode: str,
    rows: list[dict[str, Any]],
    seeds: list[int],
    steps_v02: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    by_cond: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_cond.setdefault(str(r["condition"]), []).append(r)

    conditions_summary: dict[str, Any] = {}
    for cond, rs in sorted(by_cond.items()):
        rs_s = sorted(rs, key=lambda x: int(x["seed"]))
        ns = [float(r["n_tail"]) for r in rs_s]
        p_final = [float(r["pos_bias_share_final"]) for r in rs_s]
        p_tail = [float(r["pos_share_tail"]) for r in rs_s if r.get("pos_share_tail") is not None]
        entry: dict[str, Any] = {
            "seeds": [int(r["seed"]) for r in rs_s],
            "total_steps": int(rs_s[0].get("total_steps", steps_v02)),
            "n_tail": mean_sd_ci(ns),
            "n_values": [round(x, 2) for x in ns],
            "standing_food_tail": mean_sd_ci([float(r["standing_food_tail"]) for r in rs_s]),
            "burn_per_agent_tail": mean_sd_ci([float(r["burn_per_agent_tail"]) for r in rs_s]),
            "dispersion_tail": mean_sd_ci([float(r["dispersion_tail"]) for r in rs_s]),
            "contested_food_frac_tail": mean_sd_ci([float(r["contested_food_frac_tail"]) for r in rs_s]),
            "bias_var_tail": mean_sd_ci([float(r["bias_var_tail"]) for r in rs_s]),
            "n_mid_mean": mean_sd_ci([float(r["n_mid_mean"]) for r in rs_s if r.get("n_mid_mean") is not None]),
            "n_late_mean": mean_sd_ci([float(r["n_late_mean"]) for r in rs_s if r.get("n_late_mean") is not None]),
            "n_tail_drift_per_100k": mean_sd_ci([float(r["n_tail_drift_per_100k"]) for r in rs_s if r.get("n_tail_drift_per_100k") is not None]),
            "n_tail_cv": mean_sd_ci([float(r["n_tail_cv"]) for r in rs_s if r.get("n_tail_cv") is not None]),
            "g_surv_final": mean_sd_ci([float(r["g_surv_final"]) for r in rs_s if r.get("g_surv_final") is not None]),
            "g_eff_shannon_final": mean_sd_ci([float(r["g_eff_shannon_final"]) for r in rs_s if r.get("g_eff_shannon_final") is not None]),
            "g_eff_simpson_final": mean_sd_ci([float(r["g_eff_simpson_final"]) for r in rs_s if r.get("g_eff_simpson_final") is not None]),
            "func_mean_pairwise_dist": mean_sd_ci([float(r["func_mean_pairwise_dist"]) for r in rs_s if r.get("func_mean_pairwise_dist") is not None]),
            "func_dispersion": mean_sd_ci([float(r["func_dispersion"]) for r in rs_s if r.get("func_dispersion") is not None]),
            "func_eff_richness_l010": mean_sd_ci([float(r["func_eff_richness_l010"]) for r in rs_s if r.get("func_eff_richness_l010") is not None]),
            "func_eff_richness_l025": mean_sd_ci([float(r["func_eff_richness_l025"]) for r in rs_s if r.get("func_eff_richness_l025") is not None]),
            "pos_bias_share_final_values": [round(x, 3) for x in p_final],
            "pos_share_tail_values": [round(x, 3) for x in p_tail] if p_tail else None,
            "timeseries": aggregate_timeseries([r.get("timeseries") for r in rs_s]),
        }
        div_agg = aggregate_div_trajectories([r.get("div_trajectory") for r in rs_s])
        if div_agg is not None:
            entry["div_trajectory"] = div_agg
        if rs_s[0].get("fixed_genome") is not None:
            entry["fixed_genome"] = rs_s[0]["fixed_genome"]
        conditions_summary[cond] = entry

    paired: dict[str, Any] = {}
    if mode == "fair-core-and-nfds":
        def vals(c: str) -> list[float]:
            return [float(r["n_tail"]) for r in sorted(by_cond.get(c, []), key=lambda x: int(x["seed"]))]

        for label, num_c, den_c in [
            ("mutating_over_frozen_reduced", "mutating", "frozen_reduced"),
            ("mutating_over_frozen_evolved_mean", "mutating", "frozen_evolved_mean"),
            ("mutating_over_two_morph", "mutating", "two_morph_frozen"),
            ("two_morph_over_frozen_reduced", "two_morph_frozen", "frozen_reduced"),
            ("two_morph_over_morph_pos", "two_morph_frozen", "morph_pos_frozen"),
        ]:
            a, b = vals(num_c), vals(den_c)
            if a and len(a) == len(b):
                paired[label] = bootstrap_ratio_ci(a, b)

    payload: dict[str, Any] = {
        "mode": mode,
        "commit": git_head(),
        "seeds": seeds,
        "steps_v02": steps_v02,
        "conditions": conditions_summary,
        "paired_ratios": paired,
    }
    if extra:
        payload.update(extra)
    return payload


def run_monomorphic_opt_mode(args: argparse.Namespace) -> dict[str, Any]:
    """Independent 4-gene monomorphic optimization across baseline + 5 generality regimes under fair V0.2."""
    import jax
    import jax.numpy as jnp
    from foraging_v02.config import ConfigV02

    report = make_reporter()
    run_window_revision, eval_monomorphic_batch = build_jax_runners()
    base_dir = args.output_dir / "v02_revision" / "fair-monomorphic-opt"
    base_dir.mkdir(parents=True, exist_ok=True)

    regimes = generality_regimes()
    batch_size = 8
    search_steps = int(args.opt_search_steps)
    search_windows = search_steps // int(args.metric_window)
    search_tail = max(1, search_windows // 3)
    n_init_cands = int(args.opt_init_candidates)
    n_gens = int(args.opt_generations)
    n_offspring = int(args.opt_offspring)

    opt_results: dict[str, Any] = {}
    verif_rows: list[dict[str, Any]] = []
    dummy_vec = np.zeros((5,), dtype=np.float32)
    dummy_pool = np.zeros((2, 5), dtype=np.float32)

    report(
        f"fair-monomorphic-opt: optimizing {len(regimes)} regimes "
        f"(init={n_init_cands}, gens={n_gens}x{n_offspring}, search_steps={search_steps})"
    )

    for reg_idx, reg in enumerate(regimes):
        rname = reg["name"]
        opt_cache = base_dir / f"opt_{rname}.json"

        if opt_cache.is_file() and not args.force:
            opt_info = json.loads(opt_cache.read_text(encoding="utf-8"))
            report(f"fair-monomorphic-opt [{rname}]: loaded cached best N_search={opt_info['best_search_n']:.2f}")
        else:
            cfg_search = replace(
                ConfigV02(),
                total_steps=search_steps,
                metric_window=int(args.metric_window),
                repro_threshold=300.0,
                smell_sigma=float(reg["smell_sigma"]),
                regrow_delay=int(reg["regrow_delay"]),
                n_max=int(reg["n_max"]),
                sigma_mut=0.0,
                neutral_genome_mode=False,
            )

            def eval_candidates(cands_4: np.ndarray, search_seeds: list[int]) -> np.ndarray:
                n_c = len(cands_4)
                cands_5 = np.zeros((n_c, 5), dtype=np.float32)
                cands_5[:, :4] = cands_4
                scores = np.zeros(n_c, dtype=np.float64)
                for s_seed in search_seeds:
                    seed_scores = np.zeros(n_c, dtype=np.float64)
                    food_pos_one = (
                        _patchy_food_np(s_seed, cfg_search.n_food, cfg_search.world_size)
                        if reg["patchy_food"]
                        else np.zeros((cfg_search.n_food, 2), dtype=np.float32)
                    )
                    for start in range(0, n_c, batch_size):
                        end = min(start + batch_size, n_c)
                        cur_b = end - start
                        pad_g = np.zeros((batch_size, 5), dtype=np.float32)
                        pad_g[:cur_b] = cands_5[start:end]
                        base_key = jax.random.PRNGKey(int(s_seed))
                        pad_keys = jnp.stack([base_key] * batch_size, axis=0)
                        pad_food = np.broadcast_to(food_pos_one[None, :, :], (batch_size, cfg_search.n_food, 2)).copy()
                        pops, _, _ = eval_monomorphic_batch(
                            jnp.asarray(pad_g),
                            pad_keys,
                            jnp.asarray(pad_food),
                            cfg_search,
                            bool(reg["patchy_food"]),
                            search_windows,
                            search_tail,
                        )
                        pops_np = np.asarray(pops, dtype=np.float64)[:cur_b]
                        pops_np = np.where(np.isfinite(pops_np), pops_np, 0.0)
                        seed_scores[start:end] = pops_np
                    scores += seed_scores / float(len(search_seeds))
                return scores

            t0 = time.time()
            # Stage 1: Global LHS + anchors on seed 3101
            cands = generate_lhs_candidates(n_init_cands, seed=3101 + reg_idx * 17)
            scores = eval_candidates(cands, [OPT_SEARCH_SEEDS[0]])
            order = np.argsort(-scores)
            elite_k = min(6, len(cands))
            elites = cands[order[:elite_k]].astype(np.float64)
            # Re-evaluate top elites on both search seeds for unbiased Stage 2 ranking
            elite_scores = eval_candidates(elites.astype(np.float32), OPT_SEARCH_SEEDS)
            history = [{
                "gen": 0,
                "best_n": round(float(np.max(elite_scores)), 3),
                "mean_elite_n": round(float(np.mean(elite_scores)), 3),
                "best_genome": [round(float(x), 4) for x in elites[int(np.argmax(elite_scores))]],
            }]
            report(
                f"fair-monomorphic-opt [{rname}] gen=0/{n_gens}: best_N={history[-1]['best_n']:.2f} "
                f"g={history[-1]['best_genome']} ({time.time()-t0:.0f}s)"
            )

            # Stage 2: Elite-weighted separable ES on both search seeds (3101, 3102)
            rng_es = np.random.default_rng(4101 + reg_idx * 31)
            for gen in range(1, n_gens + 1):
                scale = max(0.35, 1.1 - 0.12 * gen)
                offspring = sample_es_offspring(elites, n_offspring, rng_es, min_std=0.08, scale=scale)
                off_scores = eval_candidates(offspring, OPT_SEARCH_SEEDS)
                pool_g = np.vstack([elites, offspring.astype(np.float64)])
                pool_s = np.concatenate([elite_scores, off_scores])
                top_idx = np.argsort(-pool_s)[:elite_k]
                elites = pool_g[top_idx]
                elite_scores = pool_s[top_idx]
                history.append({
                    "gen": gen,
                    "best_n": round(float(elite_scores[0]), 3),
                    "mean_elite_n": round(float(np.mean(elite_scores)), 3),
                    "best_genome": [round(float(x), 4) for x in elites[0]],
                })
                report(
                    f"fair-monomorphic-opt [{rname}] gen={gen}/{n_gens}: best_N={elite_scores[0]:.2f} "
                    f"g={history[-1]['best_genome']} ({time.time()-t0:.0f}s)"
                )

            best_g4 = elites[0]
            best_g5 = (float(best_g4[0]), float(best_g4[1]), float(best_g4[2]), float(best_g4[3]), 0.0)
            best_speed = float(2.0 / (1.0 + math.exp(-best_g4[3])))
            opt_info = {
                "regime": rname,
                "search_seeds": OPT_SEARCH_SEEDS,
                "search_steps": search_steps,
                "n_candidates_evaluated": int(n_init_cands + n_gens * n_offspring),
                "best_genome": [round(x, 5) for x in best_g5],
                "best_speed": round(best_speed, 4),
                "best_expected_burn": round(0.5 + 0.5 * best_speed, 4),
                "best_search_n": round(float(elite_scores[0]), 3),
                "elapsed_s": round(time.time() - t0, 1),
                "history": history,
            }
            opt_cache.write_text(json.dumps(opt_info, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        opt_results[rname] = opt_info
        best_g5_t = tuple(float(x) for x in opt_info["best_genome"])

        # Stage 3: Unbiased held-out 800k verification on evaluation seeds
        verif_spec = _base_spec(
            name=f"{rname}_opt_mono",
            sigma_mut=0.0,
            fixed=best_g5_t,
            init="custom_fixed",
            smell_sigma=float(reg["smell_sigma"]),
            regrow_delay=int(reg["regrow_delay"]),
            patchy_food=bool(reg["patchy_food"]),
            n_max=int(reg["n_max"]),
        )
        for seed in reg["eval_seeds"]:
            row = run_single_condition(
                run_window_revision, verif_spec, int(seed), "fair-monomorphic-opt", base_dir,
                int(args.steps_v02), int(args.metric_window), int(args.snapshot_every),
                dummy_vec, dummy_vec, dummy_vec, dummy_pool, "opt_mono", "opt_mono", force=args.force,
            )
            verif_rows.append(row)
            report(
                f"fair-monomorphic-opt verify [{rname}] seed={seed}: "
                f"N={row['n_tail']:.2f} S={row['standing_food_tail']:.1f} burn={row['burn_per_agent_tail']:.3f} cont={row['contested_food_frac_tail']:.3f}"
            )

        # For abundant regrow3, also run mutating with time-series logging to check stationarity/variance
        if rname == "regrow3":
            mut_spec = _base_spec(
                name="regrow3_mutating_ts",
                sigma_mut=0.1,
                init="reduced",
                smell_sigma=10.0,
                regrow_delay=3,
                patchy_food=False,
                n_max=768,
            )
            for seed in reg["eval_seeds"]:
                row = run_single_condition(
                    run_window_revision, mut_spec, int(seed), "fair-monomorphic-opt", base_dir,
                    int(args.steps_v02), int(args.metric_window), int(args.snapshot_every),
                    dummy_vec, dummy_vec, dummy_vec, dummy_pool, "mutating", "mutating", force=args.force,
                )
                verif_rows.append(row)
                report(
                    f"fair-monomorphic-opt verify [regrow3_mutating_ts] seed={seed}: "
                    f"N={row['n_tail']:.2f} burn={row['burn_per_agent_tail']:.3f} cv={row['n_tail_cv']:.3f}"
                )

    csv_path = args.output_dir / "paper1_fair_monomorphic_opt_summary.csv"
    write_csv(csv_path, verif_rows)
    payload = sanitize_json(summarize_revision_report(
        "fair-monomorphic-opt",
        verif_rows,
        DEFAULT_SEEDS,
        int(args.steps_v02),
        extra={"optimization": opt_results},
    ))
    report_path = args.output_dir / "paper1_fair_monomorphic_opt_report.json"
    report_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    parts = [
        f"{c}={info['n_tail']['mean']:.1f}"
        for c, info in payload["conditions"].items()
        if info["n_tail"]["mean"] is not None
    ]
    report(f"fair-monomorphic-opt done ({len(verif_rows)} verif runs): " + ", ".join(parts), results=payload)
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)
    return payload


def run_mode(args: argparse.Namespace) -> dict[str, Any]:
    if args.mode == "fair-monomorphic-opt":
        return run_monomorphic_opt_mode(args)

    report = make_reporter()
    run_window_revision, _ = build_jax_runners()
    specs = condition_specs(args.mode)
    seeds = args.seeds if args.seeds is not None else (DOSE_SEEDS if args.mode == "fair-dose-sweep" else DEFAULT_SEEDS)
    base_dir = args.output_dir / "v02_revision" / args.mode
    total_runs = len(seeds) * len(specs)
    done_runs = 0
    rows: list[dict[str, Any]] = []

    report(f"{args.mode}: starting {total_runs} runs ({len(seeds)} seeds x {len(specs)} conditions)")

    for seed in seeds:
        morph_neg_np, morph_pos_np, evolved_mean_np, morph_source = load_fair_morphs_and_mean(args.output_dir, seed)
        dev_pool_np, pool_source = load_fair_evolved_pool(args.output_dir, seed, pool_size=256)

        for spec in specs:
            done_runs += 1
            cond = spec["name"]
            # In fair-core-and-nfds, mutating runs first per seed; refresh morphs/mean immediately after it finishes
            if args.mode == "fair-core-and-nfds" and cond != "mutating":
                morph_neg_np, morph_pos_np, evolved_mean_np, morph_source = load_fair_morphs_and_mean(args.output_dir, seed)

            row = run_single_condition(
                run_window_revision,
                spec,
                int(seed),
                args.mode,
                base_dir,
                int(args.steps_v02),
                int(args.metric_window),
                int(args.snapshot_every),
                morph_neg_np,
                morph_pos_np,
                evolved_mean_np,
                dev_pool_np,
                morph_source,
                pool_source,
                force=bool(args.force),
            )
            rows.append(row)
            report(
                f"{args.mode} {done_runs}/{total_runs} seed={seed} {cond}: "
                f"N={row['n_tail']:.2f} S={row['standing_food_tail']:.1f} "
                f"cont={row['contested_food_frac_tail']:.3f} "
                f"G={row['g_surv_final']} D_func={row['func_eff_richness_l010']:.2f}"
            )

    csv_path = args.output_dir / f"paper1_{args.mode.replace('-', '_')}_summary.csv"
    write_csv(csv_path, rows)
    payload = sanitize_json(summarize_revision_report(args.mode, rows, seeds, int(args.steps_v02)))
    report_path = args.output_dir / f"paper1_{args.mode.replace('-', '_')}_report.json"
    report_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    parts = [
        f"{c}={info['n_tail']['mean']:.1f}"
        for c, info in payload["conditions"].items()
        if info["n_tail"]["mean"] is not None
    ]
    report(f"{args.mode} done ({len(rows)} runs): " + ", ".join(parts), results=payload)
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)
    return payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        choices=[
            "fair-core-and-nfds",
            "fair-dose-sweep",
            "fair-richness-and-horizon",
            "fair-iid-noise-and-limits",
            "fair-correlated-noise",
            "fair-ou-bracket",
            "fair-monomorphic-opt",
        ],
        required=True,
    )
    p.add_argument("--output-dir", type=Path, default=Path("replication_study/paper1_r1"))
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--steps-v02", type=int, default=800_000)
    p.add_argument("--metric-window", type=int, default=500)
    p.add_argument("--snapshot-every", type=int, default=400_000)
    p.add_argument("--opt-search-steps", type=int, default=150_000)
    p.add_argument("--opt-init-candidates", type=int, default=64)
    p.add_argument("--opt-generations", type=int, default=6)
    p.add_argument("--opt-offspring", type=int, default=16)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main() -> None:
    run_mode(parse_args())


if __name__ == "__main__":
    main()
