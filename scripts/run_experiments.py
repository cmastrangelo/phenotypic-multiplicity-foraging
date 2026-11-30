"""Standalone JAX experiment runner for the V0.2 embodied foraging ecology.

Reproduces every V0.2 experiment in:
  "Standing Phenotypic Multiplicity Raises Carrying Capacity Through
   Scramble-Interference Reduction in an Embodied Foraging Ecology"

Supported modes (--mode):
  - core-replication          : Mutating vs frozen clone, best monomorphic, evolved mean (8 seeds)
  - dose-sweep                : Mutation-rate sweep sigma_mut in {0, 0.02, 0.05, 0.1, 0.2} (8 seeds)
  - fair-mechanics            : Randomized food tie-breaking & birth-slot placement (8 seeds)
  - noise-and-nfds            : Motor noise (0.5, 2.5), dev dimorphism, 10%/90% NFDS invasion (8 seeds)
  - richness-and-noise-ceiling: K in {4, 8, 16, 64} heritable pools, dev full pool, noise 1.5/5.0 (8 seeds)
  - noise-tail-and-diag       : Noise right tail (10, 25, blind random walk) + std V0.2 diagnostics (8 seeds)
  - generality                : 5 additional fair-V0.2 ecological regimes (smell 5/20, regrow 3/15, patchy)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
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
V02_EVOLVED_MEAN = (4.583, -4.559, -0.146, 7.050, 0.0)
DEFAULT_SEEDS = [1101, 1102, 1103, 1104, 1105, 1106, 1107, 1108]
DOSE_SEEDS = [2101, 2102, 2103, 2104, 2105, 2106, 2107, 2108]
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def make_reporter():
    def report(detail: str, results: dict[str, Any] | None = None) -> None:
        del results
        print(f"{time.strftime('%F %T')} {detail}", flush=True)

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
    if a.size == 0 or a.size != b.size or np.mean(b) <= 0:
        return {"ratio": None, "ci95": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    ratios = np.mean(a[idx], axis=1) / np.mean(b[idx], axis=1)
    lo, hi = np.quantile(ratios, [0.025, 0.975])
    return {"ratio": float(np.mean(a) / np.mean(b)), "ci95": [float(lo), float(hi)]}


def evenly_spaced_pos_slots(n_live: int, pos_frac: float) -> set[int]:
    """Choose round(n_live * pos_frac) indices spread evenly across 0..n_live-1 to avoid slot-index bias."""
    n_pos = max(0, min(n_live, int(round(n_live * pos_frac))))
    if n_pos == 0:
        return set()
    if n_pos == n_live:
        return set(range(n_live))
    return {int(math.floor((k + 0.5) * n_live / n_pos)) for k in range(n_pos)}


def assign_morph_genomes_np(
    genomes: np.ndarray,
    alive: np.ndarray,
    neg: np.ndarray,
    pos: np.ndarray,
    pos_frac: float,
) -> np.ndarray:
    out = np.asarray(genomes, dtype=np.float32).copy()
    live = np.flatnonzero(np.asarray(alive, dtype=bool))
    pos_idx = evenly_spaced_pos_slots(len(live), pos_frac)
    for k, slot in enumerate(live):
        out[slot] = pos if k in pos_idx else neg
    out[:, 4] = 0.0
    return out


def load_v02_morphs(output_dir: Path, seed: int) -> tuple[np.ndarray, np.ndarray, str]:
    """Load each seed's evolved neg/pos morphs from part1 snapshot (same as part4); fallback to symmetric +/-2.4."""
    snap = output_dir / "v02" / f"seed_{seed}" / "mutating" / "snapshots" / "step_0800000.npz"
    if snap.is_file():
        z = np.load(snap)
        g = np.asarray(z["genomes"], dtype=np.float64)[np.asarray(z["alive"], dtype=bool)]
        neg_g, pos_g = g[g[:, 2] < 0], g[g[:, 2] > 0]
        if len(neg_g) > 0 and len(pos_g) > 0:
            neg = neg_g.mean(axis=0).astype(np.float32)
            pos = pos_g.mean(axis=0).astype(np.float32)
            neg[4] = 0.0
            pos[4] = 0.0
            return neg, pos, str(snap)
    neg = np.asarray((4.870, -4.870, -2.4, 6.960, 0.0), dtype=np.float32)
    pos = np.asarray((4.870, -4.870, +2.4, 6.960, 0.0), dtype=np.float32)
    return neg, pos, "fallback_symmetric_pm2p4"


def load_v02_evolved_pool(output_dir: Path, seed: int, pool_size: int = 256) -> tuple[np.ndarray, str]:
    """Load sorted empirical genome pool (fixed shape pool_size x 5) from each seed's 800k mutating snapshot."""
    snap = output_dir / "v02" / f"seed_{seed}" / "mutating" / "snapshots" / "step_0800000.npz"
    if snap.is_file():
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
    """Pick k equal-quantile genotypes from a bias-sorted genome pool."""
    idx = np.floor((np.arange(k) + 0.5) * len(pool) / k).astype(int)
    idx = np.clip(idx, 0, len(pool) - 1)
    out = pool[idx].astype(np.float32).copy()
    out[:, 4] = 0.0
    return out


def assign_k_genotypes_np(genomes: np.ndarray, alive: np.ndarray, k_genomes: np.ndarray) -> np.ndarray:
    """Assign k genotypes cyclically across live slots (equal shares, no lowest-slot bias)."""
    out = np.asarray(genomes, dtype=np.float32).copy()
    live = np.flatnonzero(np.asarray(alive, dtype=bool))
    k = len(k_genomes)
    for rank, slot in enumerate(live):
        out[slot] = k_genomes[rank % k]
    out[:, 4] = 0.0
    return out


def genotype_diversity_stats(final_genomes: np.ndarray) -> dict[str, Any]:
    """Count surviving distinct genotypes and effective richness (exp(Shannon), inverse Simpson)."""
    if final_genomes.shape[0] == 0:
        return {"n_distinct_genotypes_final": 0, "shannon_eff_genotypes_final": 0.0, "simpson_eff_genotypes_final": 0.0}
    rounded = np.round(final_genomes[:, :4], 5)
    _, counts = np.unique(rounded, axis=0, return_counts=True)
    probs = counts.astype(np.float64) / float(counts.sum())
    shannon = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))
    simpson_inv = float(1.0 / np.sum(probs * probs))
    return {
        "n_distinct_genotypes_final": int(counts.size),
        "shannon_eff_genotypes_final": float(math.exp(shannon)),
        "simpson_eff_genotypes_final": simpson_inv,
    }


def read_part4_digest(output_dir: Path) -> dict[str, Any] | None:
    """Read-only digest of existing part4_v02_morph_summary.csv if present on the compute node."""
    path = output_dir / "part4_v02_morph_summary.csv"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    by_cond: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        by_cond.setdefault(r["condition"], []).append(r)
    digest: dict[str, Any] = {}
    for cond, rs in sorted(by_cond.items()):
        rs_s = sorted(rs, key=lambda x: int(x["seed"]))
        ns = [float(r["n_tail"]) for r in rs_s]
        ss = [float(r["standing_food_tail"]) for r in rs_s if r.get("standing_food_tail")]
        ps_final = [float(r["final_pos_share"]) for r in rs_s if r.get("final_pos_share") not in (None, "", "None")]
        ps_tail = [float(r["pos_share_tail"]) for r in rs_s if r.get("pos_share_tail") not in (None, "", "None")]
        digest[cond] = {
            "seeds": [int(r["seed"]) for r in rs_s],
            "n_tail": mean_sd_ci(ns),
            "n_values": [round(x, 2) for x in ns],
            "standing_food_tail": mean_sd_ci(ss),
            "final_pos_share_values": [round(x, 3) for x in ps_final],
            "pos_share_tail_values": [round(x, 3) for x in ps_tail],
        }
    return digest


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def tail_mean(rows: list[dict[str, Any]], key: str, tail_windows: int = 200) -> float:
    tail = rows[-min(tail_windows, len(rows)):]
    vals = [float(r[key]) for r in tail if key in r and r[key] is not None and math.isfinite(float(r[key]))]
    return float(np.mean(vals)) if vals else float("nan")


def tail_max_abs(rows: list[dict[str, Any]], key: str) -> float:
    vals = [abs(float(r[key])) for r in rows if key in r and r[key] is not None and math.isfinite(float(r[key]))]
    return float(max(vals)) if vals else float("nan")


def build_jax_runner():
    """Construct JIT-compiled control variants of V0.2 without mutating foraging_v02/env.py."""
    import jax
    import jax.numpy as jnp
    from foraging_v02.config import ConfigV02
    from foraging_v02.env import (
        StateV02,
        WindowResult,
        _agent_dispersion,
        _regrow,
        _sense_food,
        toroidal_distance,
    )

    def _eat_control(
        state: StateV02,
        pos: jax.Array,
        config: ConfigV02,
        fair_eat: bool,
    ) -> tuple[StateV02, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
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

    def _births_control(
        state: StateV02,
        energy: jax.Array,
        config: ConfigV02,
        morph_neg: jax.Array,
        morph_pos: jax.Array,
        dev_pool: jax.Array,
        fair_births: bool,
        dev_dimorphism: bool,
        dev_pool_mode: bool,
    ):
        wants = state.alive & (energy >= config.repro_threshold)
        free = ~state.alive
        if fair_births:
            rng, p_key, f_key, mut_key, heading_key, dev_key = jax.random.split(state.rng, 6)
            p_scores = jnp.where(wants, jax.random.uniform(p_key, (config.n_max,), dtype=jnp.float32), 2.0)
            f_scores = jnp.where(free, jax.random.uniform(f_key, (config.n_max,), dtype=jnp.float32), 2.0)
            parent_order = jnp.argsort(p_scores)
            free_order = jnp.argsort(f_scores)
        else:
            rng, mut_key, heading_key, dev_key = jax.random.split(state.rng, 4)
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
        n_offspring = n_offspring.at[child_idx].set(jnp.where(active_birth, 0, n_offspring[child_idx]))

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
        return new_state, n_births, capped.astype(jnp.int32), parent_slots, child_slots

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

    def _step_control(
        state: StateV02,
        config: ConfigV02,
        morph_neg: jax.Array,
        morph_pos: jax.Array,
        dev_pool: jax.Array,
        fair_eat: bool,
        fair_births: bool,
        step_turn_noise: float,
        dev_dimorphism: bool,
        dev_pool_mode: bool,
        blind_uniform_turn: bool,
        patchy_food: bool,
    ):
        state = _regrow_control(state, config, patchy_food)
        left_smell, right_smell = _sense_food(state, config)
        neutral_ref = jnp.asarray(config.neutral_ref_genome, dtype=jnp.float32)
        controller_genomes = jnp.where(config.neutral_genome_mode, neutral_ref[None, :], state.genomes)

        if blind_uniform_turn:
            rng, noise_key = jax.random.split(state.rng)
            state = state._replace(rng=rng)
            turn = jax.random.uniform(
                noise_key, (config.n_max,), minval=-config.max_turn, maxval=config.max_turn, dtype=jnp.float32
            )
        else:
            if step_turn_noise > 0.0:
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

        state, eaten_count, food_alive, food_timer, food_eaten_total, contested_food = _eat_control(
            state, pos, config, fair_eat
        )
        burn = jnp.where(
            state.alive,
            config.metabolic_base + config.move_cost * speed + config.age_cost * state.age.astype(jnp.float32),
            0.0,
        )
        energy_pre_death = state.energy - burn + eaten_count.astype(jnp.float32) * config.food_energy
        died_now = state.alive & (energy_pre_death <= 0.0)
        death_slots = jnp.where(died_now, jnp.arange(config.n_max, dtype=jnp.int32), -1)
        death_offspring_counts = jnp.where(died_now, state.n_offspring, 0)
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
        state, births, capped, parent_slots, child_slots = _births_control(
            state, energy_after_death, config, morph_neg, morph_pos, dev_pool, fair_births, dev_dimorphism, dev_pool_mode
        )
        population = jnp.sum(state.alive).astype(jnp.float32)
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
        return state, frame

    @partial(
        jax.jit,
        static_argnames=(
            "config", "fair_eat", "fair_births", "step_turn_noise",
            "dev_dimorphism", "dev_pool_mode", "blind_uniform_turn", "patchy_food",
        ),
    )
    def run_window_control(
        state: StateV02,
        config: ConfigV02,
        morph_neg: jax.Array,
        morph_pos: jax.Array,
        dev_pool: jax.Array,
        fair_eat: bool = False,
        fair_births: bool = False,
        step_turn_noise: float = 0.0,
        dev_dimorphism: bool = False,
        dev_pool_mode: bool = False,
        blind_uniform_turn: bool = False,
        patchy_food: bool = False,
    ) -> tuple[WindowResult, jax.Array]:
        def body(s, _):
            return _step_control(
                s, config, morph_neg, morph_pos, dev_pool,
                fair_eat, fair_births, step_turn_noise, dev_dimorphism, dev_pool_mode,
                blind_uniform_turn, patchy_food,
            )

        final_state, frames = jax.lax.scan(body, state, xs=None, length=config.metric_window)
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
        return win, contested_food

    return run_window_control


def condition_specs(mode: str) -> list[dict[str, Any]]:
    if mode == "core-replication":
        return [
            dict(name="mutating", sigma_mut=0.1, fixed=None, init="reduced", fair_eat=False, fair_births=False, step_turn_noise=0.0, dev_dimorphism=False, pos_frac=None),
            dict(name="frozen_reduced", sigma_mut=0.0, fixed=V02_REDUCED, init="reduced", fair_eat=False, fair_births=False, step_turn_noise=0.0, dev_dimorphism=False, pos_frac=None),
            dict(name="best_monomorphic_bias_m2p4", sigma_mut=0.0, fixed=V02_BEST_BIAS, init="best_bias", fair_eat=False, fair_births=False, step_turn_noise=0.0, dev_dimorphism=False, pos_frac=None),
            dict(name="frozen_evolved_mean", sigma_mut=0.0, fixed=V02_EVOLVED_MEAN, init="evolved_mean", fair_eat=False, fair_births=False, step_turn_noise=0.0, dev_dimorphism=False, pos_frac=None),
        ]
    if mode == "dose-sweep":
        return [
            dict(name=f"dose_sigma_{str(s).replace('.', 'p')}", sigma_mut=s, fixed=None, init="reduced", fair_eat=False, fair_births=False, step_turn_noise=0.0, dev_dimorphism=False, pos_frac=None)
            for s in (0.0, 0.02, 0.05, 0.1, 0.2)
        ]
    if mode in ("core-replication", "fair-mechanics"):
        return [
            dict(name="mutating", sigma_mut=0.1, fixed=None, init="reduced", fair_eat=True, fair_births=True, step_turn_noise=0.0, dev_dimorphism=False, pos_frac=None),
            dict(name="frozen_reduced", sigma_mut=0.0, fixed=V02_REDUCED, init="reduced", fair_eat=True, fair_births=True, step_turn_noise=0.0, dev_dimorphism=False, pos_frac=None),
            dict(name="best_monomorphic_bias_m2p4", sigma_mut=0.0, fixed=V02_BEST_BIAS, init="best_bias", fair_eat=True, fair_births=True, step_turn_noise=0.0, dev_dimorphism=False, pos_frac=None),
            dict(name="two_morph_frozen", sigma_mut=0.0, fixed=None, init="morph_mix", fair_eat=True, fair_births=True, step_turn_noise=0.0, dev_dimorphism=False, pos_frac=0.5),
        ]
    if mode == "noise-and-nfds":
        return [
            dict(name="frozen_step_noise_0p5", sigma_mut=0.0, fixed=V02_REDUCED, init="reduced", fair_eat=False, fair_births=False, step_turn_noise=0.5, dev_dimorphism=False, pos_frac=None),
            dict(name="frozen_step_noise_2p5", sigma_mut=0.0, fixed=V02_REDUCED, init="reduced", fair_eat=False, fair_births=False, step_turn_noise=2.5, dev_dimorphism=False, pos_frac=None),
            dict(name="frozen_dev_dimorphism", sigma_mut=0.0, fixed=None, init="morph_mix", fair_eat=False, fair_births=False, step_turn_noise=0.0, dev_dimorphism=True, pos_frac=0.5),
            dict(name="nfds_init_10pct_pos", sigma_mut=0.0, fixed=None, init="morph_mix", fair_eat=False, fair_births=False, step_turn_noise=0.0, dev_dimorphism=False, pos_frac=0.10),
            dict(name="nfds_init_90pct_pos", sigma_mut=0.0, fixed=None, init="morph_mix", fair_eat=False, fair_births=False, step_turn_noise=0.0, dev_dimorphism=False, pos_frac=0.90),
        ]
    if mode == "richness-and-noise-ceiling":
        return [
            dict(name="frozen_step_noise_1p5", sigma_mut=0.0, fixed=V02_REDUCED, init="reduced", fair_eat=False, fair_births=False, step_turn_noise=1.5, dev_dimorphism=False, dev_pool_mode=False, pos_frac=None, k_genotypes=None),
            dict(name="frozen_step_noise_5p0", sigma_mut=0.0, fixed=V02_REDUCED, init="reduced", fair_eat=False, fair_births=False, step_turn_noise=5.0, dev_dimorphism=False, dev_pool_mode=False, pos_frac=None, k_genotypes=None),
            dict(name="frozen_k4_heritable", sigma_mut=0.0, fixed=None, init="k_pool", fair_eat=False, fair_births=False, step_turn_noise=0.0, dev_dimorphism=False, dev_pool_mode=False, pos_frac=None, k_genotypes=4),
            dict(name="frozen_k8_heritable", sigma_mut=0.0, fixed=None, init="k_pool", fair_eat=False, fair_births=False, step_turn_noise=0.0, dev_dimorphism=False, dev_pool_mode=False, pos_frac=None, k_genotypes=8),
            dict(name="frozen_k16_heritable", sigma_mut=0.0, fixed=None, init="k_pool", fair_eat=False, fair_births=False, step_turn_noise=0.0, dev_dimorphism=False, dev_pool_mode=False, pos_frac=None, k_genotypes=16),
            dict(name="frozen_k64_heritable", sigma_mut=0.0, fixed=None, init="k_pool", fair_eat=False, fair_births=False, step_turn_noise=0.0, dev_dimorphism=False, dev_pool_mode=False, pos_frac=None, k_genotypes=64),
            dict(name="frozen_dev_pool", sigma_mut=0.0, fixed=None, init="k_pool", fair_eat=False, fair_births=False, step_turn_noise=0.0, dev_dimorphism=False, dev_pool_mode=True, pos_frac=None, k_genotypes=64),
        ]
    if mode == "noise-tail-and-diag":
        blind_genome = (0.0, 0.0, 0.0, 6.960, 0.0)
        return [
            dict(name="frozen_step_noise_10p0", sigma_mut=0.0, fixed=V02_REDUCED, init="reduced", fair_eat=False, fair_births=False, step_turn_noise=10.0, dev_dimorphism=False, dev_pool_mode=False, blind_uniform_turn=False, patchy_food=False, pos_frac=None),
            dict(name="frozen_step_noise_25p0", sigma_mut=0.0, fixed=V02_REDUCED, init="reduced", fair_eat=False, fair_births=False, step_turn_noise=25.0, dev_dimorphism=False, dev_pool_mode=False, blind_uniform_turn=False, patchy_food=False, pos_frac=None),
            dict(name="blind_random_walk", sigma_mut=0.0, fixed=blind_genome, init="blind", fair_eat=False, fair_births=False, step_turn_noise=0.0, dev_dimorphism=False, dev_pool_mode=False, blind_uniform_turn=True, patchy_food=False, pos_frac=None),
            dict(name="std_frozen_reduced_diag", sigma_mut=0.0, fixed=V02_REDUCED, init="reduced", fair_eat=False, fair_births=False, step_turn_noise=0.0, dev_dimorphism=False, dev_pool_mode=False, blind_uniform_turn=False, patchy_food=False, pos_frac=None),
            dict(name="std_mutating_diag", sigma_mut=0.1, fixed=None, init="reduced", fair_eat=False, fair_births=False, step_turn_noise=0.0, dev_dimorphism=False, dev_pool_mode=False, blind_uniform_turn=False, patchy_food=False, pos_frac=None),
        ]
    if mode == "generality":
        regimes = [
            ("smell5", dict(smell_sigma=5.0, regrow_delay=5, n_max=512, patchy_food=False)),
            ("smell20", dict(smell_sigma=20.0, regrow_delay=5, n_max=512, patchy_food=False)),
            ("regrow3", dict(smell_sigma=10.0, regrow_delay=3, n_max=768, patchy_food=False)),
            ("regrow15", dict(smell_sigma=10.0, regrow_delay=15, n_max=512, patchy_food=False)),
            ("patchy", dict(smell_sigma=10.0, regrow_delay=5, n_max=512, patchy_food=True)),
        ]
        out: list[dict[str, Any]] = []
        for rname, rcfg in regimes:
            for cname, sigma, fixed, init in [
                ("frozen_reduced", 0.0, V02_REDUCED, "reduced"),
                ("best_mono", 0.0, V02_BEST_BIAS, "best_bias"),
                ("mutating", 0.1, None, "reduced"),
            ]:
                out.append(dict(
                    name=f"{rname}_{cname}",
                    regime=rname,
                    sigma_mut=sigma,
                    fixed=fixed,
                    init=init,
                    fair_eat=True,
                    fair_births=True,
                    step_turn_noise=0.0,
                    dev_dimorphism=False,
                    dev_pool_mode=False,
                    blind_uniform_turn=False,
                    pos_frac=None,
                    **rcfg,
                ))
        return out
    raise ValueError(f"Unknown mode: {mode}")


def summarize_mode_report(
    mode: str,
    rows: list[dict[str, Any]],
    seeds: list[int],
    steps_v02: int,
    output_dir: Path,
) -> dict[str, Any]:
    by_cond: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_cond.setdefault(str(r["condition"]), []).append(r)

    conditions_summary: dict[str, Any] = {}
    for cond, rs in sorted(by_cond.items()):
        rs_s = sorted(rs, key=lambda x: int(x["seed"]))
        ns = [float(r["n_tail"]) for r in rs_s]
        ss = [float(r["standing_food_tail"]) for r in rs_s]
        burns = [float(r["burn_per_agent_tail"]) for r in rs_s]
        disps = [float(r["dispersion_tail"]) for r in rs_s]
        cont = [float(r["contested_food_frac_tail"]) for r in rs_s]
        bvars = [float(r["bias_var_tail"]) for r in rs_s]
        p_final = [float(r["pos_bias_share_final"]) for r in rs_s]
        p_tail = [float(r["pos_share_tail"]) for r in rs_s if r.get("pos_share_tail") is not None]
        conditions_summary[cond] = {
            "seeds": [int(r["seed"]) for r in rs_s],
            "n_tail": mean_sd_ci(ns),
            "n_values": [round(x, 2) for x in ns],
            "standing_food_tail": mean_sd_ci(ss),
            "burn_per_agent_tail": mean_sd_ci(burns),
            "dispersion_tail": mean_sd_ci(disps),
            "contested_food_frac_tail": mean_sd_ci(cont),
            "bias_var_tail": mean_sd_ci(bvars),
            "pos_bias_share_final_values": [round(x, 3) for x in p_final],
            "pos_share_tail_values": [round(x, 3) for x in p_tail] if p_tail else None,
            "n_distinct_genotypes_final": mean_sd_ci([float(r["n_distinct_genotypes_final"]) for r in rs_s if r.get("n_distinct_genotypes_final") is not None]),
            "shannon_eff_genotypes_final": mean_sd_ci([float(r["shannon_eff_genotypes_final"]) for r in rs_s if r.get("shannon_eff_genotypes_final") is not None]),
        }

    paired: dict[str, Any] = {}
    if mode in ("core-replication", "fair-mechanics"):
        def vals(c: str) -> list[float]:
            return [float(r["n_tail"]) for r in sorted(by_cond.get(c, []), key=lambda x: int(x["seed"]))]

        for label, num_c, den_c in [
            ("mutating_over_frozen_reduced", "mutating", "frozen_reduced"),
            ("mutating_over_best_monomorphic", "mutating", "best_monomorphic_bias_m2p4"),
            ("two_morph_over_frozen_reduced", "two_morph_frozen", "frozen_reduced"),
            ("two_morph_over_best_monomorphic", "two_morph_frozen", "best_monomorphic_bias_m2p4"),
        ]:
            a, b = vals(num_c), vals(den_c)
            if a and len(a) == len(b):
                paired[label] = bootstrap_ratio_ci(a, b)

    if mode == "generality":
        def gvals(c: str) -> list[float]:
            return [float(r["n_tail"]) for r in sorted(by_cond.get(c, []), key=lambda x: int(x["seed"]))]

        for rname in ("smell5", "smell20", "regrow3", "regrow15", "patchy"):
            for label, num_c, den_c in [
                (f"{rname}_mut_over_frozen", f"{rname}_mutating", f"{rname}_frozen_reduced"),
                (f"{rname}_mut_over_best_mono", f"{rname}_mutating", f"{rname}_best_mono"),
            ]:
                a, b = gvals(num_c), gvals(den_c)
                if a and len(a) == len(b):
                    paired[label] = bootstrap_ratio_ci(a, b)

    report: dict[str, Any] = {
        "mode": mode,
        "commit": git_head(),
        "seeds": seeds,
        "steps_v02": steps_v02,
        "conditions": conditions_summary,
        "paired_ratios": paired,
    }
    part4_digest = read_part4_digest(output_dir)
    if part4_digest is not None:
        report["part4_existing_digest"] = part4_digest
    return report


def run_mode(args: argparse.Namespace) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp
    from foraging_v02.config import ConfigV02, save_config as save_config_v02
    from foraging_v02.env import init_state as init_state_v02
    from foraging_v02.metrics import summarize_window as summarize_window_v02
    from foraging_v02.snapshot import save_snapshot as save_snapshot_v02

    report = make_reporter()
    run_window_control = build_jax_runner()
    specs = condition_specs(args.mode)
    base_dir = (args.output_dir / "v02") if args.mode == "core-replication" else (args.output_dir / "v02_controls" / args.mode)
    total_runs = len(args.seeds) * len(specs)
    done_runs = 0
    rows: list[dict[str, Any]] = []

    report(f"{args.mode}: starting {total_runs} runs ({len(args.seeds)} seeds x {len(specs)} conditions)")

    for seed in args.seeds:
        morph_neg_np, morph_pos_np, morph_source = load_v02_morphs(args.output_dir, seed)
        dev_pool_np, pool_source = load_v02_evolved_pool(args.output_dir, seed, pool_size=256)
        morph_neg = jnp.asarray(morph_neg_np, dtype=jnp.float32)
        morph_pos = jnp.asarray(morph_pos_np, dtype=jnp.float32)
        dev_pool = jnp.asarray(dev_pool_np, dtype=jnp.float32)

        for spec in specs:
            cond = spec["name"]
            run_dir = base_dir / f"seed_{seed}" / cond
            summary_path = run_dir / "summary.json"
            done_runs += 1
            if summary_path.is_file() and not args.force:
                row = json.loads(summary_path.read_text(encoding="utf-8"))
                rows.append(row)
                report(f"{args.mode} {done_runs}/{total_runs} skip existing seed={seed} {cond} N={row['n_tail']:.2f}")
                continue

            config = replace(
                ConfigV02(),
                master_seed=seed,
                output_dir=str(base_dir),
                total_steps=args.steps_v02,
                metric_window=args.metric_window,
                snapshot_every=args.snapshot_every,
                repro_threshold=300.0,
                smell_sigma=float(spec.get("smell_sigma", ConfigV02().smell_sigma)),
                regrow_delay=int(spec.get("regrow_delay", ConfigV02().regrow_delay)),
                n_max=int(spec.get("n_max", ConfigV02().n_max)),
                sigma_mut=float(spec["sigma_mut"]),
                neutral_genome_mode=spec["fixed"] is not None,
                neutral_ref_genome=spec["fixed"] if spec["fixed"] is not None else ConfigV02().neutral_ref_genome,
            )

            run_dir.mkdir(parents=True, exist_ok=True)
            save_config_v02(config, run_dir / "config.json")
            state = init_state_v02(config, jax.random.PRNGKey(config.master_seed))

            if spec["init"] == "reduced":
                g = np.asarray(state.genomes, dtype=np.float32).copy()
                g[np.asarray(state.alive, dtype=bool)] = np.asarray(V02_REDUCED, dtype=np.float32)
                state = state._replace(genomes=jnp.asarray(g))
            elif spec["init"] == "best_bias":
                g = np.asarray(state.genomes, dtype=np.float32).copy()
                g[np.asarray(state.alive, dtype=bool)] = np.asarray(V02_BEST_BIAS, dtype=np.float32)
                state = state._replace(genomes=jnp.asarray(g))
            elif spec["init"] == "evolved_mean":
                g = np.asarray(state.genomes, dtype=np.float32).copy()
                g[np.asarray(state.alive, dtype=bool)] = np.asarray(V02_EVOLVED_MEAN, dtype=np.float32)
                state = state._replace(genomes=jnp.asarray(g))
            elif spec["init"] == "blind":
                g = np.asarray(state.genomes, dtype=np.float32).copy()
                g[np.asarray(state.alive, dtype=bool)] = np.asarray(spec["fixed"], dtype=np.float32)
                state = state._replace(genomes=jnp.asarray(g))
            elif spec["init"] == "morph_mix":
                g = assign_morph_genomes_np(state.genomes, state.alive, morph_neg_np, morph_pos_np, float(spec["pos_frac"]))
                state = state._replace(genomes=jnp.asarray(g))
            elif spec["init"] == "k_pool":
                k_gens = sample_k_genotypes(dev_pool_np, int(spec["k_genotypes"]))
                g = assign_k_genotypes_np(state.genomes, state.alive, k_gens)
                state = state._replace(genomes=jnp.asarray(g))

            if bool(spec.get("patchy_food", False)):
                rng_np = np.random.default_rng(seed + 777)
                centers = np.array([[25.0, 25.0], [25.0, 75.0], [75.0, 25.0], [75.0, 75.0]], dtype=np.float32) * (config.world_size / 100.0)
                c_idx = rng_np.integers(0, 4, size=config.n_food)
                offsets = rng_np.normal(0.0, 0.10 * config.world_size, size=(config.n_food, 2)).astype(np.float32)
                patchy_pos = (centers[c_idx] + offsets) % config.world_size
                state = state._replace(food_positions=jnp.asarray(patchy_pos, dtype=jnp.float32))

            prev_energy = float(np.asarray(jnp.sum(state.energy)))
            window_rows: list[dict[str, Any]] = []
            save_snapshot_v02(run_dir, cond, state)

            n_windows = config.total_steps // config.metric_window
            for i in range(n_windows):
                win, contested_arr = run_window_control(
                    state,
                    config,
                    morph_neg,
                    morph_pos,
                    dev_pool,
                    fair_eat=bool(spec["fair_eat"]),
                    fair_births=bool(spec["fair_births"]),
                    step_turn_noise=float(spec["step_turn_noise"]),
                    dev_dimorphism=bool(spec["dev_dimorphism"]),
                    dev_pool_mode=bool(spec.get("dev_pool_mode", False)),
                    blind_uniform_turn=bool(spec.get("blind_uniform_turn", False)),
                    patchy_food=bool(spec.get("patchy_food", False)),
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
                if metrics["step_end"] % config.snapshot_every == 0 or metrics["step_end"] == config.total_steps:
                    save_snapshot_v02(run_dir, cond, state)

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

            row = {
                "mode": args.mode,
                "seed": int(seed),
                "condition": cond,
                "run_dir": str(run_dir),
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
                "step_turn_noise": float(spec["step_turn_noise"]),
                "dev_dimorphism": bool(spec["dev_dimorphism"]),
                "dev_pool_mode": bool(spec.get("dev_pool_mode", False)),
                "k_genotypes": spec.get("k_genotypes"),
                "init_pos_frac": spec["pos_frac"],
                **genotype_diversity_stats(final_genomes),
                "status": "done",
            }
            summary_path.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            rows.append(row)
            report(
                f"{args.mode} {done_runs}/{total_runs} seed={seed} {cond}: "
                f"N={row['n_tail']:.2f} S={row['standing_food_tail']:.1f} "
                f"pos={pos_bias_share_final:.2f} cont={row['contested_food_frac_tail']:.3f}"
            )

    csv_path = args.output_dir / f"{args.mode.replace('-', '_')}_summary.csv"
    write_csv(csv_path, rows)
    payload = summarize_mode_report(args.mode, rows, args.seeds, args.steps_v02, args.output_dir)
    report_path = args.output_dir / f"{args.mode.replace('-', '_')}_report.json"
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
    p.add_argument("--mode", choices=["core-replication", "dose-sweep", "fair-mechanics", "noise-and-nfds", "richness-and-noise-ceiling", "noise-tail-and-diag", "generality"], required=True)
    p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--steps-v02", type=int, default=800_000)
    p.add_argument("--metric-window", type=int, default=500)
    p.add_argument("--snapshot-every", type=int, default=400_000)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    if args.seeds is None:
        args.seeds = DOSE_SEEDS if args.mode == "dose-sweep" else DEFAULT_SEEDS
    return args


def main() -> None:
    run_mode(parse_args())


if __name__ == "__main__":
    main()
