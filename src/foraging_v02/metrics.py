from __future__ import annotations

import numpy as np
from functools import lru_cache

from .config import ConfigV02
from .env import StateV02, WindowResult


def _live(values: np.ndarray, alive: np.ndarray) -> np.ndarray:
    return values[alive]


def _distinct_roots(state: StateV02) -> int:
    alive = np.asarray(state.alive, dtype=bool)
    roots = np.asarray(state.lineage_root)[alive]
    return int(np.unique(roots).size) if roots.size else 0


def _empty_gene_stats() -> dict:
    return {key: 0.0 for key in [
        "common_mode_mean", "common_mode_std", "common_mode_floor", "common_mode_ratio",
        "differential_mean", "differential_std", "differential_floor", "differential_ratio",
        "bias_mean", "bias_std", "bias_floor", "bias_ratio",
        "speed_mean", "speed_std", "speed_std_abs", "speed_cv",
        "speed_gene_floor", "speed_gene_ratio", "div_functional_ratio",
        "cov_w_l_w_r", "gene_w_l_mean", "gene_w_l_std", "gene_w_r_mean", "gene_w_r_std",
        "gene_b_mean", "gene_b_std", "gene_speed_gene_mean", "gene_speed_gene_std",
        "gene_reserved_mean", "gene_reserved_std",
    ]}


@lru_cache(maxsize=8)
def _empirical_floors_cached(floor_seed: int, floor_samples: int, genome_dim: int, sigma_mut: float) -> dict[str, float]:
    rng = np.random.default_rng(floor_seed)
    eps = rng.normal(0.0, sigma_mut, size=(floor_samples, genome_dim)).astype(np.float32)
    eps[:, 4] = 0.0
    common = (eps[:, 0] + eps[:, 1]) / 2.0
    differential = (eps[:, 0] - eps[:, 1]) / 2.0
    return {
        "common_mode_floor": float(np.std(common)),
        "differential_floor": float(np.std(differential)),
        "bias_floor": float(np.std(eps[:, 2])),
        "speed_gene_floor": float(np.std(eps[:, 3])),
    }


def _empirical_floors(config: ConfigV02) -> dict[str, float]:
    return _empirical_floors_cached(config.floor_seed, config.floor_samples, config.genome_dim, config.sigma_mut)


def _gene_stats(config: ConfigV02, state: StateV02, step_start: int) -> dict:
    alive = np.asarray(state.alive, dtype=bool)
    genomes = np.asarray(state.genomes)[alive]
    if genomes.size == 0:
        return _empty_gene_stats()
    w_l = genomes[:, 0]
    w_r = genomes[:, 1]
    bias = genomes[:, 2]
    speed_gene = genomes[:, 3]
    speed = 1.0 / (1.0 + np.exp(-speed_gene)) * config.max_speed
    common = (w_l + w_r) / 2.0
    differential = (w_l - w_r) / 2.0
    floors = _empirical_floors(config)
    common_std = float(np.std(common))
    differential_std = float(np.std(differential))
    bias_std = float(np.std(bias))
    speed_gene_std = float(np.std(speed_gene))
    ratios = [
        common_std / floors["common_mode_floor"] if floors["common_mode_floor"] > 0 else 0.0,
        differential_std / floors["differential_floor"] if floors["differential_floor"] > 0 else 0.0,
        bias_std / floors["bias_floor"] if floors["bias_floor"] > 0 else 0.0,
        speed_gene_std / floors["speed_gene_floor"] if floors["speed_gene_floor"] > 0 else 0.0,
    ]
    speed_mean = float(np.mean(speed))
    speed_std = float(np.std(speed))
    return {
        "common_mode_mean": float(np.mean(common)),
        "common_mode_std": common_std,
        "common_mode_floor": floors["common_mode_floor"],
        "common_mode_ratio": ratios[0],
        "differential_mean": float(np.mean(differential)),
        "differential_std": differential_std,
        "differential_floor": floors["differential_floor"],
        "differential_ratio": ratios[1],
        "bias_mean": float(np.mean(bias)),
        "bias_std": bias_std,
        "bias_floor": floors["bias_floor"],
        "bias_ratio": ratios[2],
        "speed_mean": speed_mean,
        "speed_std": speed_std,
        "speed_std_abs": speed_std,
        "speed_cv": float(speed_std / speed_mean) if speed_mean > 0 else 0.0,
        "speed_gene_floor": floors["speed_gene_floor"],
        "speed_gene_ratio": ratios[3],
        "div_functional_ratio": float(np.mean(ratios)),
        "cov_w_l_w_r": float(np.cov(w_l, w_r, ddof=0)[0, 1]) if genomes.shape[0] > 1 else 0.0,
        "gene_w_l_mean": float(np.mean(w_l)),
        "gene_w_l_std": float(np.std(w_l)),
        "gene_w_r_mean": float(np.mean(w_r)),
        "gene_w_r_std": float(np.std(w_r)),
        "gene_b_mean": float(np.mean(bias)),
        "gene_b_std": bias_std,
        "gene_speed_gene_mean": float(np.mean(speed_gene)),
        "gene_speed_gene_std": speed_gene_std,
        "gene_reserved_mean": float(np.mean(genomes[:, 4])),
        "gene_reserved_std": float(np.std(genomes[:, 4])),
    }


def summarize_window(config: ConfigV02, result: WindowResult, step_start: int, prev_energy_total: float) -> dict:
    state = result.state
    pop = np.asarray(result.population, dtype=np.float64)
    births = np.asarray(result.births, dtype=np.float64)
    deaths = np.asarray(result.deaths, dtype=np.float64)
    food_eaten = np.asarray(result.food_eaten, dtype=np.float64)
    burn = np.asarray(result.metabolic_burn, dtype=np.float64)
    death_energy = np.asarray(result.death_energy, dtype=np.float64)
    energy_total = np.asarray(result.energy_total, dtype=np.float64)
    standing_food = np.asarray(result.standing_food, dtype=np.float64)
    finite_disp = np.asarray(result.agent_dispersion, dtype=np.float64)
    finite_disp = finite_disp[np.isfinite(finite_disp)]
    step_end = int(step_start + config.metric_window)
    births_total = float(np.sum(births))
    births_per_step = births_total / config.metric_window
    pop_mean = float(np.mean(pop))
    expected_energy = prev_energy_total + config.food_energy * float(np.sum(food_eaten)) - float(np.sum(burn)) - float(np.sum(death_energy))
    final_energy = float(energy_total[-1])
    n_offspring = np.asarray(state.n_offspring)
    alive = np.asarray(state.alive, dtype=bool)
    best_idx = int(np.argmax(np.where(alive, n_offspring, -1))) if np.any(alive) else 0
    metrics = {
        "step_start": step_start,
        "step_end": step_end,
        "population_mean": pop_mean,
        "population_min": float(np.min(pop)),
        "population_max": float(np.max(pop)),
        "population_frac_of_nmax": float(np.max(pop) / config.n_max),
        "births": births_total,
        "deaths": float(np.sum(deaths)),
        "births_per_step": births_per_step,
        "turnover_time": float(pop_mean / births_per_step) if births_per_step > 0 else float("inf"),
        "births_capped_frac": float(np.mean(np.asarray(result.births_capped))),
        "energy_mean": float(np.mean(np.asarray(result.energy_mean))),
        "energy_std": float(np.mean(np.asarray(result.energy_std))),
        "energy_total": final_energy,
        "energy_audit_residual": final_energy - expected_energy,
        "standing_food_mean": float(np.mean(standing_food)),
        "standing_food_min": float(np.min(standing_food)),
        "total_food_eaten": float(np.sum(food_eaten)),
        "pellets_per_step": float(np.sum(food_eaten) / config.metric_window),
        "age_mean": float(np.mean(np.asarray(result.age_mean))),
        "age_max": float(np.max(np.asarray(result.age_max))),
        "lineage_depth_mean": float(np.mean(np.asarray(result.lineage_depth_mean))),
        "lineage_depth_max": float(np.max(np.asarray(result.lineage_depth_max))),
        "n_distinct_lineage_roots": _distinct_roots(state),
        "agent_dispersion_mean": float(np.mean(finite_disp)) if finite_disp.size else float("nan"),
        "best_genome": np.asarray(state.genomes[best_idx]).astype(float).tolist(),
    }
    metrics.update(_gene_stats(config, state, step_start))
    return metrics
