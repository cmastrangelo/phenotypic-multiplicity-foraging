from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .config import ConfigV02


class StateV02(NamedTuple):
    step: jax.Array
    rng: jax.Array
    genomes: jax.Array
    pos: jax.Array
    heading: jax.Array
    energy: jax.Array
    alive: jax.Array
    age: jax.Array
    lineage_depth: jax.Array
    lineage_root: jax.Array
    n_offspring: jax.Array
    food_alive: jax.Array
    food_timer: jax.Array
    food_positions: jax.Array


class WindowResult(NamedTuple):
    state: StateV02
    population: jax.Array
    births: jax.Array
    deaths: jax.Array
    births_capped: jax.Array
    energy_total: jax.Array
    energy_mean: jax.Array
    energy_std: jax.Array
    standing_food: jax.Array
    food_eaten: jax.Array
    metabolic_burn: jax.Array
    death_energy: jax.Array
    age_mean: jax.Array
    age_max: jax.Array
    lineage_depth_mean: jax.Array
    lineage_depth_max: jax.Array
    agent_dispersion: jax.Array
    birth_parent_slots: jax.Array
    birth_child_slots: jax.Array
    birth_counts: jax.Array
    death_slots: jax.Array
    death_offspring_counts: jax.Array


class ReplayResult(NamedTuple):
    state: StateV02
    positions: jax.Array
    headings: jax.Array
    energy: jax.Array
    alive: jax.Array
    food_alive: jax.Array
    food_positions: jax.Array


def toroidal_delta(a: jax.Array, b: jax.Array, world_size: float) -> jax.Array:
    return (a - b + world_size / 2.0) % world_size - world_size / 2.0


def toroidal_distance(a: jax.Array, b: jax.Array, world_size: float) -> jax.Array:
    return jnp.linalg.norm(toroidal_delta(a, b, world_size), axis=-1)


def init_state(config: ConfigV02, rng: jax.Array) -> StateV02:
    rng, genome_key, pos_key, heading_key, food_key = jax.random.split(rng, 5)
    genomes = jax.random.normal(genome_key, (config.n_max, config.genome_dim), dtype=jnp.float32)
    genomes = genomes.at[:, 4].set(0.0)
    init_alive = jnp.arange(config.n_max) < config.n_init
    pos = jax.random.uniform(pos_key, (config.n_max, 2), minval=0.0, maxval=config.world_size, dtype=jnp.float32)
    heading = jax.random.uniform(heading_key, (config.n_max,), minval=-jnp.pi, maxval=jnp.pi, dtype=jnp.float32)
    food_positions = jax.random.uniform(food_key, (config.n_food, 2), minval=0.0, maxval=config.world_size, dtype=jnp.float32)
    roots = jnp.arange(config.n_max, dtype=jnp.int32)
    return StateV02(
        step=jnp.array(0, dtype=jnp.int32),
        rng=rng,
        genomes=genomes,
        pos=pos,
        heading=heading,
        energy=jnp.where(init_alive, config.E0, 0.0).astype(jnp.float32),
        alive=init_alive,
        age=jnp.zeros((config.n_max,), dtype=jnp.int32),
        lineage_depth=jnp.zeros((config.n_max,), dtype=jnp.int32),
        lineage_root=roots,
        n_offspring=jnp.zeros((config.n_max,), dtype=jnp.int32),
        food_alive=jnp.ones((config.n_food,), dtype=bool),
        food_timer=jnp.zeros((config.n_food,), dtype=jnp.int32),
        food_positions=food_positions,
    )


def _sensor_smell(sensor_pos: jax.Array, state: StateV02, config: ConfigV02) -> jax.Array:
    deltas = toroidal_delta(sensor_pos[:, None, :], state.food_positions[None, :, :], config.world_size)
    d2 = jnp.sum(deltas * deltas, axis=-1)
    smell = jnp.exp(-d2 / (2.0 * config.smell_sigma * config.smell_sigma))
    return jnp.sum(jnp.where(state.food_alive[None, :], smell, 0.0), axis=1)


def _sense_food(state: StateV02, config: ConfigV02) -> tuple[jax.Array, jax.Array]:
    sensor_angle = jnp.deg2rad(config.sensor_angle_deg)
    left_heading = state.heading + sensor_angle
    right_heading = state.heading - sensor_angle
    left_pos = (state.pos + config.sensor_dist * jnp.stack([jnp.cos(left_heading), jnp.sin(left_heading)], axis=1)) % config.world_size
    right_pos = (state.pos + config.sensor_dist * jnp.stack([jnp.cos(right_heading), jnp.sin(right_heading)], axis=1)) % config.world_size
    left = _sensor_smell(left_pos, state, config)
    right = _sensor_smell(right_pos, state, config)
    return jnp.where(state.alive, left, 0.0), jnp.where(state.alive, right, 0.0)


def _regrow(state: StateV02, config: ConfigV02) -> StateV02:
    rng, food_key = jax.random.split(state.rng)
    random_positions = jax.random.uniform(food_key, (config.n_food, 2), minval=0.0, maxval=config.world_size, dtype=jnp.float32)
    dead = ~state.food_alive
    timer = jnp.where(dead, jnp.maximum(state.food_timer - 1, 0), 0)
    regrow_now = dead & (timer == 0)
    food_alive = state.food_alive | regrow_now
    food_positions = jnp.where(regrow_now[:, None], random_positions, state.food_positions)
    food_timer = jnp.where(food_alive, 0, timer)
    return state._replace(rng=rng, food_alive=food_alive, food_positions=food_positions, food_timer=food_timer)


def _eat(state: StateV02, pos: jax.Array, config: ConfigV02) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    food_dist = toroidal_distance(pos[:, None, :], state.food_positions[None, :, :], config.world_size)
    can_eat = (food_dist <= config.eat_radius) & state.alive[:, None] & state.food_alive[None, :]
    has_eater = jnp.any(can_eat, axis=0)
    winner_idx = jnp.argmax(can_eat.astype(jnp.int32), axis=0)
    agent_idx = jnp.arange(config.n_max, dtype=jnp.int32)[:, None]
    winner_mask = can_eat & has_eater[None, :] & (agent_idx == winner_idx[None, :])
    eaten_count = jnp.sum(winner_mask, axis=1).astype(jnp.int32)
    food_alive = state.food_alive & ~has_eater
    food_timer = jnp.where(has_eater, config.regrow_delay, state.food_timer)
    return eaten_count, food_alive, food_timer, jnp.sum(has_eater).astype(jnp.int32)


def _agent_dispersion(state: StateV02, config: ConfigV02) -> jax.Array:
    deltas = toroidal_delta(state.pos[:, None, :], state.pos[None, :, :], config.world_size)
    distances = jnp.linalg.norm(deltas, axis=-1)
    upper = jnp.triu(jnp.ones((config.n_max, config.n_max), dtype=bool), k=1)
    alive_pair = state.alive[:, None] & state.alive[None, :] & upper
    pair_count = jnp.sum(alive_pair)
    pair_sum = jnp.sum(jnp.where(alive_pair, distances, 0.0))
    return jnp.where(pair_count > 0, pair_sum / pair_count, jnp.nan)


def _births(state: StateV02, energy: jax.Array, config: ConfigV02) -> tuple[StateV02, jax.Array, jax.Array, jax.Array, jax.Array]:
    wants = state.alive & (energy >= config.repro_threshold)
    free = ~state.alive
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

    rng, mut_key, heading_key = jax.random.split(state.rng, 3)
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
    lineage_depth = state.lineage_depth.at[child_idx].set(jnp.where(active_birth, state.lineage_depth[parent_idx] + 1, state.lineage_depth[child_idx]))
    lineage_root = state.lineage_root.at[child_idx].set(jnp.where(active_birth, state.lineage_root[parent_idx], state.lineage_root[child_idx]))
    n_offspring = state.n_offspring.at[parent_idx].add(active_birth.astype(jnp.int32))
    n_offspring = n_offspring.at[child_idx].set(jnp.where(active_birth, 0, n_offspring[child_idx]))

    parent_slots = jnp.where(active_birth, parent_idx, -1)
    child_slots = jnp.where(active_birth, child_idx, -1)

    return state._replace(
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
    ), n_births, capped.astype(jnp.int32), parent_slots, child_slots


def step_env(state: StateV02, config: ConfigV02) -> tuple[StateV02, tuple]:
    state = _regrow(state, config)
    left_smell, right_smell = _sense_food(state, config)
    neutral_ref = jnp.asarray(config.neutral_ref_genome, dtype=jnp.float32)
    controller_genomes = jnp.where(config.neutral_genome_mode, neutral_ref[None, :], state.genomes)
    turn = jnp.tanh(controller_genomes[:, 0] * left_smell + controller_genomes[:, 1] * right_smell + controller_genomes[:, 2]) * config.max_turn
    speed = jax.nn.sigmoid(controller_genomes[:, 3]) * config.max_speed if config.evolve_speed else jnp.ones((config.n_max,), dtype=jnp.float32)
    new_heading_raw = state.heading + turn
    direction = jnp.stack([jnp.cos(new_heading_raw), jnp.sin(new_heading_raw)], axis=1)
    new_pos_raw = (state.pos + speed[:, None] * direction) % config.world_size
    pos = jnp.where(state.alive[:, None], new_pos_raw, state.pos)
    heading = jnp.where(state.alive, new_heading_raw, state.heading)

    eaten_count, food_alive, food_timer, food_eaten_total = _eat(state, pos, config)
    burn = jnp.where(state.alive, config.metabolic_base + config.move_cost * speed + config.age_cost * state.age.astype(jnp.float32), 0.0)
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
    state, births, capped, parent_slots, child_slots = _births(state, energy_after_death, config)
    population = jnp.sum(state.alive).astype(jnp.float32)
    alive_f = state.alive.astype(jnp.float32)
    energy_live = jnp.where(state.alive, state.energy, 0.0)
    energy_mean = jnp.where(population > 0, jnp.sum(energy_live) / population, 0.0)
    energy_std = jnp.where(population > 0, jnp.sqrt(jnp.sum(jnp.where(state.alive, (state.energy - energy_mean) ** 2, 0.0)) / population), 0.0)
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
    )
    return state, frame


@partial(jax.jit, static_argnames=("config",))
def run_window(state: StateV02, config: ConfigV02) -> WindowResult:
    final_state, frames = jax.lax.scan(lambda s, _: step_env(s, config), state, xs=None, length=config.metric_window)
    population, births, deaths, capped, energy_total, energy_mean, energy_std, standing_food, food_eaten, burn, death_energy, age_mean, age_max, depth_mean, depth_max, dispersion, parent_slots, child_slots, birth_counts, death_slots, death_offspring_counts = frames
    return WindowResult(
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


@partial(jax.jit, static_argnames=("config", "steps"))
def replay(state: StateV02, config: ConfigV02, steps: int) -> ReplayResult:
    def scan_step(s, _):
        next_state, _frame = step_env(s, config)
        return next_state, (
            next_state.pos,
            next_state.heading,
            next_state.energy,
            next_state.alive,
            next_state.food_alive,
            next_state.food_positions,
        )

    final_state, frames = jax.lax.scan(scan_step, state, xs=None, length=steps)
    positions, headings, energy, alive, food_alive, food_positions = frames
    return ReplayResult(final_state, positions, headings, energy, alive, food_alive, food_positions)
