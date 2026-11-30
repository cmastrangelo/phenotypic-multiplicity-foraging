from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from .env import StateV02


def snapshot_path(run_dir: Path, step: int) -> Path:
    return run_dir / "snapshots" / f"step_{step:07d}.npz"


def save_snapshot(run_dir: Path, run_id: str, state: StateV02) -> Path:
    step = int(np.asarray(state.step))
    path = snapshot_path(run_dir, step)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        run_id=run_id,
        step=step,
        rng=np.asarray(state.rng),
        genomes=np.asarray(state.genomes),
        pos=np.asarray(state.pos),
        heading=np.asarray(state.heading),
        energy=np.asarray(state.energy),
        alive=np.asarray(state.alive),
        age=np.asarray(state.age),
        lineage_depth=np.asarray(state.lineage_depth),
        lineage_root=np.asarray(state.lineage_root),
        n_offspring=np.asarray(state.n_offspring),
        food_alive=np.asarray(state.food_alive),
        food_timer=np.asarray(state.food_timer),
        food_positions=np.asarray(state.food_positions),
    )
    return path


def load_snapshot(path: Path) -> tuple[str, StateV02]:
    data = np.load(path, allow_pickle=False)
    state = StateV02(
        step=jnp.asarray(data["step"], dtype=jnp.int32),
        rng=jnp.asarray(data["rng"], dtype=jnp.uint32),
        genomes=jnp.asarray(data["genomes"], dtype=jnp.float32),
        pos=jnp.asarray(data["pos"], dtype=jnp.float32),
        heading=jnp.asarray(data["heading"], dtype=jnp.float32),
        energy=jnp.asarray(data["energy"], dtype=jnp.float32),
        alive=jnp.asarray(data["alive"], dtype=bool),
        age=jnp.asarray(data["age"], dtype=jnp.int32),
        lineage_depth=jnp.asarray(data["lineage_depth"], dtype=jnp.int32),
        lineage_root=jnp.asarray(data["lineage_root"], dtype=jnp.int32),
        n_offspring=jnp.asarray(data["n_offspring"], dtype=jnp.int32),
        food_alive=jnp.asarray(data["food_alive"], dtype=bool),
        food_timer=jnp.asarray(data["food_timer"], dtype=jnp.int32),
        food_positions=jnp.asarray(data["food_positions"], dtype=jnp.float32),
    )
    return str(data["run_id"]), state
