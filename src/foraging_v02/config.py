from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ConfigV02:
    world_size: float = 100.0
    n_food: int = 100
    regrow_delay: int = 5
    respawn_mode: str = "random"
    eat_radius: float = 2.0
    smell_sigma: float = 10.0
    sensor_angle_deg: float = 30.0
    sensor_dist: float = 5.0
    shared_food: bool = True

    E0: float = 100.0
    metabolic_base: float = 0.5
    move_cost: float = 0.5
    food_energy: float = 30.0
    max_turn: float = 0.5
    max_speed: float = 2.0
    evolve_speed: bool = True

    genome_dim: int = 5
    d_active: int = 4
    sigma_mut: float = 0.1
    floor_samples: int = 100_000
    floor_seed: int = 90210

    n_max: int = 512
    n_init: int = 64
    repro_threshold: float = 200.0
    repro_phi: float = 0.5
    b_max: int = 32
    age_cost: float = 0.0
    total_steps: int = 200_000
    metric_window: int = 500
    snapshot_every: int = 10_000
    neutral_genome_mode: bool = False
    neutral_ref_genome: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)

    master_seed: int = 12345
    schema_name: str = "foraging_v02"
    output_dir: str = "runs_v02"


def config_to_dict(config: ConfigV02) -> dict[str, Any]:
    return asdict(config)


def save_config(config: ConfigV02, path: Path) -> None:
    path.write_text(json.dumps(config_to_dict(config), sort_keys=True) + "\n", encoding="utf-8")


def load_config(path: Path) -> ConfigV02:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "neutral_ref_genome" in data:
        data["neutral_ref_genome"] = tuple(data["neutral_ref_genome"])
    return ConfigV02(**data)
