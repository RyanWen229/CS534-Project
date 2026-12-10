"""Configuration dataclasses and YAML loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple
import yaml


@dataclass
class DataConfig:
    train_year: int = 2022
    val_year: int = 2023
    test_year: int = 2024
    cutoff_minutes: int = 60
    bin_minutes: int = 60
    lookback_bins: int = 6
    max_overdue_minutes: float = 360.0
    use_weather: bool = False
    weather_mode: str = "none"  # none | origin_only | all
    audit_clocks: bool = True
    openflights_path: str = "data/metadata/openflights_airports.dat"
    min_cell_flights: int = 50
    train_target_clip: Optional[Tuple[float, float]] = (-60.0, 360.0)


@dataclass
class GraphConfig:
    airport_top_k_routes: int = 15
    airport_geo_radius_km: float = 400.0
    airport_geo_sigma_km: float = 250.0
    airline_top_k_flows: int = 12


@dataclass
class ModelConfig:
    mode: str = "full"  # full | airport_only | airline_only | flat_cell | no_graph | rewired_graph
    hidden_dim: int = 64
    num_heads: int = 4
    temporal_encoder: str = "gru"  # gru | cnn
    gnn_layers: int = 1
    dropout: float = 0.15
    emb_dim_carrier: int = 16
    emb_dim_airport: int = 24
    use_activity_mask: bool = True
    rewire_seed: int = 12345


@dataclass
class TrainingConfig:
    seed: int = 42
    epochs: int = 15
    snapshots_per_batch: int = 24
    max_flights_per_batch: int = 32768
    lr: float = 1.5e-3
    weight_decay: float = 1.0e-4
    loss: str = "huber"  # huber | l1 | mse
    huber_delta: float = 15.0
    use_amp: bool = True
    patience: int = 4
    grad_clip: float = 2.0
    num_workers: int = 2
    catboost_loss: str = "MAE"


@dataclass
class ProjectConfig:
    data: DataConfig = field(default_factory=DataConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def load_config(path: Optional[str | Path] = None) -> ProjectConfig:
    """Load ProjectConfig from a YAML file, falling back to defaults."""
    cfg = ProjectConfig()
    if path is None:
        return cfg
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if "data" in raw:
        d = dict(raw["data"])
        if d.get("train_target_clip") is not None:
            d["train_target_clip"] = tuple(d["train_target_clip"])
        cfg.data = DataConfig(**d)
    if "graph" in raw:
        cfg.graph = GraphConfig(**raw["graph"])
    if "model" in raw:
        cfg.model = ModelConfig(**raw["model"])
    if "training" in raw:
        cfg.training = TrainingConfig(**raw["training"])
    return cfg
