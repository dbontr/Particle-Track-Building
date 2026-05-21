from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Mapping, Optional


@dataclass
class BaseBrancherConfig:
    """Typed configuration base for brancher runtime settings."""

    layer_surfaces: Optional[dict] = None
    noise_std: Optional[float] = None
    B_z: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "BaseBrancherConfig":
        fields = {k: payload.get(k) for k in cls.__dataclass_fields__.keys() if k != "extra"}  # type: ignore[attr-defined]
        known = set(fields.keys())
        extra = {k: v for k, v in payload.items() if k not in known}
        return cls(**fields, extra=extra)

    def to_runtime_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        extra = raw.pop("extra", {})
        out = {k: v for k, v in raw.items() if v is not None}
        out.update(extra)
        return out


@dataclass
class EKFConfig(BaseBrancherConfig):
    num_branches: Optional[int] = None
    survive_top: Optional[int] = None
    max_cands: Optional[int] = None
    step_candidates: Optional[int] = None
    gate_multiplier: Optional[float] = None
    gate_tighten: Optional[float] = None
    build_graph: Optional[bool] = None


@dataclass
class AStarConfig(BaseBrancherConfig):
    max_cands: Optional[int] = None
    step_candidates: Optional[int] = None
    gate_multiplier: Optional[float] = None
    beam_width: Optional[int] = None
    angle_weight: Optional[float] = None
    curvature_weight: Optional[float] = None
    trend_weight: Optional[float] = None
    switch_margin: Optional[float] = None
    perp_weight: Optional[float] = None
    flip_weight: Optional[float] = None
    ema_alpha: Optional[float] = None
    theta_max: Optional[float] = None
    taper_last_frac: Optional[float] = None
    min_gate_multiplier: Optional[float] = None


@dataclass
class ACOConfig(BaseBrancherConfig):
    n_ants: Optional[int] = None
    n_iters: Optional[int] = None
    evap_rate: Optional[float] = None
    alpha: Optional[float] = None
    beta: Optional[float] = None
    max_cands: Optional[int] = None
    step_candidates: Optional[int] = None
    gate_multiplier: Optional[float] = None
    tau_min: Optional[float] = None
    tau_max: Optional[float] = None
    angle_weight: Optional[float] = None
    curvature_weight: Optional[float] = None
    rng_seed: Optional[int] = None


@dataclass
class PSOConfig(BaseBrancherConfig):
    n_particles: Optional[int] = None
    n_iters: Optional[int] = None
    w: Optional[float] = None
    c1: Optional[float] = None
    c2: Optional[float] = None
    max_cands: Optional[int] = None
    step_candidates: Optional[int] = None
    gate_multiplier: Optional[float] = None
    gate_quantile: Optional[float] = None
    epsilon_greedy: Optional[float] = None
    eps_min: Optional[float] = None
    temp0: Optional[float] = None
    temp_min: Optional[float] = None
    v_clamp: Optional[float] = None
    patience: Optional[int] = None
    rng_seed: Optional[int] = None


@dataclass
class SAConfig(BaseBrancherConfig):
    initial_temp: Optional[float] = None
    cooling_rate: Optional[float] = None
    n_iters: Optional[int] = None
    max_cands: Optional[int] = None
    step_candidates: Optional[int] = None
    max_no_improve: Optional[int] = None
    gate_multiplier: Optional[float] = None
    gate_tighten: Optional[float] = None
    time_budget_s: Optional[float] = None
    build_graph: Optional[bool] = None
    graph_stride: Optional[int] = None
    min_temp: Optional[float] = None
    deny_hits: Optional[list[int]] = None


@dataclass
class GAConfig(BaseBrancherConfig):
    pop_size: Optional[int] = None
    n_gens: Optional[int] = None
    cx_rate: Optional[float] = None
    mut_rate: Optional[float] = None
    max_cands: Optional[int] = None
    step_candidates: Optional[int] = None
    elite_frac: Optional[float] = None
    tournament_k: Optional[int] = None
    patience: Optional[int] = None
    rng_seed: Optional[int] = None


@dataclass
class HungarianConfig(BaseBrancherConfig):
    max_cands: Optional[int] = None
    beam_size: Optional[int] = None
    step_candidates: Optional[int] = None
    gate_multiplier: Optional[float] = None
    gate_tighten: Optional[float] = None
    build_graph: Optional[bool] = None


BrancherConfigType = BaseBrancherConfig


@dataclass
class RuntimeConfig:
    """Canonical runtime config with normalized brancher keys."""

    branchers: Dict[str, BrancherConfigType]

    def get_brancher(self, key: str) -> BrancherConfigType:
        return self.branchers[key]

    def runtime_params(self, key: str) -> Dict[str, Any]:
        return self.get_brancher(key).to_runtime_dict()
