from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal


EffectMode = Literal["null", "normal", "mixture"]
NoiseMode = Literal["constant", "heterogeneous"]


@dataclass(frozen=True)
class SimulationConfig:
    n_subjects: int = 50
    trials_per_condition: int = 100
    trials_per_condition_b: int | None = None
    trials_per_condition_a: int | None = None
    trials_per_condition_b_range: tuple[int, int] | None = None
    trials_per_condition_a_range: tuple[int, int] | None = None
    n_times: int = 51
    time_start_ms: float = -200.0
    time_end_ms: float = 800.0

    common_peak_uv: float = 5.0
    common_peak_ms: float = 300.0
    common_width_ms: float = 80.0

    effect_peak_uv: float = 1.0
    effect_peak_ms: float = 320.0
    effect_width_ms: float = 70.0
    normal_subject_effect_sd_uv: float = 0.3

    mixture_positive_fraction: float = 0.70
    mixture_zero_fraction: float = 0.20
    mixture_reversed_fraction: float = 0.10
    mixture_positive_peak_uv: float = 1.0
    mixture_zero_peak_uv: float = 0.0
    mixture_reversed_peak_uv: float = -0.6
    mixture_within_group_sd_uv: float = 0.2

    subject_intercept_sd_uv: float = 1.0
    noise_sd_uv: float = 5.0
    heterogeneous_noise_lognormal_sigma: float = 0.35

    latency_jitter_sd_ms: float = 0.0
    latency_jitter_exgauss_tau_ms: float = 0.0
    width_jitter_sd_ms: float = 0.0

    alpha: float = 0.05
    effect_window_fraction_of_peak: float = 0.25
    lme_reml: bool = True
    lme_maxiter: int = 200

    seed: int = 20260708
    n_reps: int = 5
    output_dir: Path = Path("results")

    def to_json_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["output_dir"] = str(self.output_dir)
        return data


@dataclass(frozen=True)
class Scenario:
    name: str
    effect_mode: EffectMode
    noise_mode: NoiseMode
    latency_jitter_sd_ms: float = 0.0
    latency_jitter_exgauss_tau_ms: float = 0.0
    width_jitter_sd_ms: float = 0.0


SCENARIOS: dict[str, Scenario] = {
    "null_constant_noise": Scenario("null_constant_noise", "null", "constant"),
    "effect_normal_constant_noise": Scenario(
        "effect_normal_constant_noise", "normal", "constant"
    ),
    "effect_mixture_constant_noise": Scenario(
        "effect_mixture_constant_noise", "mixture", "constant"
    ),
    "null_heterogeneous_noise": Scenario(
        "null_heterogeneous_noise", "null", "heterogeneous"
    ),
    "effect_normal_heterogeneous_noise": Scenario(
        "effect_normal_heterogeneous_noise", "normal", "heterogeneous"
    ),
    "effect_mixture_heterogeneous_noise": Scenario(
        "effect_mixture_heterogeneous_noise", "mixture", "heterogeneous"
    ),
    "effect_mixture_heterogeneous_noise_latency_width_jitter": Scenario(
        "effect_mixture_heterogeneous_noise_latency_width_jitter",
        "mixture",
        "heterogeneous",
        latency_jitter_sd_ms=10.0,
        latency_jitter_exgauss_tau_ms=90.0,
        width_jitter_sd_ms=10.0,
    ),
}

DEFAULT_SCENARIOS = ("effect_normal_constant_noise",)
ALL_SCENARIOS = tuple(SCENARIOS)


def config_for_preset(preset: Literal["demo", "poc"]) -> SimulationConfig:
    base = SimulationConfig()
    if preset == "demo":
        return replace(base, n_reps=5, n_times=21)
    if preset == "poc":
        return replace(base, n_reps=100, n_times=51)
    raise ValueError(f"Unknown preset: {preset}")


def condition_trial_counts(config: SimulationConfig) -> tuple[int, int]:
    b_bounds, a_bounds = condition_trial_count_bounds(config)
    if b_bounds[0] != b_bounds[1] or a_bounds[0] != a_bounds[1]:
        raise ValueError("Condition trial counts are ranges, not fixed values.")
    b_trials = b_bounds[0]
    a_trials = a_bounds[0]
    if b_trials <= 0 or a_trials <= 0:
        raise ValueError("Condition trial counts must be positive.")
    return b_trials, a_trials


def condition_trial_count_bounds(
    config: SimulationConfig,
) -> tuple[tuple[int, int], tuple[int, int]]:
    b_trials = (
        config.trials_per_condition
        if config.trials_per_condition_b is None
        else config.trials_per_condition_b
    )
    a_trials = (
        config.trials_per_condition
        if config.trials_per_condition_a is None
        else config.trials_per_condition_a
    )
    b_bounds = (
        (b_trials, b_trials)
        if config.trials_per_condition_b_range is None
        else config.trials_per_condition_b_range
    )
    a_bounds = (
        (a_trials, a_trials)
        if config.trials_per_condition_a_range is None
        else config.trials_per_condition_a_range
    )
    for label, bounds in (("B", b_bounds), ("A", a_bounds)):
        low, high = bounds
        if low <= 0 or high <= 0:
            raise ValueError(f"Condition {label} trial-count bounds must be positive.")
        if low > high:
            raise ValueError(f"Condition {label} trial-count lower bound exceeds upper bound.")
    return b_bounds, a_bounds


def config_for_scenario(config: SimulationConfig, scenario: Scenario) -> SimulationConfig:
    default_config = SimulationConfig()
    latency_jitter = (
        config.latency_jitter_sd_ms
        if config.latency_jitter_sd_ms != default_config.latency_jitter_sd_ms
        else scenario.latency_jitter_sd_ms
    )
    latency_tail = (
        config.latency_jitter_exgauss_tau_ms
        if config.latency_jitter_exgauss_tau_ms
        != default_config.latency_jitter_exgauss_tau_ms
        else scenario.latency_jitter_exgauss_tau_ms
    )
    width_jitter = (
        config.width_jitter_sd_ms
        if config.width_jitter_sd_ms != default_config.width_jitter_sd_ms
        else scenario.width_jitter_sd_ms
    )
    return replace(
        config,
        latency_jitter_sd_ms=latency_jitter,
        latency_jitter_exgauss_tau_ms=latency_tail,
        width_jitter_sd_ms=width_jitter,
    )


def selected_scenarios(names: list[str] | None, all_scenarios: bool) -> list[Scenario]:
    if names:
        return [SCENARIOS[name] for name in names]
    if all_scenarios:
        return [SCENARIOS[name] for name in ALL_SCENARIOS]
    return [SCENARIOS[name] for name in DEFAULT_SCENARIOS]
