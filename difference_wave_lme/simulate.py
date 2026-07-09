from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from difference_wave_lme.config import (
    Scenario,
    SimulationConfig,
    condition_trial_count_bounds,
)


@dataclass(frozen=True)
class SimulatedDataset:
    data_uv: NDArray[np.float64]
    time_ms: NDArray[np.float64]
    common_waveform_uv: NDArray[np.float64]
    effect_shape: NDArray[np.float64]
    population_effect_waveform_uv: NDArray[np.float64]
    sample_effect_waveform_uv: NDArray[np.float64]
    subject_effect_peaks_uv: NDArray[np.float64]
    subject_noise_sd_uv: NDArray[np.float64]
    subject_offsets_uv: NDArray[np.float64]
    condition_trial_counts: NDArray[np.int_]
    scenario_name: str


def gaussian(time_ms: NDArray[np.float64], center_ms: float, width_ms: float) -> NDArray[np.float64]:
    return np.exp(-0.5 * ((time_ms - center_ms) / width_ms) ** 2)


def make_time(config: SimulationConfig) -> NDArray[np.float64]:
    return np.linspace(config.time_start_ms, config.time_end_ms, config.n_times)


def make_waveforms(config: SimulationConfig) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    time_ms = make_time(config)
    common_shape = gaussian(time_ms, config.common_peak_ms, config.common_width_ms)
    effect_shape = gaussian(time_ms, config.effect_peak_ms, config.effect_width_ms)
    return time_ms, config.common_peak_uv * common_shape, effect_shape


def population_effect_peak(config: SimulationConfig, scenario: Scenario) -> float:
    if scenario.effect_mode == "null":
        return 0.0
    if scenario.effect_mode == "normal":
        return config.effect_peak_uv
    if scenario.effect_mode == "mixture":
        return (
            config.mixture_positive_fraction * config.mixture_positive_peak_uv
            + config.mixture_zero_fraction * config.mixture_zero_peak_uv
            + config.mixture_reversed_fraction * config.mixture_reversed_peak_uv
        )
    raise ValueError(f"Unknown effect mode: {scenario.effect_mode}")


def sample_subject_effects(
    config: SimulationConfig, scenario: Scenario, rng: np.random.Generator
) -> NDArray[np.float64]:
    if scenario.effect_mode == "null":
        return rng.normal(0.0, config.normal_subject_effect_sd_uv, config.n_subjects)
    if scenario.effect_mode == "normal":
        return rng.normal(
            config.effect_peak_uv, config.normal_subject_effect_sd_uv, config.n_subjects
        )
    if scenario.effect_mode == "mixture":
        probs = np.array(
            [
                config.mixture_positive_fraction,
                config.mixture_zero_fraction,
                config.mixture_reversed_fraction,
            ],
            dtype=float,
        )
        probs = probs / probs.sum()
        centers = np.array(
            [
                config.mixture_positive_peak_uv,
                config.mixture_zero_peak_uv,
                config.mixture_reversed_peak_uv,
            ],
            dtype=float,
        )
        group_idx = rng.choice(3, size=config.n_subjects, p=probs)
        return centers[group_idx] + rng.normal(
            0.0, config.mixture_within_group_sd_uv, config.n_subjects
        )
    raise ValueError(f"Unknown effect mode: {scenario.effect_mode}")


def sample_subject_noise(
    config: SimulationConfig, scenario: Scenario, rng: np.random.Generator
) -> NDArray[np.float64]:
    if scenario.noise_mode == "constant":
        return np.full(config.n_subjects, config.noise_sd_uv)
    if scenario.noise_mode == "heterogeneous":
        return rng.lognormal(
            mean=np.log(config.noise_sd_uv),
            sigma=config.heterogeneous_noise_lognormal_sigma,
            size=config.n_subjects,
        )
    raise ValueError(f"Unknown noise mode: {scenario.noise_mode}")


def _trial_waveforms(
    config: SimulationConfig,
    time_ms: NDArray[np.float64],
    common_waveform_uv: NDArray[np.float64],
    effect_shape: NDArray[np.float64],
    rng: np.random.Generator,
    n_trials_total: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if (
        config.latency_jitter_sd_ms == 0
        and config.latency_jitter_exgauss_tau_ms == 0
        and config.width_jitter_sd_ms == 0
    ):
        common = np.broadcast_to(common_waveform_uv, (n_trials_total, config.n_times))
        effect = np.broadcast_to(effect_shape, (n_trials_total, config.n_times))
        return common.copy(), effect.copy()

    latency_shifts = rng.normal(0.0, config.latency_jitter_sd_ms, n_trials_total)
    if config.latency_jitter_exgauss_tau_ms > 0:
        latency_shifts += (
            rng.exponential(config.latency_jitter_exgauss_tau_ms, n_trials_total)
            - config.latency_jitter_exgauss_tau_ms
        )
    width_shifts = rng.normal(0.0, config.width_jitter_sd_ms, n_trials_total)
    common = np.empty((n_trials_total, config.n_times), dtype=float)
    effect = np.empty_like(common)
    for trial_idx, (latency_shift, width_shift) in enumerate(zip(latency_shifts, width_shifts)):
        common_width = max(1.0, config.common_width_ms + width_shift)
        effect_width = max(1.0, config.effect_width_ms + width_shift)
        common[trial_idx] = config.common_peak_uv * gaussian(
            time_ms, config.common_peak_ms + latency_shift, common_width
        )
        effect[trial_idx] = gaussian(
            time_ms, config.effect_peak_ms + latency_shift, effect_width
        )
    return common, effect


def sample_condition_trial_counts(
    config: SimulationConfig, rng: np.random.Generator
) -> NDArray[np.int_]:
    b_bounds, a_bounds = condition_trial_count_bounds(config)
    counts = np.empty((config.n_subjects, 2), dtype=int)
    for condition_idx, (low, high) in enumerate((b_bounds, a_bounds)):
        if low == high:
            counts[:, condition_idx] = low
        else:
            counts[:, condition_idx] = rng.integers(low, high + 1, size=config.n_subjects)
    return counts


def simulate_dataset(
    config: SimulationConfig, scenario: Scenario, rng: np.random.Generator
) -> SimulatedDataset:
    time_ms, common_waveform_uv, effect_shape = make_waveforms(config)
    subject_effects = sample_subject_effects(config, scenario, rng)
    subject_noise_sd = sample_subject_noise(config, scenario, rng)
    subject_offsets = rng.normal(0.0, config.subject_intercept_sd_uv, config.n_subjects)

    n_conditions = 2
    trial_counts = sample_condition_trial_counts(config, rng)
    max_trials = int(trial_counts.max())
    data = np.full(
        (config.n_subjects, n_conditions, max_trials, config.n_times),
        np.nan,
        dtype=float,
    )

    n_trials_total = int(trial_counts.sum())
    common_trials, effect_trials = _trial_waveforms(
        config, time_ms, common_waveform_uv, effect_shape, rng, n_trials_total
    )
    subject_effect_shape_means = np.empty((config.n_subjects, config.n_times), dtype=float)
    trial_cursor = 0
    for subject_idx in range(config.n_subjects):
        for condition_code in range(n_conditions):
            n_trials = int(trial_counts[subject_idx, condition_code])
            trial_slice = slice(trial_cursor, trial_cursor + n_trials)
            signal = common_trials[trial_slice]
            if condition_code == 1:
                subject_effect_shape_means[subject_idx] = effect_trials[trial_slice].mean(axis=0)
                signal = signal + subject_effects[subject_idx] * effect_trials[trial_slice]
            noise = rng.normal(
                0.0, subject_noise_sd[subject_idx], size=(n_trials, config.n_times)
            )
            data[subject_idx, condition_code, :n_trials] = (
                signal + subject_offsets[subject_idx] + noise
            )
            trial_cursor += n_trials

    mean_common_waveform = common_trials.mean(axis=0)
    mean_effect_shape = subject_effect_shape_means.mean(axis=0)
    population_effect = population_effect_peak(config, scenario) * mean_effect_shape
    sample_effect = (subject_effects[:, None] * subject_effect_shape_means).mean(axis=0)
    return SimulatedDataset(
        data_uv=data,
        time_ms=time_ms,
        common_waveform_uv=mean_common_waveform,
        effect_shape=effect_shape,
        population_effect_waveform_uv=population_effect,
        sample_effect_waveform_uv=sample_effect,
        subject_effect_peaks_uv=subject_effects,
        subject_noise_sd_uv=subject_noise_sd,
        subject_offsets_uv=subject_offsets,
        condition_trial_counts=trial_counts,
        scenario_name=scenario.name,
    )
