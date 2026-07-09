from __future__ import annotations

from dataclasses import replace

import numpy as np

from difference_wave_lme.config import SCENARIOS, SimulationConfig
from difference_wave_lme.methods import (
    difference_wave_test,
    run_methods,
    trial_level_lme,
)
from difference_wave_lme.simulate import simulate_dataset


def test_simulated_shapes_and_null_population_effect() -> None:
    config = replace(SimulationConfig(), n_subjects=5, trials_per_condition=4, n_times=7)
    rng = np.random.default_rng(123)
    dataset = simulate_dataset(config, SCENARIOS["null_constant_noise"], rng)

    assert dataset.data_uv.shape == (5, 2, 4, 7)
    assert dataset.time_ms.shape == (7,)
    assert np.allclose(dataset.population_effect_waveform_uv, 0.0)


def test_run_methods_has_three_comparators() -> None:
    config = replace(
        SimulationConfig(),
        n_subjects=8,
        trials_per_condition=6,
        n_times=9,
        noise_sd_uv=1.0,
    )
    rng = np.random.default_rng(456)
    dataset = simulate_dataset(config, SCENARIOS["effect_normal_constant_noise"], rng)

    difference = difference_wave_test(dataset.data_uv)
    method_names = [result.method for result in run_methods(dataset.data_uv, config)]

    assert difference.method == "difference_wave"
    assert method_names == [
        "difference_wave",
        "lme_random_intercept",
        "lme_random_intercept_slope",
    ]


def test_imbalanced_trial_counts_are_supported() -> None:
    config = replace(
        SimulationConfig(),
        n_subjects=6,
        trials_per_condition_b=5,
        trials_per_condition_a=3,
        n_times=5,
        noise_sd_uv=1.0,
        lme_maxiter=50,
    )
    rng = np.random.default_rng(654)
    dataset = simulate_dataset(config, SCENARIOS["effect_normal_constant_noise"], rng)

    assert dataset.data_uv.shape == (6, 2, 5, 5)
    assert np.isfinite(dataset.data_uv[:, 0, :5]).all()
    assert np.isfinite(dataset.data_uv[:, 1, :3]).all()
    assert np.isnan(dataset.data_uv[:, 1, 3:]).all()

    result = difference_wave_test(dataset.data_uv)
    manual_b = dataset.data_uv[:, 0, :5].mean(axis=1)
    manual_a = dataset.data_uv[:, 1, :3].mean(axis=1)
    manual_difference = (manual_a - manual_b).mean(axis=0)
    assert np.allclose(result.estimate_uv, manual_difference)

    lme_result = trial_level_lme(dataset.data_uv, config, "intercept")
    assert lme_result.estimate_uv.shape == (5,)


def test_subject_specific_trial_count_ranges_are_supported() -> None:
    config = replace(
        SimulationConfig(),
        n_subjects=12,
        trials_per_condition_b_range=(6, 9),
        trials_per_condition_a_range=(3, 5),
        n_times=5,
        noise_sd_uv=1.0,
    )
    rng = np.random.default_rng(987)
    dataset = simulate_dataset(config, SCENARIOS["effect_normal_constant_noise"], rng)

    b_counts = dataset.condition_trial_counts[:, 0]
    a_counts = dataset.condition_trial_counts[:, 1]
    assert b_counts.min() >= 6
    assert b_counts.max() <= 9
    assert a_counts.min() >= 3
    assert a_counts.max() <= 5
    assert dataset.data_uv.shape == (12, 2, int(b_counts.max()), 5)
    for subject_idx, (b_count, a_count) in enumerate(dataset.condition_trial_counts):
        assert np.isfinite(dataset.data_uv[subject_idx, 0, :b_count]).all()
        assert np.isfinite(dataset.data_uv[subject_idx, 1, :a_count]).all()
        assert np.isnan(dataset.data_uv[subject_idx, 0, b_count:]).all()
        assert np.isnan(dataset.data_uv[subject_idx, 1, a_count:]).all()


def test_lme_smoke_returns_expected_schema() -> None:
    config = replace(
        SimulationConfig(),
        n_subjects=6,
        trials_per_condition=6,
        n_times=3,
        noise_sd_uv=1.0,
        lme_maxiter=50,
    )
    rng = np.random.default_rng(789)
    dataset = simulate_dataset(config, SCENARIOS["effect_normal_constant_noise"], rng)

    result = trial_level_lme(dataset.data_uv, config, "intercept_slope")

    assert result.method == "lme_random_intercept_slope"
    assert result.estimate_uv.shape == (3,)
    assert result.pvalue.shape == (3,)
    assert result.failed.shape == (3,)


def test_jittered_truth_uses_observed_mean_effect_shape() -> None:
    config = replace(
        SimulationConfig(),
        n_subjects=8,
        trials_per_condition=20,
        n_times=21,
        latency_jitter_sd_ms=10.0,
        latency_jitter_exgauss_tau_ms=90.0,
        width_jitter_sd_ms=10.0,
    )
    rng = np.random.default_rng(321)
    dataset = simulate_dataset(
        config,
        SCENARIOS["effect_mixture_heterogeneous_noise_latency_width_jitter"],
        rng,
    )

    unjittered_sample_effect = dataset.subject_effect_peaks_uv.mean() * dataset.effect_shape
    assert not np.allclose(dataset.sample_effect_waveform_uv, unjittered_sample_effect)
