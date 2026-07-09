from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from difference_wave_lme.config import SimulationConfig
from difference_wave_lme.metrics import effect_window_mask
from difference_wave_lme.methods import MethodResult
from difference_wave_lme.simulate import SimulatedDataset


METHOD_LABELS = {
    "difference_wave": "Difference wave",
    "lme_random_intercept": "LME RI",
    "lme_random_intercept_slope": "LME RI + slope",
}


def _label(method: str) -> str:
    return METHOD_LABELS.get(method, method)


def save_diagnostic_plots(
    dataset: SimulatedDataset,
    method_results: list[MethodResult],
    config: SimulationConfig,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _plot_true_waveforms(dataset, output_dir / "true_waveforms.png")
    _plot_subject_effect_peaks(dataset, output_dir / "subject_effect_peaks.png")
    _plot_single_trials(dataset, output_dir / "single_trials.png")
    _plot_condition_averages(dataset, output_dir / "condition_averages.png")
    _plot_method_estimates(dataset, method_results, output_dir / "method_estimates.png")
    _plot_method_pvalues(dataset, method_results, config, output_dir / "method_pvalues.png")


def _plot_true_waveforms(dataset: SimulatedDataset, path: Path) -> None:
    time = dataset.time_ms
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    axes[0].plot(time, dataset.common_waveform_uv, label="B/common")
    axes[0].plot(
        time,
        dataset.common_waveform_uv + dataset.population_effect_waveform_uv,
        label="A population mean",
    )
    axes[0].set_title("True condition waveforms")
    axes[0].set_xlabel("Time (ms)")
    axes[0].set_ylabel("Voltage (uV)")
    axes[0].legend()

    axes[1].plot(time, dataset.population_effect_waveform_uv, label="Population A-B")
    axes[1].plot(time, dataset.sample_effect_waveform_uv, label="Sample A-B", linestyle="--")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("True condition effect")
    axes[1].set_xlabel("Time (ms)")
    axes[1].set_ylabel("A-B voltage (uV)")
    axes[1].legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_subject_effect_peaks(dataset: SimulatedDataset, path: Path) -> None:
    subject_ids = np.arange(dataset.subject_effect_peaks_uv.size)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    axes[0].scatter(subject_ids, dataset.subject_effect_peaks_uv, s=28, alpha=0.85)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].axhline(
        dataset.subject_effect_peaks_uv.mean(),
        color="tab:red",
        linestyle="--",
        label=f"Sample mean={dataset.subject_effect_peaks_uv.mean():.2f} uV",
    )
    axes[0].set_title("True subject A-B peak effects")
    axes[0].set_xlabel("Subject")
    axes[0].set_ylabel("Peak A-B effect (uV)")
    axes[0].legend()

    axes[1].hist(dataset.subject_noise_sd_uv, bins=12, color="tab:gray", edgecolor="white")
    axes[1].set_title("Subject noise SDs")
    axes[1].set_xlabel("Noise SD (uV)")
    axes[1].set_ylabel("Subjects")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_single_trials(dataset: SimulatedDataset, path: Path) -> None:
    time = dataset.time_ms
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, constrained_layout=True)
    subject_indices = np.linspace(0, dataset.data_uv.shape[0] - 1, 3, dtype=int)
    for ax, subject_idx in zip(axes, subject_indices):
        for condition_idx, color, label in [(0, "tab:blue", "B"), (1, "tab:orange", "A")]:
            trials = dataset.data_uv[subject_idx, condition_idx, :10]
            trials = trials[np.isfinite(trials).all(axis=1)]
            ax.plot(time, trials.T, color=color, alpha=0.18, linewidth=0.8)
            ax.plot(time, trials.mean(axis=0), color=color, linewidth=2, label=label)
        ax.set_title(
            f"Subject {subject_idx}: single trials "
            f"(noise SD={dataset.subject_noise_sd_uv[subject_idx]:.2f} uV)"
        )
        ax.set_ylabel("Voltage (uV)")
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("Time (ms)")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_condition_averages(dataset: SimulatedDataset, path: Path) -> None:
    time = dataset.time_ms
    condition_means = np.nanmean(dataset.data_uv, axis=2)
    diff = condition_means[:, 1] - condition_means[:, 0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for subject_idx in range(condition_means.shape[0]):
        axes[0].plot(time, condition_means[subject_idx, 0], color="tab:blue", alpha=0.08)
        axes[0].plot(time, condition_means[subject_idx, 1], color="tab:orange", alpha=0.08)
        axes[1].plot(time, diff[subject_idx], color="gray", alpha=0.12)
    axes[0].plot(time, condition_means[:, 0].mean(axis=0), color="tab:blue", linewidth=2.5, label="B")
    axes[0].plot(time, condition_means[:, 1].mean(axis=0), color="tab:orange", linewidth=2.5, label="A")
    axes[0].set_title("Subject condition averages")
    axes[0].set_xlabel("Time (ms)")
    axes[0].set_ylabel("Voltage (uV)")
    axes[0].legend()

    axes[1].plot(time, diff.mean(axis=0), color="black", linewidth=2.5, label="Observed mean A-B")
    axes[1].plot(time, dataset.sample_effect_waveform_uv, color="tab:green", linestyle="--", label="True sample A-B")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("Subject difference waves")
    axes[1].set_xlabel("Time (ms)")
    axes[1].set_ylabel("A-B voltage (uV)")
    axes[1].legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_method_estimates(
    dataset: SimulatedDataset, method_results: list[MethodResult], path: Path
) -> None:
    time = dataset.time_ms
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    ax.plot(time, dataset.sample_effect_waveform_uv, color="black", linewidth=2.5, label="True sample A-B")
    for result in method_results:
        ax.plot(time, result.estimate_uv, linewidth=1.8, label=_label(result.method))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Estimated condition effect")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("A-B voltage (uV)")
    ax.legend(ncol=2)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_method_pvalues(
    dataset: SimulatedDataset, method_results: list[MethodResult], config: SimulationConfig, path: Path
) -> None:
    time = dataset.time_ms
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    for result in method_results:
        pvalues = np.where(np.isfinite(result.pvalue), result.pvalue, 1.0)
        ax.plot(time, pvalues, linewidth=1.8, label=_label(result.method))
    ax.axhline(config.alpha, color="black", linewidth=1, linestyle="--", label="p=.05")
    ax.set_title("Pointwise p-values")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("p-value")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(ncol=2)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_summary_plots(
    long_results: pd.DataFrame,
    time_summary: pd.DataFrame,
    config: SimulationConfig,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for scenario in time_summary["scenario"].unique():
        scenario_summary = time_summary[time_summary["scenario"] == scenario]
        scenario_long = long_results[long_results["scenario"] == scenario]
        _plot_detection_summary(scenario, scenario_summary, output_dir / f"{scenario}_detection.png")
        _plot_estimation_summary(scenario, scenario_summary, output_dir / f"{scenario}_estimation.png")
        _plot_failure_summary(scenario, scenario_summary, output_dir / f"{scenario}_lme_failures.png")
        _plot_subject_effects(scenario, scenario_long, config, output_dir / f"{scenario}_subject_effects.png")


def _plot_detection_summary(scenario: str, summary: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True, constrained_layout=True)
    for method, group in summary.groupby("method", sort=False):
        axes[0].plot(group["time_ms"], group["uncorrected_rate"], label=_label(method))
        axes[1].plot(group["time_ms"], group["fdr_rate"], label=_label(method))
    axes[0].set_title(f"{scenario}: uncorrected detection")
    axes[1].set_title(f"{scenario}: FDR detection")
    for ax in axes:
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Detection rate")
        ax.set_ylim(-0.02, 1.02)
        ax.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_estimation_summary(scenario: str, summary: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    first_method = summary["method"].iloc[0]
    true_group = summary[summary["method"] == first_method]
    axes[0].plot(
        true_group["time_ms"],
        true_group["mean_true_sample_effect_uv"],
        color="black",
        linewidth=2.5,
        label="Mean true sample A-B",
    )
    for method, group in summary.groupby("method", sort=False):
        axes[0].plot(group["time_ms"], group["mean_estimate_uv"], label=_label(method))
        axes[1].plot(group["time_ms"], group["rmse_vs_sample_uv"], label=_label(method))
    axes[0].set_title(f"{scenario}: mean estimates")
    axes[1].set_title(f"{scenario}: RMSE vs sample truth")
    for ax in axes:
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("uV")
        ax.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_failure_summary(scenario: str, summary: pd.DataFrame, path: Path) -> None:
    lme_summary = summary[summary["method"].str.startswith("lme_")]
    if lme_summary.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for method, group in lme_summary.groupby("method", sort=False):
        ax.plot(group["time_ms"], group["failure_rate"], label=_label(method))
    ax.set_title(f"{scenario}: LME failure rate")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Failure rate")
    ax.set_ylim(-0.02, 1.02)
    ax.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_subject_effects(
    scenario: str, long_results: pd.DataFrame, config: SimulationConfig, path: Path
) -> None:
    first_rep = long_results[long_results["rep"] == long_results["rep"].min()]
    true_effect = first_rep.drop_duplicates("time_ms")["true_population_effect_uv"].to_numpy()
    times = first_rep.drop_duplicates("time_ms")["time_ms"].to_numpy()
    window = effect_window_mask(true_effect, config.effect_window_fraction_of_peak)
    fig, ax = plt.subplots(figsize=(8, 3), constrained_layout=True)
    ax.plot(times, true_effect, color="black", label="Population A-B")
    if window.any():
        ax.fill_between(times, true_effect, where=window, color="tab:green", alpha=0.25, label="Effect window")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(f"{scenario}: true effect window")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("A-B voltage (uV)")
    ax.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)
