from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from statsmodels.stats.multitest import fdrcorrection

from difference_wave_lme.config import Scenario, SimulationConfig
from difference_wave_lme.methods import MethodResult
from difference_wave_lme.simulate import SimulatedDataset


def fdr_mask(pvalues: NDArray[np.float64], alpha: float) -> NDArray[np.bool_]:
    valid = np.isfinite(pvalues)
    reject = np.zeros_like(pvalues, dtype=bool)
    if valid.any():
        reject_valid, _ = fdrcorrection(pvalues[valid], alpha=alpha)
        reject[valid] = reject_valid
    return reject


def effect_window_mask(
    true_effect_uv: NDArray[np.float64], fraction_of_peak: float
) -> NDArray[np.bool_]:
    peak = float(np.nanmax(np.abs(true_effect_uv)))
    if peak == 0.0:
        return np.zeros_like(true_effect_uv, dtype=bool)
    return np.abs(true_effect_uv) >= fraction_of_peak * peak


def results_to_frame(
    scenario: Scenario,
    rep_idx: int,
    dataset: SimulatedDataset,
    method_results: list[MethodResult],
    config: SimulationConfig,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for result in method_results:
        fdr_reject = fdr_mask(result.pvalue, config.alpha)
        frame = pd.DataFrame(
            {
                "scenario": scenario.name,
                "effect_mode": scenario.effect_mode,
                "noise_mode": scenario.noise_mode,
                "rep": rep_idx,
                "method": result.method,
                "time_ms": dataset.time_ms,
                "true_population_effect_uv": dataset.population_effect_waveform_uv,
                "true_sample_effect_uv": dataset.sample_effect_waveform_uv,
                "estimate_uv": result.estimate_uv,
                "stderr_uv": result.stderr_uv,
                "pvalue": result.pvalue,
                "significant_uncorrected": result.pvalue < config.alpha,
                "significant_fdr": fdr_reject,
                "failed": result.failed,
            }
        )
        frame["error_vs_sample_uv"] = frame["estimate_uv"] - frame["true_sample_effect_uv"]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def summarize_by_time(results: pd.DataFrame) -> pd.DataFrame:
    grouped = results.groupby(["scenario", "method", "time_ms"], sort=False)
    summary = grouped.agg(
        mean_true_population_effect_uv=("true_population_effect_uv", "mean"),
        mean_true_sample_effect_uv=("true_sample_effect_uv", "mean"),
        mean_estimate_uv=("estimate_uv", "mean"),
        bias_vs_sample_uv=("error_vs_sample_uv", "mean"),
        rmse_vs_sample_uv=("error_vs_sample_uv", lambda x: float(np.sqrt(np.nanmean(x**2)))),
        uncorrected_rate=("significant_uncorrected", "mean"),
        fdr_rate=("significant_fdr", "mean"),
        failure_rate=("failed", "mean"),
    )
    return summary.reset_index()


def summarize_by_rep(results: pd.DataFrame, config: SimulationConfig) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    key_cols = ["scenario", "method", "rep"]
    for (scenario, method, rep_idx), group in results.groupby(key_cols, sort=False):
        true_population = group["true_population_effect_uv"].to_numpy()
        in_window = effect_window_mask(true_population, config.effect_window_fraction_of_peak)
        uncorrected = group["significant_uncorrected"].to_numpy(dtype=bool)
        fdr = group["significant_fdr"].to_numpy(dtype=bool)
        failed = group["failed"].to_numpy(dtype=bool)
        rows.append(
            {
                "scenario": scenario,
                "method": method,
                "rep": rep_idx,
                "has_true_effect_window": bool(in_window.any()),
                "any_uncorrected_anywhere": bool(uncorrected.any()),
                "any_fdr_anywhere": bool(fdr.any()),
                "any_uncorrected_in_window": bool((uncorrected & in_window).any()),
                "any_fdr_in_window": bool((fdr & in_window).any()),
                "failure_rate": float(failed.mean()),
            }
        )
    return pd.DataFrame(rows)
