from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import warnings

import numpy as np
from numpy.typing import NDArray
from scipy import stats
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from difference_wave_lme.config import SimulationConfig


@dataclass(frozen=True)
class MethodResult:
    method: str
    estimate_uv: NDArray[np.float64]
    pvalue: NDArray[np.float64]
    stderr_uv: NDArray[np.float64]
    failed: NDArray[np.bool_]


def difference_wave_test(data_uv: NDArray[np.float64]) -> MethodResult:
    condition_means = np.nanmean(data_uv, axis=2)
    subject_differences = condition_means[:, 1, :] - condition_means[:, 0, :]
    ttest = stats.ttest_1samp(subject_differences, popmean=0.0, axis=0)
    estimate = subject_differences.mean(axis=0)
    stderr = stats.sem(subject_differences, axis=0)
    failed = ~np.isfinite(ttest.pvalue)
    return MethodResult("difference_wave", estimate, ttest.pvalue, stderr, failed)


def _lme_design(data_uv: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    n_subjects, n_conditions, n_trials, n_times = data_uv.shape
    if n_conditions != 2:
        raise ValueError("Expected exactly two conditions ordered as B=0, A=1.")

    y_by_time = data_uv.reshape(n_subjects * n_conditions * n_trials, n_times)
    groups = np.repeat(np.arange(n_subjects), n_conditions * n_trials)
    condition = np.tile(np.repeat([0.0, 1.0], n_trials), n_subjects)
    exog = np.column_stack([np.ones_like(condition), condition])
    valid_rows = np.isfinite(y_by_time).all(axis=1)
    return y_by_time[valid_rows], groups[valid_rows], exog[valid_rows]


def _fit_one_mixedlm(
    y: NDArray[np.float64],
    groups: NDArray[np.float64],
    exog: NDArray[np.float64],
    exog_re: NDArray[np.float64],
    config: SimulationConfig,
) -> tuple[float, float, float, bool]:
    for method in ("lbfgs", "powell"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                warnings.simplefilter("ignore", RuntimeWarning)
                warnings.filterwarnings(
                    "ignore",
                    message="Random effects covariance is singular",
                    category=UserWarning,
                )
                model = MixedLM(y, exog, groups=groups, exog_re=exog_re)
                fit = model.fit(
                    reml=config.lme_reml,
                    method=method,
                    maxiter=config.lme_maxiter,
                    disp=False,
                )
            if not getattr(fit, "converged", False):
                continue
            estimate = float(np.asarray(fit.fe_params)[1])
            stderr = float(np.asarray(fit.bse_fe)[1])
            if not np.isfinite(estimate) or not np.isfinite(stderr) or stderr <= 0:
                continue
            pvalue = float(2.0 * stats.norm.sf(abs(estimate / stderr)))
            return estimate, pvalue, stderr, False
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            continue
        except Exception:
            continue
    return np.nan, np.nan, np.nan, True


def trial_level_lme(
    data_uv: NDArray[np.float64],
    config: SimulationConfig,
    random_effects: Literal["intercept", "intercept_slope"],
) -> MethodResult:
    y_by_time, groups, exog = _lme_design(data_uv)
    if random_effects == "intercept":
        method_name = "lme_random_intercept"
        exog_re = exog[:, [0]]
    elif random_effects == "intercept_slope":
        method_name = "lme_random_intercept_slope"
        exog_re = exog
    else:
        raise ValueError(f"Unknown random-effects structure: {random_effects}")

    n_times = data_uv.shape[-1]
    estimates = np.full(n_times, np.nan, dtype=float)
    pvalues = np.full(n_times, np.nan, dtype=float)
    stderrs = np.full(n_times, np.nan, dtype=float)
    failed = np.ones(n_times, dtype=bool)
    for time_idx in range(n_times):
        estimates[time_idx], pvalues[time_idx], stderrs[time_idx], failed[time_idx] = (
            _fit_one_mixedlm(y_by_time[:, time_idx], groups, exog, exog_re, config)
        )
    return MethodResult(method_name, estimates, pvalues, stderrs, failed)


def run_methods(data_uv: NDArray[np.float64], config: SimulationConfig) -> list[MethodResult]:
    return [
        difference_wave_test(data_uv),
        trial_level_lme(data_uv, config, "intercept"),
        trial_level_lme(data_uv, config, "intercept_slope"),
    ]
