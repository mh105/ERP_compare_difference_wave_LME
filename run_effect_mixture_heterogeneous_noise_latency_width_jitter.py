from __future__ import annotations

import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from difference_wave_lme.config import SimulationConfig
from difference_wave_lme.metrics import summarize_by_rep, summarize_by_time
from difference_wave_lme.plotting import save_summary_plots
from difference_wave_lme.run_simulation import run_scenario, write_config


# Stress case: effect present, mixture of positive/no/reversed subject effects,
# heterogeneous subject noise, plus trial-level latency and width jitter.
SCENARIO_NAME = "effect_mixture_heterogeneous_noise_latency_width_jitter"

# Full proof-of-concept size for this single scenario.
N_REPS = 100
N_TIMES = 51
N_SUBJECTS = 50
TRIALS_B_RANGE = (60, 120)
TRIALS_A_RANGE = (30, 70)
SEED = 20260708

# Centered exGaussian latency jitter settings. The latency shift is sampled as
# Normal(0, sigma) + Exponential(tau) - tau, so the expected shift is 0 ms.
LATENCY_JITTER_SD_MS = 10.0
LATENCY_JITTER_EXGAUSS_TAU_MS = 90.0
WIDTH_JITTER_SD_MS = 10.0

OUTPUT_ROOT = Path("results")
OVERWRITE = False


def main() -> None:
    start_time = time.perf_counter()
    config = replace(
        SimulationConfig(),
        n_reps=N_REPS,
        n_times=N_TIMES,
        n_subjects=N_SUBJECTS,
        trials_per_condition_b_range=TRIALS_B_RANGE,
        trials_per_condition_a_range=TRIALS_A_RANGE,
        seed=SEED,
        latency_jitter_sd_ms=LATENCY_JITTER_SD_MS,
        latency_jitter_exgauss_tau_ms=LATENCY_JITTER_EXGAUSS_TAU_MS,
        width_jitter_sd_ms=WIDTH_JITTER_SD_MS,
        output_dir=OUTPUT_ROOT,
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_ROOT / f"{SCENARIO_NAME}_{timestamp}"

    write_config(run_dir, config, [SCENARIO_NAME], preset="single_scenario")
    long_results = run_scenario(config, SCENARIO_NAME, run_dir, overwrite=OVERWRITE)
    long_results.to_csv(run_dir / "all_long_results.csv", index=False)

    time_summary = summarize_by_time(long_results)
    rep_summary = summarize_by_rep(long_results, config)
    time_summary.to_csv(run_dir / "time_summary.csv", index=False)
    rep_summary.to_csv(run_dir / "rep_summary.csv", index=False)
    save_summary_plots(long_results, time_summary, config, run_dir / "summary_plots")

    elapsed_seconds = time.perf_counter() - start_time
    print(f"Finished {SCENARIO_NAME} run: {run_dir}")
    print(f"Elapsed time: {elapsed_seconds / 60:.2f} minutes")
    print("Key outputs:")
    print(f"  {run_dir / 'diagnostics'}")
    print(f"  {run_dir / 'time_summary.csv'}")
    print(f"  {run_dir / 'rep_summary.csv'}")


if __name__ == "__main__":
    main()
