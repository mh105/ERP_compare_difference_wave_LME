from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import Path

from difference_wave_lme.config import SimulationConfig
from difference_wave_lme.metrics import summarize_by_rep, summarize_by_time
from difference_wave_lme.plotting import save_summary_plots
from difference_wave_lme.run_simulation import run_scenario, write_config


# Clean base case: effect present, normal subject effect heterogeneity,
# constant subject noise, no latency/width jitter.
SCENARIO_NAME = "effect_normal_constant_noise"

# Keep this small for the first sanity check. Increase to 100 when you are
# ready for the proof-of-concept base-case run.
N_REPS = 10
N_TIMES = 21
N_SUBJECTS = 50
TRIALS_PER_CONDITION = 100
SEED = 20260708

OUTPUT_ROOT = Path("results")
OVERWRITE = False


def main() -> None:
    config = replace(
        SimulationConfig(),
        n_reps=N_REPS,
        n_times=N_TIMES,
        n_subjects=N_SUBJECTS,
        trials_per_condition=TRIALS_PER_CONDITION,
        seed=SEED,
        output_dir=OUTPUT_ROOT,
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_ROOT / f"base_case_{timestamp}"

    write_config(run_dir, config, [SCENARIO_NAME], preset="base_case")
    long_results = run_scenario(config, SCENARIO_NAME, run_dir, overwrite=OVERWRITE)
    long_results.to_csv(run_dir / "all_long_results.csv", index=False)

    time_summary = summarize_by_time(long_results)
    rep_summary = summarize_by_rep(long_results, config)
    time_summary.to_csv(run_dir / "time_summary.csv", index=False)
    rep_summary.to_csv(run_dir / "rep_summary.csv", index=False)
    save_summary_plots(long_results, time_summary, config, run_dir / "summary_plots")

    print(f"Finished base-case run: {run_dir}")
    print("Key outputs:")
    print(f"  {run_dir / 'diagnostics'}")
    print(f"  {run_dir / 'time_summary.csv'}")
    print(f"  {run_dir / 'rep_summary.csv'}")


if __name__ == "__main__":
    main()
