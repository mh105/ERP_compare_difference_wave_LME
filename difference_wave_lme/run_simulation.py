from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from difference_wave_lme.config import (
    SCENARIOS,
    SimulationConfig,
    config_for_scenario,
    config_for_preset,
    selected_scenarios,
)
from difference_wave_lme.methods import run_methods
from difference_wave_lme.metrics import results_to_frame, summarize_by_rep, summarize_by_time
from difference_wave_lme.plotting import save_diagnostic_plots, save_summary_plots
from difference_wave_lme.simulate import simulate_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate ERP difference-wave and trial-level LME analyses."
    )
    parser.add_argument("--preset", choices=["demo", "poc"], default="demo")
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), action="append")
    parser.add_argument("--all-scenarios", action="store_true")
    parser.add_argument("--n-reps", type=int)
    parser.add_argument("--n-times", type=int)
    parser.add_argument("--n-subjects", type=int)
    parser.add_argument("--trials-per-condition", type=int)
    parser.add_argument("--trials-b", type=int)
    parser.add_argument("--trials-a", type=int)
    parser.add_argument("--trials-b-min", type=int)
    parser.add_argument("--trials-b-max", type=int)
    parser.add_argument("--trials-a-min", type=int)
    parser.add_argument("--trials-a-max", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> SimulationConfig:
    config = config_for_preset(args.preset)
    updates = {}
    arg_to_field = {
        "n_reps": "n_reps",
        "n_times": "n_times",
        "n_subjects": "n_subjects",
        "trials_per_condition": "trials_per_condition",
        "trials_b": "trials_per_condition_b",
        "trials_a": "trials_per_condition_a",
        "seed": "seed",
        "output_dir": "output_dir",
    }
    for arg_name, field in arg_to_field.items():
        value = getattr(args, arg_name)
        if value is not None:
            updates[field] = value
    if args.trials_b_min is not None or args.trials_b_max is not None:
        if args.trials_b_min is None or args.trials_b_max is None:
            raise ValueError("Specify both --trials-b-min and --trials-b-max.")
        updates["trials_per_condition_b_range"] = (
            args.trials_b_min,
            args.trials_b_max,
        )
    if args.trials_a_min is not None or args.trials_a_max is not None:
        if args.trials_a_min is None or args.trials_a_max is None:
            raise ValueError("Specify both --trials-a-min and --trials-a-max.")
        updates["trials_per_condition_a_range"] = (
            args.trials_a_min,
            args.trials_a_max,
        )
    return replace(config, **updates)


def make_run_dir(config: SimulationConfig, preset: str, explicit_output_dir: Path | None) -> Path:
    if explicit_output_dir is not None:
        return explicit_output_dir
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return config.output_dir / f"{preset}_{timestamp}"


def run_scenario(
    config: SimulationConfig,
    scenario_name: str,
    run_dir: Path,
    overwrite: bool,
    flat_diagnostics: bool = True,
) -> pd.DataFrame:
    scenario = SCENARIOS[scenario_name]
    scenario_config = config_for_scenario(config, scenario)
    cache_path = run_dir / f"{scenario.name}_long_results.csv"
    if cache_path.exists() and not overwrite:
        print(f"Loading cached results for {scenario.name}: {cache_path}")
        return pd.read_csv(cache_path)

    scenario_seed_offset = int.from_bytes(
        hashlib.blake2b(scenario.name.encode(), digest_size=4).digest(), "little"
    )
    rng = np.random.default_rng(config.seed + scenario_seed_offset)
    scenario_frames: list[pd.DataFrame] = []
    diagnostic_dir = (
        run_dir / "diagnostics"
        if flat_diagnostics
        else run_dir / "diagnostics" / scenario.name
    )
    for rep_idx in range(scenario_config.n_reps):
        dataset = simulate_dataset(scenario_config, scenario, rng)
        method_results = run_methods(dataset.data_uv, scenario_config)
        if rep_idx == 0:
            save_diagnostic_plots(dataset, method_results, scenario_config, diagnostic_dir)
            np.savez_compressed(
                diagnostic_dir / "representative_dataset.npz",
                data_uv=dataset.data_uv,
                time_ms=dataset.time_ms,
                common_waveform_uv=dataset.common_waveform_uv,
                population_effect_waveform_uv=dataset.population_effect_waveform_uv,
                sample_effect_waveform_uv=dataset.sample_effect_waveform_uv,
                subject_effect_peaks_uv=dataset.subject_effect_peaks_uv,
                subject_noise_sd_uv=dataset.subject_noise_sd_uv,
                subject_offsets_uv=dataset.subject_offsets_uv,
                condition_trial_counts=dataset.condition_trial_counts,
            )
        scenario_frames.append(
            results_to_frame(scenario, rep_idx, dataset, method_results, scenario_config)
        )
        print(
            f"{scenario.name}: completed rep {rep_idx + 1}/{scenario_config.n_reps}",
            flush=True,
        )
    scenario_results = pd.concat(scenario_frames, ignore_index=True)
    scenario_results.to_csv(cache_path, index=False)
    return scenario_results


def write_config(run_dir: Path, config: SimulationConfig, scenario_names: list[str], preset: str) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "preset": preset,
        "scenarios": scenario_names,
        "scenario_overrides": {
            name: {
                "latency_jitter_sd_ms": SCENARIOS[name].latency_jitter_sd_ms,
                "latency_jitter_exgauss_tau_ms": SCENARIOS[
                    name
                ].latency_jitter_exgauss_tau_ms,
                "width_jitter_sd_ms": SCENARIOS[name].width_jitter_sd_ms,
            }
            for name in scenario_names
        },
        "config": config.to_json_dict(),
    }
    with (run_dir / "config.json").open("w") as f:
        json.dump(payload, f, indent=2)


def run_from_args(args: argparse.Namespace) -> Path:
    config = config_from_args(args)
    scenarios = selected_scenarios(args.scenario, args.all_scenarios)
    scenario_names = [scenario.name for scenario in scenarios]
    run_dir = make_run_dir(config, args.preset, args.output_dir)
    write_config(run_dir, config, scenario_names, args.preset)

    all_results = [
        run_scenario(
            config,
            scenario_name,
            run_dir,
            args.overwrite,
            flat_diagnostics=len(scenario_names) == 1,
        )
        for scenario_name in scenario_names
    ]
    long_results = pd.concat(all_results, ignore_index=True)
    long_results.to_csv(run_dir / "all_long_results.csv", index=False)

    time_summary = summarize_by_time(long_results)
    rep_summary = summarize_by_rep(long_results, config)
    time_summary.to_csv(run_dir / "time_summary.csv", index=False)
    rep_summary.to_csv(run_dir / "rep_summary.csv", index=False)
    save_summary_plots(long_results, time_summary, config, run_dir / "summary_plots")
    return run_dir


def main() -> None:
    args = parse_args()
    run_dir = run_from_args(args)
    print(f"Finished simulation run: {run_dir}")


if __name__ == "__main__":
    main()
