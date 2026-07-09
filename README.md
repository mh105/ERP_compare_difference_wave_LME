# Difference Wave vs Trial-Level LME Simulation

This project simulates a simple within-subject ERP experiment and compares pointwise condition tests:

1. Difference wave: average A and B trials within each subject, subtract B from A, then run a one-sample t-test across subjects at each time point.
2. Trial-level LME with random intercept: `V ~ condition + (1 | subject)`.
3. Trial-level LME with correlated random intercept and condition slope: `V ~ condition + (1 + condition | subject)`.

The goal is not to prove that one method is always better. Difference waves are a transparent subject-level paired contrast when the subject is the independent unit. Trial-level LME can model trial-level data and subject heterogeneity, but it depends on model specification, convergence, and large-sample Wald inference in `statsmodels`. Extra apparent power is only useful if null false-positive behavior is controlled.

## Setup

```bash
uv python install 3.12
uv sync --python 3.12 --managed-python
```

## Base-Case Sanity Check

Run the clean base case first:

```bash
uv run python run_base_case.py
```

This script uses the `effect_normal_constant_noise` scenario:

- A-B effect present
- normally distributed subject-level effect sizes
- constant subject noise
- no latency jitter
- no width jitter

The main knobs are at the top of [run_base_case.py](/Users/alexhe/Library/CloudStorage/Dropbox/Active_projects/Difference_wave_LME/run_base_case.py).

Run the mixture + heterogeneous noise + latency/width jitter case with:

```bash
uv run python run_effect_mixture_heterogeneous_noise_latency_width_jitter.py
```

That runner samples subject-specific imbalanced trial counts:

```text
B trials ~ Uniform integer [60, 120]
A trials ~ Uniform integer [30, 70]
```

For the general CLI-style runner:

```bash
uv run python -m difference_wave_lme.run_simulation --preset demo --n-reps 1 --n-times 11 --output-dir results/smoke
```

The CLI also accepts fixed or sampled condition counts:

```bash
uv run python -m difference_wave_lme.run_simulation --scenario effect_mixture_heterogeneous_noise_latency_width_jitter --trials-b-min 60 --trials-b-max 120 --trials-a-min 30 --trials-a-max 70
```

## Proof-of-Concept Run

This runs all seven planned scenarios with 100 Monte Carlo repetitions and 51 time points. It may take a while because it fits two mixed models per time point.

```bash
uv run python -m difference_wave_lme.run_simulation --preset poc --all-scenarios
```

Scenarios:

- `null_constant_noise`
- `effect_normal_constant_noise`
- `effect_mixture_constant_noise`
- `null_heterogeneous_noise`
- `effect_normal_heterogeneous_noise`
- `effect_mixture_heterogeneous_noise`
- `effect_mixture_heterogeneous_noise_latency_width_jitter`

The null scenarios have a zero population A-B waveform, while subject-specific A-B effects are still sampled around zero. That preserves the group null while testing how methods behave when subjects can differ idiosyncratically in condition effects.

The latency/width jitter scenario uses centered exGaussian latency jitter:

```text
latency_shift = Normal(0, 10 ms) + Exponential(mean=90 ms) - 90 ms
width_shift = Normal(0, 10 ms)
```

This keeps the expected latency shift at 0 ms while adding a right-skewed long tail. In jittered runs, the true A-B waveform used for bias/RMSE is the average jittered effect shape, not the original unjittered Gaussian.

The default simulated A-B effect amplitudes are now twice the original values:

```text
normal effect peak = 1.0 uV
mixture positive peak = 1.0 uV
mixture reversed peak = -0.6 uV
```

## Outputs

Each run directory contains:

- `config.json`: simulation configuration and selected scenarios.
- `*_long_results.csv`: compact per-repetition, per-time, per-method results.
- `all_long_results.csv`: combined compact results.
- `time_summary.csv`: pointwise estimates, bias/RMSE, significance rates, and LME failure rates.
- `rep_summary.csv`: per-repetition window and anywhere detection summaries.
- `diagnostics/`: single-repetition plots for each scenario.
- `summary_plots/`: Monte Carlo summary plots.

## Tests

```bash
uv run pytest
```

The tests are intentionally light: shape/null checks, method list checks, jittered-truth checks, and one tiny LME smoke test. Long Monte Carlo runs are simulation outputs, not unit tests.
