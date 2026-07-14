# NeuralAnneal

**Autoregressive Transformer samplers for QUBO optimization: learned classical
baselines that quantum optimizers must beat.**

NeuralAnneal is a compact, reproducible implementation of variational neural
annealing (VNA) for MaxCut and cardinality-constrained portfolio selection. It
compares a decoder-only Transformer with honest classical references under a
shared budget: the number of QUBO energy evaluations. It contains no quantum
circuits and makes no quantum-advantage claim.

The project targets four questions from [SPEC.md](SPEC.md): VNA versus direct
REINFORCE, neural sampling versus tuned simulated annealing, scaling with
problem structure, and zero-shot solving with an instance-conditioned model.

## What is implemented

- Seeded weighted/unweighted ER and 3-regular MaxCut QUBOs.
- Seeded factor-model portfolio QUBOs with explicit cardinality penalties.
- Batched `x^T Q x`, exact bit-flip deltas, and symmetric local search.
- A causal Transformer with exact autoregressive log-probabilities.
- A conditional Transformer with cross-attention over scale-normalized Q row
  statistics for amortized solving.
- REINFORCE (`T=0`) and VNA (`E + T log q`) with a moving baseline, gradient
  clipping, and linear/geometric schedules.
- Multi-start greedy, vectorized simulated annealing, and exact enumeration for
  `n <= 24`.
- A common benchmark result schema with energy-evaluation and wall-clock
  accounting, optional exact references, and symmetric post-processing.
- CSV histories, JSON summaries, checkpoints, and figure generation.

## Install

Python 3.10+ is supported. A GPU is optional.

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows
python -m pip install -e ".[dev]"
```

On Linux/macOS, activate with `source .venv/bin/activate`. Install the PyTorch
wheel appropriate for the machine first when CUDA support is required.

## Quick start

Train per-instance VNA on a small MaxCut problem:

```bash
neural-anneal train --problem maxcut --n 20 --objective vna \
  --steps 500 --batch-size 128 --output results/maxcut-vna
```

Run the matched-budget comparison, with exact enumeration as a reference:

```bash
neural-anneal benchmark --problem maxcut --n 20 --seed 0 --exact \
  --checkpoint results/maxcut-vna/model.pt --budget 10000 \
  --output results/maxcut-vna/benchmark.json
```

For `n > 24`, `--exact` switches to a time-limited CP-SAT reference and needs
`python -m pip install -e ".[solver]"`. Timed-out incumbents are labelled
`best-known`.

Train across a family and evaluate zero-shot on a disjoint seed:

```bash
neural-anneal amortize --problem maxcut --n 20 --instances 2000 \
  --steps 2000 --batch-size 128 --output results/amortized-n20
```

For a fast smoke run, reduce `--steps`, `--batch-size`, and `--instances`.
Defaults reflect a useful local experiment, not the full multi-seed paper
protocol in the specification.

Generate every synthetic benchmark cell deterministically:

```bash
neural-anneal data --instances 50 --seed 0 --output data/generated
# or: make data
```

Run the resumable end-to-end pipeline (all experimental stages):

```bash
# fast smoke validation (n <= 20, 3 seeds per scaling cell, ~3 min on CPU)
neural-anneal pipeline --output results/cpu-pipeline --threads 4

# multi-seed sweep: 8 seeds per cell, n up to 32 with a CP-SAT reference
neural-anneal pipeline --output results/full-pipeline --profile full --threads 4
```

Progress is appended to `pipeline.log` in the output directory; rerunning the
same command skips completed stages and resumes incomplete scaling cells. The
`full` profile needs the CP-SAT extra (`pip install -e ".[solver]"`) for its
`n=32` reference solutions.

## Objective and sign conventions

For MaxCut, `x^T Q x = -cut(x)`, so lower energy means a larger cut. VNA
minimizes

```text
F_T(theta) = E_q[E(x)] - T H[q] = E_q[E(x) + T log q(x)]
```

The ancestral samples are discrete, so training uses the score-function
estimator. Exact trajectory log-probabilities make the entropy contribution
tractable. The conditional model encodes each Q row using its diagonal, signed
and absolute sums, mean, standard deviation, and nonzero degree, then exposes
those variable tokens to the causal decoder through cross-attention.

## Evaluation discipline

Training samples count as energy evaluations. Neural inference and SA proposals
each count once; greedy local search counts every candidate flip. Exact search
is a reference and is excluded from the budget race. Post-processing is applied
to every compared method. The CLI reports signed QUBO energy as the canonical
metric; for negative MaxCut objectives, the reported quality is
`energy / reference_energy`, equivalent to the cut approximation ratio.

For serious results, run at least 50 seeded instances per cell, bootstrap over
instances, sweep SA temperatures on a separate tuning split, and report both
amortized and total training cost for the conditional model. The included YAML
files under `experiments/` record starting configurations; they are deliberately
plain, keeping runs inspectable without a framework-specific launcher.

## Tests

```bash
pytest
```

The test suite checks QUBO algebra, flip deltas, causality, exact
log-probabilities, seeded generators, exact solutions, heuristic accounting,
and both training paths.

The pre-registered analysis and quantum-comparison guardrails live in
[`report/REPORT.md`](report/REPORT.md). The literature-context table transcribes
only what the primary sources state, in the sources' own metrics; no quantum
number is transposed into a column it does not belong to.

## Repository map

```text
src/neural_anneal/
  instances/        MaxCut and portfolio QUBOs
  models/           causal and instance-conditioned Transformers
  training/         REINFORCE, VNA, schedules, amortized training
  baselines/        greedy, SA, exact enumeration
  eval/             matched-budget protocol and plots
  cli.py            reproducible experiment entry points
experiments/        versioned experiment configurations
tests/              correctness and smoke tests
```

## Scope and scientific claims

This repository establishes a learned **classical** reference. It does not
claim to beat specialized MaxCut solvers, does not implement QAOA, and does not
label heuristic large-instance references as optima. The intended next step is
to plug published or hardware QAOA samples into the same explicit benchmark
schema, with comparability caveats kept visible.
