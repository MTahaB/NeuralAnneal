# NeuralAnneal: a learned classical baseline for QUBO optimization

## Abstract

Claims about quantum optimization need strong learned classical references.
NeuralAnneal implements a decoder-only autoregressive Transformer that samples
binary solutions to quadratic unconstrained binary optimization (QUBO)
problems. The model is trained either by direct expected-energy minimization or
by variational neural annealing (VNA), which adds an exactly computable entropy
term and lowers its temperature during training. A second, conditional model
encodes each QUBO and is trained across problem instances, testing whether the
cost of learning can be amortized. The benchmark compares these methods with
multi-start greedy search, tuned simulated annealing (SA), exact enumeration,
and CP-SAT under explicit energy-evaluation and wall-clock accounting. This
document defines the pre-registered analysis; numerical claims must only be
added after the full seeded sweep has been run.

## 1. Motivation and research questions

QAOA and quantum annealing target objective functions that can be expressed as

```text
E(x) = x^T Q x,    x in {0,1}^n.
```

If an AI system proposes a new quantum optimization routine, the relevant
question is not merely whether it improves on random search. It must be compared
against classical algorithms that also learn structure. NeuralAnneal provides
one such reference in the methodological lineage of variational neural
annealing.

The experiments ask: (1) how solution quality changes with compute; (2) whether
annealed free-energy training improves on `T=0` REINFORCE; (3) whether one
conditional model can solve unseen family members; and (4) where published
QAOA results sit relative to these classical results once differences in
instances and budget definitions are made explicit.

## 2. Problem families

For MaxCut, an edge `(i,j)` of weight `w` contributes
`-w(x_i + x_j - 2 x_i x_j)` to the minimization energy. Consequently,
`E(x) = -cut(x)`, and the ratio of two negative energies is the usual positive
cut approximation ratio. Experiments cover unweighted and uniformly weighted
Erdos-Renyi graphs and 3-regular graphs at `n in {20,40,60,100}`.

The portfolio objective is

```text
risk * x^T Sigma x - return_scale * mu^T x
    + lambda * (1^T x - k)^2.
```

Synthetic covariance matrices are positive semidefinite factor-model draws.
The QUBO implementation preserves the constant offset separately, and reports
both the realized objective and absolute cardinality violation. The synthetic
path is fully reproducible. A real-returns demonstration remains data-source
dependent and is intentionally not silently downloaded by the code.

## 3. Models and objectives

The per-instance sampler is a 2--6 layer causal Transformer with learned
positional embeddings. At position `i`, its input contains a beginning token
and only `x_<i`. The factorization

```text
q_theta(x) = product_i q_theta(x_i | x_<i)
```

therefore gives both independent ancestral samples and exact trajectory
log-probabilities.

Direct training minimizes `E_q[E(x)]` with a moving-average score-function
baseline. VNA instead minimizes

```text
F_T(theta) = E_q[E(x)] - T H[q_theta]
             = E_q[E(x) + T log q_theta(x)].
```

Temperature follows a declared linear or geometric schedule. The entropy term
encourages exploration early in training and disappears toward the end. Exact
autoregressive log-probabilities are the structural feature that makes this
term practical.

For amortized solving, every variable receives six normalized features from
its Q row: the diagonal, signed off-diagonal sum, absolute sum, mean, standard
deviation, and nonzero degree. These tokens are encoded and exposed to the
causal generator through cross-attention. Training draws instances from a
family and one trajectory per selected instance. Evaluation uses disjoint
seeds and never updates weights on the test instance.

## 4. Baselines and protocol

SA uses Metropolis single-bit proposals and a geometric temperature schedule.
Its start and end temperatures are selected on a separate tuning split with a
reported tuning cost. Greedy search uses random restarts and best-improvement
bit flips. Exact enumeration is used through `n=24`; CP-SAT supplies a reference
above that threshold. A timed-out CP-SAT incumbent is called “best-known,” never
“optimal.”

The primary budget is the number of energy evaluations. Every sampled training
trajectory, neural inference sample, and SA proposal counts once. Greedy search
counts every candidate flip. Exact/CP-SAT is reference-only. Wall-clock time is
secondary because neural batching and device choice make raw timing
hardware-dependent. The same greedy bit-flip post-processing is applied to all
compared methods, and its evaluations are added to the reported total.

Each final cell should contain at least 50 independently seeded instances. The
analysis reports the mean and percentile bootstrap 95% interval across
instances. Hyperparameter selection and final evaluation seeds must not overlap.
For amortization, two x-axes are required: inference-only evaluations and total
training-plus-inference evaluations divided by the number of solved instances.

## 5. Planned figures and decision rules

1. Training energy versus evaluations for REINFORCE and several VNA start
   temperatures.
2. Approximation ratio versus energy evaluations on ER MaxCut at `n=60`.
3. Ratio versus `n` at a fixed budget.
4. Zero-shot quality versus the number of training instances.
5. Best-of-K sample efficiency curves.
6. Portfolio objective and violation rate versus budget.
7. A literature-only quantum-context table.

The VNA mechanism is supported if its seeded confidence interval improves over
REINFORCE across more than one family/size, not merely a chosen run. The
amortization claim is supported only if it remains competitive once training
cost is shared over a stated number of downstream instances. Cells in which SA
wins remain in every aggregate plot.

## 6. Quantum-context table protocol

The final table must be populated from the primary papers, with graph family,
size, circuit depth, optimizer, simulator/hardware status, and the paper's exact
definition of approximation ratio recorded alongside each number. Zhou et al.
(2020) is the anchor for parameter patterns and performance on MaxCut. Hardware
demonstrations belong in separate rows because shot noise, device topology, and
post-selection can make their budgets incomparable with noiseless numerical
studies. NeuralAnneal results must not be placed in the same column without a
footnote explaining that an energy evaluation is not a quantum circuit shot.

| Source | Family / n | Execution | Budget reported by source | Reported performance | Comparability note |
|---|---|---|---|---|---|
| Farhi, Goldstone, Gutmann (2014), arXiv:1411.4028 | Unweighted 3-regular MaxCut, worst case | Theory | QAOA depth `p=1` | Guarantee `r >= 0.6924` | Worst-case bound, not an empirical mean |
| Zhou et al. (2020), PRX 10, 021067 | u3R/w3R MaxCut, `8 <= n <= 22` | Numerical, noiseless | Depth `p <= 20`, FOURIER parameter heuristic | Mean fractional error `1-r` decays `~exp(-p/p0)` on u3R, stretched-exponentially on w3R (their Fig. 4) | `r = F_p/C_max` is an expectation over measurement outcomes, not a best-of-K sampled ratio; no shot budget applies |
| Harrigan et al. (2021), Nat. Phys. 17, 332 | Random 3-regular MaxCut, `n = 4-22`, compiled | Hardware (Sycamore, 53 qubits) | `p = 1-3`; expectations from up to 50,000 circuit repetitions | `<C>/C_min` degrades toward random guessing as `n` grows; exceeds random guessing up to `n ~= 17` at `p = 3` (their Fig. 4) | Hardware noise and swap-network compilation overhead; evaluated at theoretically optimal parameters |
| NeuralAnneal VNA | Generated ER MaxCut cells | Classical CPU | Energy evaluations, training recorded separately | Best-sampled ratio; see `F3_scaling_summary.csv` | Different instance family (ER, not 3-regular); an energy evaluation is not a circuit shot; best-of-batch metric, not an expectation |
| Tuned SA | Same generated cells | Classical CPU | Energy evaluations | Best-sampled ratio; see `F3_scaling_summary.csv` | Tuning cost reported separately |

The literature rows transcribe only what the primary sources state, in the
sources' own metrics; no number is transposed into a column it does not belong
to. The classical rows use a different instance family and a different metric,
which is why they are reported side by side rather than in a shared column.

## 7. Reproducibility and limitations

All synthetic generators, model initialization, ancestral sampling, SA, and
bootstrap resampling accept seeds. YAML files record reference configurations;
CSV and JSON outputs preserve raw trajectories and benchmark summaries. Tests
cover algebraic equivalence, causal masking, budget accounting, exact solving,
and both training regimes.

The implementation is a bounded baseline, not a claim against specialized
MaxCut heuristics. CP-SAT coefficient scaling can slightly perturb floating
objectives, so returned assignments are rescored against the original Q. The
conditional encoder uses row statistics rather than a permutation-equivariant
graph network; variable order may therefore matter. Finally, energy-evaluation
counts expose algorithmic work but not all compute: Transformer forward passes
are much more expensive than scalar SA updates, which is why wall-clock results
must remain visible.

## References

- Hibat-Allah, Ganahl, Hayward, Melko, and Carrasquilla. *Variational neural
  annealing*. Nature Machine Intelligence, 2021.
- Wu, Wang, and Zhang. *Solving statistical mechanics using variational
  autoregressive networks*. Physical Review Letters, 2019.
- Zhou, Wang, Choi, Pichler, and Lukin. *Quantum approximate optimization
  algorithm: performance, mechanism, and implementation on near-term devices*.
  Physical Review X, 2020.
- Lucas. *Ising formulations of many NP problems*. Frontiers in Physics, 2014.
