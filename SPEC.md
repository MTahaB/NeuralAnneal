# NeuralAnneal — SPEC.md

**Autoregressive Transformer samplers for QUBO optimization: building the learned classical baselines that quantum optimizers must beat.**

**Positioning.** A recurring question in quantum optimization — *is a proposed quantum (or AI-discovered) optimization routine actually better than classical methods, or classical in disguise?* — can only be answered against strong classical references. This project builds one: a neural sampler for QUBO problems in the spirit of variational neural annealing (Hibat-Allah et al., Nat. Mach. Intell. 2021), evaluated with the rigor of a production ML benchmark. No quantum circuits are implemented; quantum optimization (QAOA and quantum annealing) is engaged at the level of problem formulation, published results, and framing.

---

## 1. Problem statement

Combinatorial optimization problems can be written as QUBO / Ising energy minimization:

E(x) = xᵀQx,  x ∈ {0,1}ⁿ

This is the exact problem class targeted by QAOA and quantum annealers. Classically, an **autoregressive generative model** q_θ(x) = ∏ᵢ q_θ(xᵢ | x₍<ᵢ₎) can be trained to place probability mass on low-energy configurations. With a temperature-annealed variational free energy objective, this is *variational neural annealing* (VNA): the model is trained to track the Boltzmann distribution as T → 0.

**Core hypothesis.** A small decoder-only Transformer trained with annealed variational free energy finds better solutions than simulated annealing at matched sample budgets on structured QUBO families — and the gap grows with problem structure (e.g., correlated portfolio instances vs. random MaxCut).

**Research questions.**

- RQ1: Solution quality vs. compute — how does the Transformer sampler compare to tuned simulated annealing (SA) and exact solutions at matched budgets, across n ∈ {20, …, 100}?
- RQ2: Does annealing the temperature (VNA) beat direct expected-energy minimization (REINFORCE at T=0)? Ablate.
- RQ3: **Amortization** — can one model, conditioned on instance features, generalize to unseen instances of a family (zero-shot solving), rather than being retrained per instance? This is the novel-ish ML contribution beyond the VNA paper.
- RQ4 (framing, no experiments): where do published QAOA results on the same benchmark families sit relative to these classical numbers? Literature comparison table only.

---

## 2. Scope

**In scope (MVP):**
- MaxCut on random graphs (unweighted + weighted ER, 3-regular) — the canonical QAOA benchmark family
- Portfolio selection QUBO (mean-variance with cardinality penalty) — the finance application
- Per-instance training (VNA replication) AND amortized conditional model (the contribution)
- Baselines: tuned SA, greedy, exact (OR-Tools / brute force where feasible), Gurobi/OR-Tools heuristic at time budget
- Pure PyTorch. No Qiskit anywhere in the codebase.

**Out of scope:**
- Any quantum simulation or hardware
- Problem sizes beyond n = 100
- Claims of beating state-of-the-art specialized MaxCut heuristics — the comparison set is honest but bounded (SA, greedy, exact, one industrial solver)

---

## 3. Repository structure

```
neural-anneal/
├── README.md                  # headline figures + "why this matters for quantum" framing
├── SPEC.md
├── pyproject.toml             # torch, networkx, ortools, numpy, pandas, matplotlib, hydra
├── src/
│   ├── instances/
│   │   ├── maxcut.py          # ER + regular generators → QUBO matrices, seeded
│   │   └── portfolio.py       # factor-model (μ, Σ) → QUBO; one real-returns dataset
│   ├── energy.py              # batched QUBO energy, GPU-friendly (B × n) @ Q
│   ├── models/
│   │   ├── transformer.py     # decoder-only, ~2–6 layers, learned positional emb.
│   │   └── conditioning.py    # instance encoder for amortized model (RQ3):
│   │                          #   per-variable features from Q (row stats) + cross-attn
│   ├── training/
│   │   ├── reinforce.py       # E_q[E(x)] minimization, moving-average baseline
│   │   ├── vna.py             # variational free energy F_T = E_q[E] − T·H[q],
│   │   │                      #   with exact per-sample log-probs (autoregressive)
│   │   └── schedules.py       # temperature schedules (linear, geometric)
│   ├── baselines/
│   │   ├── sa.py              # simulated annealing, budget-matched, tuned via small sweep
│   │   ├── greedy.py
│   │   └── exact.py           # brute force n ≤ 24; OR-Tools CP-SAT above
│   └── eval/
│       ├── protocol.py        # matched-budget harness (Section 6)
│       └── plots.py
├── experiments/               # hydra configs, one per figure
├── results/                   # committed figures + csv
└── report/                    # 4–6 page technical report
```

---

## 4. Method details

**Model.** Decoder-only Transformer over binary tokens, 2–6 layers, d_model 64–128. Sampling order: natural index (ablation: BFS order on the graph). Exact log-likelihoods come free from autoregression — this is what makes the variational entropy term H[q] tractable, and it is the key structural advantage over energy-based alternatives (state this in the report).

**Objectives.**
1. **REINFORCE / T=0:** minimize E_{x~q}[E(x)] with score-function gradients + moving-average baseline. Simple, the ablation reference.
2. **VNA:** minimize F_T(θ) = E_{x~q}[E(x)] − T·H[q_θ], annealing T from T₀ to ~0 over training. Entropy computed exactly from log-probs. Expected to escape local minima that trap REINFORCE — this reproduces the core claim of the VNA paper on your benchmarks.

**Amortized model (RQ3, the contribution).** Condition generation on the instance: encode Q into per-variable feature vectors (degree, row sums, local field, weight stats) consumed via cross-attention; train across ~2k instances of a family; evaluate zero-shot on held-out instances (sample K solutions, keep best). Compare against per-instance VNA at equal *total* compute — amortization only wins if training cost is shared across many instances; make that accounting explicit.

**Post-processing (all methods, symmetrically):** single-pass greedy bit-flip local search on sampled solutions. Applied to neural AND SA samples so no method gets a hidden advantage.

---

## 5. Instances

**MaxCut.** n ∈ {20, 40, 60, 100}; ER(p=0.5) and 3-regular; unweighted + U(0,1) weights. Exact optimum via brute force for n ≤ 24, CP-SAT with generous time limit as reference above (labelled "best known", not "optimal").

**Portfolio QUBO.** min q·xᵀΣx − μᵀx + λ(1ᵀx − k)²; synthetic factor-model instances n ∈ {20, 50}, k = n/4; one real dataset (daily returns, ~50 liquid US large caps) for a single demo figure. λ swept so constraint violations are rare, violations reported.

All generation seeded; `make data` regenerates everything.

---

## 6. Evaluation protocol

Matched-budget comparison. Budget unit: **number of energy evaluations** (primary, hardware-independent) + wall-clock (secondary, reported).

| Method | Budget accounting |
|---|---|
| Greedy (multi-start) | energy evals during local search |
| SA (tuned) | sweeps × n evals |
| Exact / CP-SAT | reference only, excluded from budget race |
| Transformer, REINFORCE | training evals + sampling evals |
| Transformer, VNA | idem |
| Amortized model, zero-shot | sampling evals only (training amortized; both accountings shown) |

**Metrics.**
- Approximation ratio to optimum / best-known (mean ± bootstrap 95% CI over ≥ 50 instances per cell)
- Best-of-K solution quality vs. K (sample efficiency curves)
- Time/evals to reach 0.99 × best-known
- For portfolio: realized objective + constraint-violation rate

**Honesty rules.** SA gets a real tuning budget (grid over schedules), not a strawman. Every plot shows classical and neural methods on the same axes. Negative results (cells where SA wins) reported without spin.

**Quantum comparison table (RQ4, literature only).** One table in the report: published QAOA approximation ratios on comparable MaxCut families (Zhou et al. 2020, hardware demos) next to this project's classical numbers, with caveats on comparability. Purpose: demonstrate fluency in the quantum benchmarking conversation without pretending to run quantum experiments.

---

## 7. Figures

1. **F1:** Training curves — energy vs. steps, REINFORCE vs. VNA at several T₀ (reproduces the VNA mechanism)
2. **F2 (headline):** Approximation ratio vs. energy-evaluation budget — SA vs. VNA vs. amortized, MaxCut ER n=60
3. **F3:** Scaling — ratio vs. n at fixed budget, all methods
4. **F4:** Amortization — zero-shot quality vs. number of training instances (does the conditional model actually learn the family?)
5. **F5:** Best-of-K curves — neural sampler vs. SA samples
6. **F6:** Portfolio — objective vs. budget on real-returns instance + violation rates
7. **F7:** The quantum-context table (rendered as a figure/table in report and README)

---

## 8. Milestones (≈ 3 weeks)

**W1 — Core loop.** QUBO/Ising formalism (1 day: it's just a quadratic form over bits); instance generators; batched energy; Transformer + REINFORCE working on MaxCut n=20; SA + greedy + exact baselines. *Gate: REINFORCE reaches ≥ 0.95 ratio on n=20 ER.*
**W2 — VNA + benchmark.** Free-energy objective + temperature schedules; tuning sweep for SA; full protocol on MaxCut; F1, F2, F3, F5. *Gate: VNA ≥ REINFORCE everywhere, competitive with tuned SA somewhere (and honestly reported where not).*
**W3 — Amortization + finance + ship.** Conditional model + F4; portfolio QUBO + F6; quantum-context table F7; README with figures; 4–6 page report. Ship.

---

## 9. Stretch goals

- Sampling-order ablation (graph-aware orders)
- n = 200 run on one family (pure scaling curiosity)
- A short "bridge" section in the report sketching how this exact harness would slot in QAOA samples as just another row of the budget table — the natural next step for the benchmark

## 10. Key references

- Hibat-Allah, Ganahl, Hayward, Melko, Carrasquilla — *Variational neural annealing* (Nat. Mach. Intell., 2021) — the anchor; replicate its mechanism, extend with amortization
- Wu, Wang, Zhang — solving statistical mechanics with autoregressive networks (PRL 2019) — variational free energy with exact autoregressive entropy
- Hibat-Allah et al. — recurrent neural network wave functions (the RNN sampler lineage)
- Bello et al. / Kool et al. — neural combinatorial optimization with RL (the amortized-solver lineage; position RQ3 against it)
- Zhou, Wang, Choi, Pichler, Lukin (2020) — QAOA performance and parameter patterns (source for the quantum-context table)
- Lucas (2014) — *Ising formulations of many NP problems* (the QUBO dictionary; also covers portfolio-style constraints)
