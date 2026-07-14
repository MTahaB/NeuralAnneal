"""Resumable end-to-end experiment pipeline for CPU-scale validation runs."""

from __future__ import annotations

import csv
import json
import os
import random
import warnings
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from neural_anneal.baselines.exact import solve_exact, solve_reference
from neural_anneal.baselines.sa import simulated_annealing_samples
from neural_anneal.energy import qubo_energy
from neural_anneal.eval.plots import plot_budget_curve, plot_training_histories
from neural_anneal.eval.protocol import benchmark_instance, bootstrap_mean_ci
from neural_anneal.instances.maxcut import generate_maxcut
from neural_anneal.instances.portfolio import generate_portfolio
from neural_anneal.models.conditioning import ConditionalTransformer
from neural_anneal.models.transformer import AutoregressiveTransformer
from neural_anneal.training.amortized import train_amortized
from neural_anneal.training.reinforce import TrainHistory, train_reinforce
from neural_anneal.training.vna import train_vna


CPU_PROFILE = {
    "model": {"d_model": 32, "n_heads": 4, "n_layers": 2},
    "scaling_model": {"d_model": 32, "n_heads": 4, "n_layers": 1},
    "main_n": 16,
    "steps": 120,
    "batch_size": 32,
    "budgets": [64, 256, 1024, 4096],
    "scaling_sizes": [12, 16, 20],
    "scaling_seeds": 3,
    "scaling_steps": 80,
    "scaling_budget": 2048,
    "amortized_n": 12,
    "amortized_counts": [8, 32, 96],
    "amortized_steps": [60, 100, 140],
    "amortized_budget": 512,
    "held_out_instances": 3,
    "best_of_k": [32, 64, 128, 256, 512, 1024],
    "portfolio_n": 16,
    "solver_time_limit": 30.0,
}

FULL_PROFILE = {
    "model": {"d_model": 64, "n_heads": 4, "n_layers": 2},
    "scaling_model": {"d_model": 48, "n_heads": 4, "n_layers": 2},
    "main_n": 20,
    "steps": 400,
    "batch_size": 64,
    "budgets": [64, 256, 1024, 4096, 16384],
    "scaling_sizes": [16, 20, 24, 32],
    "scaling_seeds": 8,
    "scaling_steps": 150,
    "scaling_budget": 4096,
    "amortized_n": 20,
    "amortized_counts": [16, 64, 256],
    "amortized_steps": [200, 400, 800],
    "amortized_budget": 1024,
    "held_out_instances": 10,
    "best_of_k": [32, 64, 128, 256, 512, 1024, 2048, 4096],
    "portfolio_n": 24,
    "solver_time_limit": 60.0,
}

PROFILES = {"cpu": CPU_PROFILE, "full": FULL_PROFILE}


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    columns = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _history_csv(path: Path, history: TrainHistory) -> None:
    payload = asdict(history)
    _write_csv(path, [dict(zip(payload, row)) for row in zip(*payload.values())])


def _save_model(path: Path, model: torch.nn.Module, kind: str, config: dict[str, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "kind": kind, **config}, path)


def _load_model(path: Path, device: torch.device) -> torch.nn.Module:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    cls = ConditionalTransformer if checkpoint["kind"] == "conditional" else AutoregressiveTransformer
    model = cls(
        checkpoint["n"],
        d_model=checkpoint["d_model"],
        n_heads=checkpoint["n_heads"],
        n_layers=checkpoint["n_layers"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def _line_plot(
    rows: list[dict[str, Any]],
    output: Path,
    *,
    x: str,
    y: str,
    group: str,
    xlabel: str,
    ylabel: str,
    title: str,
    log_x: bool = False,
) -> None:
    fig, axis = plt.subplots(figsize=(7.0, 4.2))
    groups = sorted({str(row[group]) for row in rows})
    for label in groups:
        selected = sorted((row for row in rows if str(row[group]) == label), key=lambda row: row[x])
        axis.plot([row[x] for row in selected], [row[y] for row in selected], marker="o", label=label)
    if log_x:
        axis.set_xscale("log")
    axis.set(xlabel=xlabel, ylabel=ylabel, title=title)
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


class Pipeline:
    def __init__(
        self, output: Path, *, seed: int, threads: int, resume: bool = True, profile: str = "cpu"
    ) -> None:
        self.output = output.resolve()
        self.seed = seed
        self.resume = resume
        self.device = torch.device("cpu")
        self.profile = profile
        self.config = PROFILES[profile]
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / "figures").mkdir(exist_ok=True)
        (self.output / "tables").mkdir(exist_ok=True)
        (self.output / "checkpoints").mkdir(exist_ok=True)
        torch.set_num_threads(max(1, threads))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        warnings.filterwarnings("ignore", message="enable_nested_tensor is True.*")
        self.manifest_path = self.output / "manifest.json"
        self.manifest = self._read_json(self.manifest_path, {"stages": {}})
        self.manifest.update(
            {
                "profile": profile,
                "seed": seed,
                "threads": torch.get_num_threads(),
                "config": self.config,
                "started_at": self.manifest.get("started_at", self._timestamp()),
            }
        )
        self._save_manifest()

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _read_json(path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        return json.loads(path.read_text(encoding="utf-8"))

    def _save_manifest(self) -> None:
        self.manifest_path.write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")

    def log(self, message: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        with (self.output / "pipeline.log").open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def stage(self, name: str, function: Callable[[], None]) -> None:
        state = self.manifest["stages"].get(name, {})
        if self.resume and state.get("status") == "complete":
            self.log(f"SKIP {name} (already complete)")
            return
        self.log(f"START {name}")
        started = perf_counter()
        self.manifest["stages"][name] = {"status": "running", "started_at": self._timestamp()}
        self._save_manifest()
        try:
            function()
        except Exception as error:
            self.manifest["stages"][name] = {
                "status": "failed",
                "error": repr(error),
                "failed_at": self._timestamp(),
            }
            self._save_manifest()
            self.log(f"FAILED {name}: {error!r}")
            raise
        elapsed = perf_counter() - started
        self.manifest["stages"][name] = {
            "status": "complete",
            "completed_at": self._timestamp(),
            "wall_seconds": elapsed,
        }
        self._save_manifest()
        self.log(f"DONE {name} ({elapsed:.1f}s)")

    def model(self, n: int, *, conditional: bool = False) -> torch.nn.Module:
        cls = ConditionalTransformer if conditional else AutoregressiveTransformer
        return cls(n, **self.config["model"]).to(self.device)

    def generate_data(self) -> None:
        data_dir = self.output / "data"
        data_dir.mkdir(exist_ok=True)
        for n in self.config["scaling_sizes"]:
            qubos = torch.stack([generate_maxcut(n, seed=self.seed + i).q for i in range(3)])
            torch.save(qubos, data_dir / f"maxcut_er_n{n}.pt")
        portfolios = [generate_portfolio(self.config["portfolio_n"], seed=self.seed + i) for i in range(3)]
        torch.save(
            {
                "q": torch.stack([item.q for item in portfolios]),
                "mean": torch.stack([item.mean for item in portfolios]),
                "covariance": torch.stack([item.covariance for item in portfolios]),
            },
            data_dir / f"portfolio_n{self.config['portfolio_n']}.pt",
        )

    def train_ablation(self) -> None:
        n = self.config["main_n"]
        instance = generate_maxcut(n, seed=self.seed)
        histories: dict[str, TrainHistory] = {}
        for offset, objective in enumerate(("reinforce", "vna")):
            checkpoint = self.output / "checkpoints" / f"main_{objective}.pt"
            history_path = self.output / "tables" / f"main_{objective}_history.csv"
            _seed(self.seed + offset)
            model = self.model(n)
            if objective == "reinforce":
                history = train_reinforce(
                    model,
                    instance.q,
                    steps=self.config["steps"],
                    batch_size=self.config["batch_size"],
                )
            else:
                history = train_vna(
                    model,
                    instance.q,
                    steps=self.config["steps"],
                    batch_size=self.config["batch_size"],
                )
            _save_model(checkpoint, model, "autoregressive", {"n": n, **self.config["model"]})
            _history_csv(history_path, history)
            histories[objective.upper()] = history
            self.log(f"  {objective}: best energy {history.best_energy[-1]:.3f}")
        plot_training_histories(
            histories,
            self.output / "figures" / "F1_training_ablation.png",
            title=f"REINFORCE vs VNA, MaxCut ER n={n}",
        )

    def budget_benchmark(self) -> None:
        n = self.config["main_n"]
        q = generate_maxcut(n, seed=self.seed).q
        reference = solve_exact(q).energy
        model = _load_model(self.output / "checkpoints" / "main_vna.pt", self.device)
        training_evaluations = self.config["steps"] * self.config["batch_size"]
        rows: list[dict[str, Any]] = []
        for budget in self.config["budgets"]:
            results = benchmark_instance(
                q,
                model=model,
                budget=budget,
                reference_energy=reference,
                seed=self.seed,
            )
            for result in results:
                row = result.as_dict()
                row.pop("bits")
                row["requested_budget"] = budget
                row["reference_energy"] = reference
                row["training_evaluations"] = training_evaluations if result.method == "neural" else 0
                row["total_evaluations"] = row["energy_evaluations"] + row["training_evaluations"]
                rows.append(row)
            self.log(f"  budget {budget} complete")
        _write_csv(self.output / "tables" / "F2_budget.csv", rows)
        plot_budget_curve(rows, self.output / "figures" / "F2_budget.png")

    def scaling(self) -> None:
        rows: list[dict[str, Any]] = []
        model_config = self.config["scaling_model"]
        for n in self.config["scaling_sizes"]:
            for seed_index in range(self.config["scaling_seeds"]):
                seed = self.seed + 100 * n + seed_index
                cell_path = self.output / "checkpoints" / f"scaling_n{n}_s{seed_index}.pt"
                metrics_path = self.output / "tables" / f"scaling_n{n}_s{seed_index}.json"
                if self.resume and metrics_path.exists() and cell_path.exists():
                    cell_rows = self._read_json(metrics_path, [])
                    rows.extend(cell_rows)
                    self.log(f"  scaling n={n} seed={seed_index} resumed")
                    continue
                _seed(seed)
                q = generate_maxcut(n, seed=seed).q
                solved = solve_reference(
                    q, time_limit=self.config["solver_time_limit"], seed=seed
                )
                reference = solved.energy
                model = AutoregressiveTransformer(n, **model_config).to(self.device)
                history = train_vna(
                    model,
                    q,
                    steps=self.config["scaling_steps"],
                    batch_size=self.config["batch_size"],
                )
                results = benchmark_instance(
                    q,
                    model=model,
                    budget=self.config["scaling_budget"],
                    reference_energy=reference,
                    seed=seed,
                )
                cell_rows = []
                for result in results:
                    cell_rows.append(
                        {
                            "n": n,
                            "seed": seed_index,
                            "method": result.method,
                            "quality": result.quality,
                            "energy": result.energy,
                            "reference_energy": reference,
                            "reference_status": solved.status,
                            "inference_evaluations": result.energy_evaluations,
                            "training_evaluations": (
                                history.energy_evaluations[-1] if result.method == "neural" else 0
                            ),
                        }
                    )
                _save_model(cell_path, model, "autoregressive", {"n": n, **model_config})
                metrics_path.write_text(json.dumps(cell_rows, indent=2), encoding="utf-8")
                rows.extend(cell_rows)
                self.log(f"  scaling n={n} seed={seed_index} complete")
        _write_csv(self.output / "tables" / "F3_scaling_raw.csv", rows)
        summary = []
        for n in self.config["scaling_sizes"]:
            for method in ("greedy", "sa", "neural"):
                values = [row["quality"] for row in rows if row["n"] == n and row["method"] == method]
                mean, low, high = bootstrap_mean_ci(values, resamples=2000, seed=self.seed)
                summary.append({"n": n, "method": method, "quality": mean, "ci_low": low, "ci_high": high})
        _write_csv(self.output / "tables" / "F3_scaling_summary.csv", summary)
        _line_plot(
            summary,
            self.output / "figures" / "F3_scaling.png",
            x="n",
            y="quality",
            group="method",
            xlabel="Variables (n)",
            ylabel="Approximation ratio",
            title="Scaling at fixed inference budget",
        )

    def amortization(self) -> None:
        n = self.config["amortized_n"]
        rows: list[dict[str, Any]] = []
        for index, (count, steps) in enumerate(
            zip(self.config["amortized_counts"], self.config["amortized_steps"])
        ):
            _seed(self.seed + 3000 + index)
            q_train = torch.stack(
                [generate_maxcut(n, seed=self.seed + 10_000 + i).q for i in range(count)]
            )
            model = self.model(n, conditional=True)
            history = train_amortized(
                model,
                q_train,
                steps=steps,
                instances_per_step=min(16, count),
                seed=self.seed + index,
            )
            _save_model(
                self.output / "checkpoints" / f"amortized_{count}.pt",
                model,
                "conditional",
                {"n": n, **self.config["model"]},
            )
            for held_out in range(self.config["held_out_instances"]):
                seed = self.seed + 50_000 + held_out
                q = generate_maxcut(n, seed=seed).q
                reference = solve_exact(q).energy
                results = benchmark_instance(
                    q,
                    model=model,
                    methods=("sa", "neural"),
                    budget=self.config["amortized_budget"],
                    reference_energy=reference,
                    seed=seed,
                )
                for result in results:
                    rows.append(
                        {
                            "training_instances": count,
                            "held_out_seed": held_out,
                            "method": result.method,
                            "quality": result.quality,
                            "inference_evaluations": result.energy_evaluations,
                            "training_evaluations": (
                                history.energy_evaluations[-1] if result.method == "neural" else 0
                            ),
                        }
                    )
            self.log(f"  amortized training instances={count} complete")
        _write_csv(self.output / "tables" / "F4_amortization_raw.csv", rows)
        summary = []
        for count in self.config["amortized_counts"]:
            for method in ("sa", "neural"):
                values = [
                    row["quality"]
                    for row in rows
                    if row["training_instances"] == count and row["method"] == method
                ]
                summary.append(
                    {
                        "training_instances": count,
                        "method": method,
                        "quality": float(np.mean(values)),
                    }
                )
        _write_csv(self.output / "tables" / "F4_amortization_summary.csv", summary)
        _line_plot(
            summary,
            self.output / "figures" / "F4_amortization.png",
            x="training_instances",
            y="quality",
            group="method",
            xlabel="Training instances",
            ylabel="Held-out approximation ratio",
            title="Zero-shot amortized solving",
            log_x=True,
        )

    def best_of_k(self) -> None:
        n = self.config["main_n"]
        q = generate_maxcut(n, seed=self.seed).q
        reference = solve_exact(q).energy
        model = _load_model(self.output / "checkpoints" / "main_vna.pt", self.device)
        maximum = max(self.config["best_of_k"])
        _seed(self.seed + 5000)
        neural_bits = model.sample(maximum)
        neural_energies = qubo_energy(neural_bits, q)
        _, sa_energies, _ = simulated_annealing_samples(
            q, num_samples=maximum, sweeps=4, seed=self.seed + 5000
        )
        rows = []
        for k in self.config["best_of_k"]:
            neural_energy = float(neural_energies[:k].min().item())
            sa_energy = float(sa_energies[:k].min().item())
            rows.extend(
                (
                    {
                        "k": k,
                        "method": "neural",
                        "quality": neural_energy / reference,
                        "energy": neural_energy,
                        "energy_evaluations": k,
                    },
                    {
                        "k": k,
                        "method": "sa_restart",
                        "quality": sa_energy / reference,
                        "energy": sa_energy,
                        "energy_evaluations": k * (1 + 4 * n),
                    },
                )
            )
        _write_csv(self.output / "tables" / "F5_best_of_k.csv", rows)
        _line_plot(
            rows,
            self.output / "figures" / "F5_best_of_k.png",
            x="k",
            y="quality",
            group="method",
            xlabel="Samples / proposals (K)",
            ylabel="Approximation ratio",
            title="Best-of-K sample efficiency",
            log_x=True,
        )

    def portfolio(self) -> None:
        n = self.config["portfolio_n"]
        instance = generate_portfolio(n, seed=self.seed)
        reference = solve_exact(instance.q).energy
        _seed(self.seed + 6000)
        model = self.model(n)
        history = train_vna(
            model,
            instance.q,
            steps=self.config["steps"],
            batch_size=self.config["batch_size"],
        )
        _save_model(
            self.output / "checkpoints" / "portfolio_vna.pt",
            model,
            "autoregressive",
            {"n": n, **self.config["model"]},
        )
        rows = []
        for budget in self.config["budgets"]:
            results = benchmark_instance(
                instance.q,
                model=model,
                methods=("sa", "neural"),
                budget=budget,
                reference_energy=reference,
                seed=self.seed,
            )
            for result in results:
                bits = torch.tensor(result.bits)
                rows.append(
                    {
                        "requested_budget": budget,
                        "method": result.method,
                        "energy": result.energy + instance.constant,
                        "quality": result.quality,
                        "cardinality_violation": int(instance.violations(bits).item()),
                        "inference_evaluations": result.energy_evaluations,
                        "training_evaluations": (
                            history.energy_evaluations[-1] if result.method == "neural" else 0
                        ),
                    }
                )
        _write_csv(self.output / "tables" / "F6_portfolio.csv", rows)
        _line_plot(
            rows,
            self.output / "figures" / "F6_portfolio.png",
            x="requested_budget",
            y="energy",
            group="method",
            xlabel="Energy-evaluation budget",
            ylabel="Portfolio objective",
            title=f"Synthetic portfolio n={n}, k={instance.cardinality}",
            log_x=True,
        )

    def quantum_context(self) -> None:
        rows = [
            {
                "source": "Farhi, Goldstone, Gutmann (2014), arXiv:1411.4028",
                "family_n": "Unweighted 3-regular MaxCut, worst case",
                "execution": "Theory",
                "budget": "QAOA depth p=1",
                "ratio": "Guarantee r >= 0.6924",
                "comparability": "Worst-case bound, not an empirical mean",
            },
            {
                "source": "Zhou et al. (2020), Phys. Rev. X 10, 021067",
                "family_n": "u3R/w3R MaxCut, 8 <= n <= 22",
                "execution": "Numerical, noiseless",
                "budget": "Depth p <= 20, FOURIER parameter heuristic",
                "ratio": (
                    "Mean fractional error 1-r decays ~exp(-p/p0) on u3R and "
                    "stretched-exponentially on w3R (their Fig. 4)"
                ),
                "comparability": (
                    "r = F_p/C_max is an expectation over measurement outcomes, "
                    "not a best-of-K sampled ratio; no shot budget applies"
                ),
            },
            {
                "source": "Harrigan et al. (2021), Nat. Phys. 17, 332",
                "family_n": "Random 3-regular MaxCut, n = 4-22 (compiled)",
                "execution": "Hardware (Sycamore, 53 qubits)",
                "budget": "p = 1-3; expectations from up to 50,000 circuit repetitions",
                "ratio": (
                    "<C>/C_min degrades toward random guessing as n grows; "
                    "exceeds random guessing up to n ~= 17 at p = 3 (their Fig. 4)"
                ),
                "comparability": (
                    "Hardware noise and swap-network compilation overhead; "
                    "expectation metric evaluated at theoretically optimal parameters"
                ),
            },
            {
                "source": f"NeuralAnneal ({self.profile} profile)",
                "family_n": f"ER MaxCut n={','.join(map(str, self.config['scaling_sizes']))}",
                "execution": "Classical CPU",
                "budget": "Energy evaluations; training recorded separately",
                "ratio": "Best-sampled energy / reference energy; see F3 summary CSV",
                "comparability": (
                    "Different instance family (ER, not 3-regular); an energy "
                    "evaluation is not a circuit shot; best-of-batch metric, "
                    "not an expectation"
                ),
            },
        ]
        _write_csv(self.output / "tables" / "F7_quantum_context.csv", rows)

    def summary(self) -> None:
        scope = (
            "This is a reduced end-to-end validation profile, not the 50-instance publication sweep."
            if self.profile == "cpu"
            else (
                f"Profile '{self.profile}': {self.config['scaling_seeds']} seeds per scaling cell, "
                f"n up to {max(self.config['scaling_sizes'])} (CP-SAT reference above n=24). "
                "Still below the 50-instance publication protocol."
            )
        )
        lines = [
            f"# NeuralAnneal pipeline results ({self.profile} profile)",
            "",
            f"Completed: {self._timestamp()}",
            "",
            scope,
            "Training evaluations and inference evaluations are stored separately in every relevant table.",
            "",
            "## Artifacts",
            "",
            "- `figures/F1_training_ablation.png`: REINFORCE versus VNA",
            "- `figures/F2_budget.png`: matched-budget comparison",
            "- `figures/F3_scaling.png`: seeded scaling experiment",
            "- `figures/F4_amortization.png`: held-out conditional solving",
            "- `figures/F5_best_of_k.png`: sample efficiency",
            "- `figures/F6_portfolio.png`: portfolio objective",
            "- `tables/F7_quantum_context.csv`: literature-context protocol",
            "",
            "Raw CSVs, checkpoints, the exact configuration, stage timings, and logs are retained beside them.",
        ]
        (self.output / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def run(self) -> None:
        self.log(
            f"Pipeline profile={self.profile}: pid={os.getpid()}, "
            f"threads={torch.get_num_threads()}, output={self.output}"
        )
        self.stage("01_data", self.generate_data)
        self.stage("02_ablation", self.train_ablation)
        self.stage("03_budget", self.budget_benchmark)
        self.stage("04_scaling", self.scaling)
        self.stage("05_amortization", self.amortization)
        self.stage("06_best_of_k", self.best_of_k)
        self.stage("07_portfolio", self.portfolio)
        self.stage("08_quantum_context", self.quantum_context)
        self.stage("09_summary", self.summary)
        self.manifest["status"] = "complete"
        self.manifest["completed_at"] = self._timestamp()
        self._save_manifest()
        self.log("PIPELINE COMPLETE")


def run_cpu_pipeline(
    output: str | Path,
    *,
    seed: int = 0,
    threads: int = 4,
    resume: bool = True,
    profile: str = "cpu",
) -> None:
    Pipeline(Path(output), seed=seed, threads=threads, resume=resume, profile=profile).run()
