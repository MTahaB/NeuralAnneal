"""Command-line entry points for training and matched-budget evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from neural_anneal.baselines.exact import solve_reference
from neural_anneal.eval.plots import plot_training_histories
from neural_anneal.eval.protocol import benchmark_instance
from neural_anneal.instances.maxcut import generate_maxcut
from neural_anneal.instances.portfolio import generate_portfolio
from neural_anneal.models.conditioning import ConditionalTransformer
from neural_anneal.models.transformer import AutoregressiveTransformer
from neural_anneal.pipeline import run_cpu_pipeline
from neural_anneal.training.amortized import train_amortized
from neural_anneal.training.reinforce import train_reinforce
from neural_anneal.training.vna import train_vna


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _instance(args: argparse.Namespace, seed: int | None = None):
    actual_seed = args.seed if seed is None else seed
    if args.problem == "maxcut":
        return generate_maxcut(
            args.n, args.family, p=args.p, weighted=args.weighted, seed=actual_seed
        )
    return generate_portfolio(
        args.n,
        cardinality=args.cardinality,
        penalty=args.penalty,
        seed=actual_seed,
    )


def _model(args: argparse.Namespace, conditional: bool = False):
    cls = ConditionalTransformer if conditional else AutoregressiveTransformer
    return cls(
        args.n,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
    )


def _write_history(history, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    keys = list(asdict(history))
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(keys)
        writer.writerows(zip(*(getattr(history, key) for key in keys)))


def command_train(args: argparse.Namespace) -> None:
    _seed_everything(args.seed)
    device = _device(args.device)
    instance = _instance(args)
    model = _model(args).to(device)
    q = instance.q.to(device)
    common = dict(
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )
    if args.objective == "vna":
        history = train_vna(
            model,
            q,
            **common,
            start_temperature=args.start_temperature,
            end_temperature=args.end_temperature,
            schedule=args.schedule,
        )
    else:
        history = train_reinforce(model, q, **common)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": model.state_dict(),
        "model": "autoregressive",
        "n": args.n,
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "n_layers": args.n_layers,
        "problem": args.problem,
        "objective": args.objective,
        "seed": args.seed,
    }
    torch.save(checkpoint, output / "model.pt")
    _write_history(history, output / "history.csv")
    plot_training_histories({args.objective.upper(): history}, output / "training.png")
    summary = {
        "device": str(device),
        "best_training_energy": history.best_energy[-1],
        "energy_evaluations": history.energy_evaluations[-1],
        "checkpoint": str(output / "model.pt"),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def command_amortize(args: argparse.Namespace) -> None:
    _seed_everything(args.seed)
    device = _device(args.device)
    q_train = torch.stack([_instance(args, args.seed + i).q for i in range(args.instances)])
    model = _model(args, conditional=True).to(device)
    history = train_amortized(
        model,
        q_train,
        steps=args.steps,
        instances_per_step=args.batch_size,
        learning_rate=args.learning_rate,
        start_temperature=args.start_temperature,
        end_temperature=args.end_temperature,
        schedule=args.schedule,
        seed=args.seed,
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model": "conditional",
            "n": args.n,
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "n_layers": args.n_layers,
            "problem": args.problem,
            "seed": args.seed,
            "training_instances": args.instances,
        },
        output / "model.pt",
    )
    _write_history(history, output / "history.csv")
    plot_training_histories({"Amortized VNA": history}, output / "training.png")
    held_out = _instance(args, args.seed + args.instances + 10_000)
    results = benchmark_instance(
        held_out.q.to(device),
        model=model,
        budget=args.eval_budget,
        methods=("sa", "neural"),
        seed=args.seed,
    )
    payload = {
        "training_energy_evaluations": history.energy_evaluations[-1],
        "held_out": [row.as_dict() for row in results],
    }
    (output / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


def _load_model(path: str, device: torch.device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    cls = ConditionalTransformer if checkpoint["model"] == "conditional" else AutoregressiveTransformer
    model = cls(
        checkpoint["n"],
        d_model=checkpoint["d_model"],
        n_heads=checkpoint["n_heads"],
        n_layers=checkpoint["n_layers"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def command_benchmark(args: argparse.Namespace) -> None:
    _seed_everything(args.seed)
    device = _device(args.device)
    instance = _instance(args)
    q = instance.q.to(device)
    model = _load_model(args.checkpoint, device) if args.checkpoint else None
    methods = ("greedy", "sa", "neural") if model is not None else ("greedy", "sa")
    reference = None
    reference_status = None
    if args.exact:
        solved = solve_reference(q, time_limit=args.solver_time_limit, seed=args.seed)
        reference = solved.energy
        reference_status = solved.status
    results = benchmark_instance(
        q,
        model=model,
        methods=methods,
        budget=args.budget,
        reference_energy=reference,
        seed=args.seed,
    )
    payload = {
        "reference_energy": reference,
        "reference_status": reference_status,
        "results": [row.as_dict() for row in results],
    }
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


def command_data(args: argparse.Namespace) -> None:
    """Generate versioned, seeded benchmark tensors without hidden downloads."""
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    for n in (20, 40, 60, 100):
        for family in ("er", "3-regular"):
            for weighted in (False, True):
                qubos = torch.stack(
                    [
                        generate_maxcut(n, family, weighted=weighted, seed=args.seed + i).q
                        for i in range(args.instances)
                    ]
                )
                name = f"maxcut_{family}_n{n}_{'weighted' if weighted else 'unweighted'}.pt"
                torch.save(qubos, output / name)
                manifest.append({"file": name, "shape": list(qubos.shape), "kind": "maxcut"})
    for n in (20, 50):
        instances = [generate_portfolio(n, seed=args.seed + i) for i in range(args.instances)]
        payload = {
            "q": torch.stack([item.q for item in instances]),
            "mean": torch.stack([item.mean for item in instances]),
            "covariance": torch.stack([item.covariance for item in instances]),
            "cardinality": instances[0].cardinality,
            "penalty": instances[0].penalty,
        }
        name = f"portfolio_factor_n{n}.pt"
        torch.save(payload, output / name)
        manifest.append({"file": name, "shape": list(payload["q"].shape), "kind": "portfolio"})
    (output / "manifest.json").write_text(
        json.dumps({"seed": args.seed, "instances_per_cell": args.instances, "files": manifest}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"output": str(output), "files": len(manifest)}, indent=2))


def command_pipeline(args: argparse.Namespace) -> None:
    run_cpu_pipeline(
        args.output,
        seed=args.seed,
        threads=args.threads,
        resume=not args.no_resume,
        profile=args.profile,
    )


def _problem_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--problem", choices=("maxcut", "portfolio"), default="maxcut")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--family", choices=("er", "3-regular"), default="er")
    parser.add_argument("--p", type=float, default=0.5)
    parser.add_argument("--weighted", action="store_true")
    parser.add_argument("--cardinality", type=int)
    parser.add_argument("--penalty", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")


def _model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--start-temperature", type=float, default=2.0)
    parser.add_argument("--end-temperature", type=float, default=0.01)
    parser.add_argument("--schedule", choices=("linear", "geometric"), default="geometric")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="neural-anneal")
    subparsers = parser.add_subparsers(dest="command", required=True)
    train = subparsers.add_parser("train", help="train a sampler on one QUBO instance")
    _problem_arguments(train)
    _model_arguments(train)
    train.add_argument("--objective", choices=("vna", "reinforce"), default="vna")
    train.add_argument("--output", default="results/run")
    train.set_defaults(func=command_train)

    amortize = subparsers.add_parser("amortize", help="train a family-conditioned sampler")
    _problem_arguments(amortize)
    _model_arguments(amortize)
    amortize.add_argument("--instances", type=int, default=2_000)
    amortize.add_argument("--eval-budget", type=int, default=2_000)
    amortize.add_argument("--output", default="results/amortized")
    amortize.set_defaults(func=command_amortize)

    benchmark = subparsers.add_parser("benchmark", help="run a matched-budget comparison")
    _problem_arguments(benchmark)
    benchmark.add_argument("--checkpoint")
    benchmark.add_argument("--budget", type=int, default=10_000)
    benchmark.add_argument("--exact", action="store_true")
    benchmark.add_argument("--solver-time-limit", type=float, default=60.0)
    benchmark.add_argument("--output")
    benchmark.set_defaults(func=command_benchmark)

    data = subparsers.add_parser("data", help="generate all seeded synthetic benchmark families")
    data.add_argument("--instances", type=int, default=50)
    data.add_argument("--seed", type=int, default=0)
    data.add_argument("--output", default="data/generated")
    data.set_defaults(func=command_data)

    pipeline = subparsers.add_parser("pipeline", help="run the resumable end-to-end profile")
    pipeline.add_argument("--output", default="results/cpu-pipeline")
    pipeline.add_argument("--seed", type=int, default=0)
    pipeline.add_argument("--threads", type=int, default=4)
    pipeline.add_argument("--no-resume", action="store_true")
    pipeline.add_argument(
        "--profile",
        choices=("cpu", "full"),
        default="cpu",
        help="cpu: fast smoke validation; full: multi-seed sweep with CP-SAT references",
    )
    pipeline.set_defaults(func=command_pipeline)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
