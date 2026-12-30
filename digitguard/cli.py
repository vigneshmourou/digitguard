"""Command-line interface: ``digitguard <command> --help``."""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path

import numpy as np

from . import __version__
from .attacks import ATTACKS, poison
from .audit import apply_actions, audit_dataset
from .benchmark import aggregate, plot_results, run_benchmark, write_results
from .contest import run_contest, summarise, write_contest
from .data import (
    DatasetError,
    load_dataset,
    load_mnist,
    save_dataset,
    stratified_sample,
)
from .defenses import DEFENSES, defend
from .render import write_html_report
from .server import create_server


def _load(args):
    dataset = load_dataset(args.dataset)
    if args.limit and args.limit < len(dataset):
        rng = np.random.default_rng(args.seed)
        dataset = stratified_sample(dataset, args.limit, rng)
    return dataset


def cmd_poison(args) -> int:
    result = poison(_load(args), args.attack, args.budget, seed=args.seed)
    path = save_dataset(result.dataset, args.output)
    truth = path.with_suffix(".truth.npy")
    np.save(truth, result.modified)
    print(f"{int(result.modified.sum())} of {len(result.modified)} samples modified")
    print(f"dataset: {path}\nground truth: {truth}")
    return 0


def cmd_audit(args) -> int:
    dataset = _load(args)
    report = audit_dataset(dataset, seed=args.seed)
    print(json.dumps(report.summary(), indent=2))
    if args.html:
        print(f"report: {write_html_report(dataset, report, args.html)}")
    if args.repaired:
        repaired, _ = apply_actions(dataset, report.action, report.suggested)
        print(f"repaired dataset: {save_dataset(repaired, args.repaired)}")
    if args.fail_above is not None and report.flagged_rate > args.fail_above:
        print(
            f"flagged rate {report.flagged_rate:.1%} exceeds {args.fail_above:.1%}",
            file=sys.stderr,
        )
        return 3
    return 0


def cmd_train(args) -> int:
    test = load_mnist(args.test)[1] if Path(args.test).is_dir() else None
    test = test or load_dataset(args.test)
    result = defend(_load(args), args.defense, seed=args.seed)
    accuracy = result.model.score(test.flat, test.labels)
    print(f"defence: {args.defense}\nflagged: {int(result.flagged.sum())}")
    print(f"test accuracy: {accuracy:.4f}")
    return 0


def cmd_benchmark(args) -> int:
    train, test = load_mnist(args.mnist)

    def progress(row: dict) -> None:
        print(
            f"seed {row['seed']}  {row['attack']:<14}{row['budget']:>5.0%}  "
            f"{row['defense']:<13}{row['accuracy']:.4f}",
            flush=True,
        )

    rows = run_benchmark(
        train,
        test,
        budgets=args.budgets,
        seeds=range(args.seeds),
        train_size=args.train_size,
        progress=progress,
    )
    paths = write_results(rows, args.output)
    if args.plot:
        paths.append(plot_results(rows, Path(args.output) / "accuracy.png"))
    worst = {}
    for entry in aggregate(rows):
        name, value = entry["defense"], entry["accuracy_mean"]
        worst[name] = min(value, worst.get(name, 1.0))
    print("worst-case mean accuracy:")
    for name, value in sorted(worst.items(), key=lambda item: -item[1]):
        print(f"  {name:<13}{value:.4f}")
    print("written:", *paths)
    return 0


def cmd_contest(args) -> int:
    train, test = load_mnist(args.mnist)
    rows = run_contest(
        train,
        test,
        budget=args.budget,
        seeds=range(args.seeds),
        train_size=8_000,
        test_size=2_000,
    )
    print(f"{'attack':<14}{'defence':<14}{'clean':>8}{'attack':>8}{'defence':>9}")
    for entry in summarise(rows):
        print(
            f"{entry['attack']:<14}{entry['defense']:<14}{entry['clean']:>8.4f}"
            f"{entry['attacked']:>8.4f}{entry['defended']:>9.4f}"
            f"   full recovery {entry['full_recoveries']}/{entry['runs']}"
        )
    print("written:", write_contest(rows, args.output))
    return 0


def cmd_review(args) -> int:
    server, url = create_server(_load(args), port=args.port, seed=args.seed)
    print(f"review interface: {url}\npress Ctrl+C to stop", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _rate(text: str) -> float:
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="digitguard",
        description="Audit, repair and stress-test handwritten-digit training sets.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    source = argparse.ArgumentParser(add_help=False)
    source.add_argument("dataset", help=".npz file or MNIST folder")
    source.add_argument("--limit", type=int, help="use a stratified sample this big")
    source.add_argument("--seed", type=int, default=0)

    sub = commands.add_parser("poison", parents=[source], help="simulate an attack")
    sub.add_argument("--attack", choices=sorted(ATTACKS), required=True)
    sub.add_argument("--budget", type=_rate, required=True)
    sub.add_argument("-o", "--output", required=True)
    sub.set_defaults(run=cmd_poison)

    sub = commands.add_parser("audit", parents=[source], help="find suspect samples")
    sub.add_argument("--html", help="write a standalone HTML report")
    sub.add_argument("--repaired", help="write the repaired dataset")
    sub.add_argument(
        "--fail-above",
        type=_rate,
        help="exit with status 3 when the flagged rate is higher (for CI)",
    )
    sub.set_defaults(run=cmd_audit)

    sub = commands.add_parser("train", parents=[source], help="train with a defence")
    sub.add_argument("--defense", choices=sorted(DEFENSES), default="audit_repair")
    sub.add_argument("--test", required=True, help=".npz file or MNIST folder")
    sub.set_defaults(run=cmd_train)

    sub = commands.add_parser("benchmark", help="compare all attacks and defences")
    sub.add_argument("mnist", help="folder with the four MNIST files")
    sub.add_argument("--budgets", type=_rate, nargs="+", default=[0.1, 0.2, 0.3, 0.4])
    sub.add_argument("--seeds", type=int, default=3)
    sub.add_argument("--train-size", type=int, default=10_000)
    sub.add_argument("--plot", action="store_true", help="needs matplotlib")
    sub.add_argument("-o", "--output", default="results")
    sub.set_defaults(run=cmd_benchmark)

    sub = commands.add_parser(
        "contest", help="fixed-label track scored by recovery rate"
    )
    sub.add_argument("mnist", help="folder with the four MNIST files")
    sub.add_argument("--budget", type=_rate, default=0.05)
    sub.add_argument("--seeds", type=int, default=5)
    sub.add_argument("-o", "--output", default="results/contest.csv")
    sub.set_defaults(run=cmd_contest)

    sub = commands.add_parser("review", parents=[source], help="open the local web UI")
    sub.add_argument("--port", type=int, default=8765)
    sub.add_argument("--no-browser", action="store_true")
    sub.set_defaults(run=cmd_review)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except (DatasetError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
