"""Command line entry point:  python -m molexplorer.cli <command> [options]

Commands (run `python -m molexplorer.cli <command> -h` for options):
  prepare         download QM9, clean, split, build the vocabulary
  train           train the VAE (saves checkpoints/<run>/best.pt and last.pt)
  diagnostics     evidence about the latent space (reconstruction, property probes, neighbours)
  generate        generate molecules with one exploration method
  experiment      random vs structured exploration, several seeds, plots
  agent           ask the discovery agent something (one request, or --interactive)
  evaluate-agent  run the predefined test cases
  human-summary   summarise the human-review sheet
  report          write results/<run>/RESULTS.md
  smoke           tiny end-to-end check of everything (a few minutes, NOT a research result)
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # no display needed, cause notebooks keep their own backend

from . import __version__
from .config import DEBUG_PROCESSED_NAME, DEFAULT_PROCESSED_NAME, get_paths
from .utils import MolExplorerError, get_logger, read_json, write_json

log = get_logger()


# helpers
def _generator(args):
    from .generate import MoleculeGenerator

    paths = get_paths(args.root)
    ckpt = Path(args.checkpoint) if args.checkpoint else paths.checkpoints(args.run_name) / "best.pt"
    log.info("Loading checkpoint %s", ckpt)
    return MoleculeGenerator.from_checkpoint(ckpt, device=args.device, root=args.root)


def _add_common(p: argparse.ArgumentParser, checkpoint: bool = True) -> None:
    p.add_argument("--run-name", default="default", help="name of the run (folder under checkpoints/ and results/)")
    p.add_argument("--root", default=None, help="project root (default: repo folder or $MOLEXPLORER_HOME)")
    if checkpoint:
        p.add_argument("--checkpoint", default=None, help="explicit checkpoint path (default: checkpoints/<run>/best.pt)")
        p.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")


# commands
def cmd_prepare(args) -> None:
    from .data import QM9_SOURCES, download_qm9, preprocess

    paths = get_paths(args.root)
    if args.source_file:
        raw = Path(args.source_file)
        info = {"file": str(raw), "note": "user supplied"}
    else:
        raw = download_qm9(paths.raw, force=args.force_download)
        info = read_json(paths.raw / "SOURCE.json") if (paths.raw / "SOURCE.json").exists() else {}
    name = args.processed_name or (DEBUG_PROCESSED_NAME if args.max_molecules else DEFAULT_PROCESSED_NAME)
    preprocess(raw, paths.processed(name), seed=args.seed, max_molecules=args.max_molecules, source_info=info)
    print(f"Processed data written to {paths.processed(name)}")


def cmd_train(args) -> None:
    from .train import TrainConfig, train

    overrides = {f.name: getattr(args, f.name) for f in dataclasses.fields(TrainConfig) if getattr(args, f.name, None) is not None}
    cfg = TrainConfig(**overrides)
    summary = train(cfg, get_paths(args.root), resume=args.resume)
    print(f"Done. Best checkpoint: {get_paths(args.root).checkpoints(cfg.run_name) / 'best.pt'}")
    print({k: summary[k] for k in ("epochs_run", "best_epoch", "best_val_loss", "seconds_total")})


def cmd_diagnostics(args) -> None:
    from .research import latent_diagnostics

    out = get_paths(args.root).results(args.run_name)
    d = latent_diagnostics(_generator(args), out, seed=args.seed)
    print(f"Saved {out / 'latent_diagnostics.json'}")
    print({k: d[k] for k in ("reconstruction_exact_match", "active_units", "spearman_latent_distance_vs_tanimoto_similarity")})


def cmd_generate(args) -> None:
    from . import chem
    from .viz import draw_molecule_grid

    gen = _generator(args)
    if args.method == "random":
        res = gen.generate_random(args.n, args.seed, source=args.source)
    elif args.method == "neighborhood":
        refs = args.smiles or gen.pick_references(1, args.seed)
        res = gen.explore_neighborhood(refs, args.n, args.sigma, args.seed)
    else:
        if len(args.smiles or []) != 2:
            raise MolExplorerError("interpolation needs exactly two molecules: --smiles CCO CCN")
        res = gen.interpolate([tuple(args.smiles)], steps=args.n, mode=args.mode, seed=args.seed)
    m = chem.generation_metrics(res.smiles, gen.train_set, gen.train_fps, seed=args.seed)
    unique = list(dict.fromkeys(s for s in res.smiles if s))
    print(f"{res.method}: decoded {m['n_generated']}, valid {m['validity']:.2f}, unique {m['n_unique']}, novel {m['n_novel']}, "
          f"diversity {m['diversity_unique']:.2f}, time {res.seconds_total:.2f}s")
    for s in unique[:args.show]:
        print(("  NEW  " if s not in gen.train_set else "  qm9  ") + s)
    if args.out:
        draw_molecule_grid(unique[:25], None, args.out)
        print(f"Grid saved to {args.out}")


def cmd_experiment(args) -> None:
    from .research import latent_diagnostics, run_experiment
    from .viz import make_experiment_plots

    paths = get_paths(args.root)
    out = paths.results(args.run_name)
    gen = _generator(args)
    result = run_experiment(gen, out, budget=args.budget, seeds=tuple(range(args.seeds)), n_refs=args.refs,
                            n_pairs=args.pairs, sigmas=tuple(args.sigmas))
    latent_diagnostics(gen, out)
    made = make_experiment_plots(gen, out, paths.checkpoints(args.run_name))
    print(f"Experiment finished in {result['seconds']}s. Results in {out}")
    for p in made:
        print("  ", p)
    print("Next: python -m molexplorer.cli report --run-name", args.run_name)


def cmd_agent(args) -> None:
    from .agent import DiscoveryAgent, format_report

    agent = DiscoveryAgent(_generator(args))

    def answer(text: str) -> None:
        resp = agent.run(text)
        print(format_report(resp) if args.report else resp.model_dump_json(indent=2))

    if args.interactive:
        print("Molecular Discovery Agent. Type a request, or 'quit'.")
        while True:
            try:
                text = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if text.lower() in {"quit", "exit"}:
                break
            answer(text)
    elif args.request is not None:
        answer(args.request)
    else:
        raise MolExplorerError("give --request \"...\" or use --interactive")


def cmd_evaluate_agent(args) -> None:
    from .agent import DiscoveryAgent
    from .evaluation import evaluate_agent
    from .viz import plot_agent_eval

    paths = get_paths(args.root)
    out = paths.results(args.run_name)
    cases = Path(args.cases) if args.cases else paths.evaluation / "test_cases.csv"
    s = evaluate_agent(DiscoveryAgent(_generator(args)), cases, out)
    import pandas as pd

    plot_agent_eval(pd.read_csv(out / "agent_eval_cases.csv"), out / "figures" / "agent_eval.png")
    print({k: s[k] for k in ("n_cases", "overall_pass_rate", "tool_selection_success", "status_accuracy", "json_validity")})
    for f in s["failures"]:
        print("FAILED:", f)
    print(f"Fill in {out / 'human_review.csv'} (0-2 scores), then run: human-summary")


def cmd_human_summary(args) -> None:
    from .evaluation import summarize_human_review

    out = get_paths(args.root).results(args.run_name)
    r = summarize_human_review(out / "human_review.csv", out / "human_review_summary.json")
    print(r)


def cmd_report(args) -> None:
    from .results_report import build_results_report

    paths = get_paths(args.root)
    out = paths.results(args.run_name)
    build_results_report(out, paths.checkpoints(args.run_name), out / "RESULTS.md")
    print(f"Wrote {out / 'RESULTS.md'}")


def cmd_smoke(args) -> None:
    """Tiny end-to-end run on a debug subset. It checks that the plumbing works; its numbers mean nothing."""
    from .agent import DiscoveryAgent
    from .data import download_qm9, preprocess
    from .evaluation import evaluate_agent
    from .generate import MoleculeGenerator
    from .research import run_experiment
    from .train import TrainConfig, train

    paths = get_paths(args.root)
    raw = download_qm9(paths.raw)
    preprocess(raw, paths.processed(DEBUG_PROCESSED_NAME), max_molecules=args.molecules)
    cfg = TrainConfig(run_name="smoke", processed_name=DEBUG_PROCESSED_NAME, epochs=2, batch_size=128, warmup_epochs=1,
                      anneal_epochs=1, max_train_batches=args.batches, exact_match_every=1, exact_match_n=100, device=args.device)
    train(cfg, paths)
    gen = MoleculeGenerator.from_checkpoint(paths.checkpoints("smoke") / "best.pt", device=args.device, root=args.root)
    out = paths.results("smoke")
    run_experiment(gen, out, budget=200, seeds=(0, 1), n_refs=10, n_pairs=10, sigmas=(0.25, 0.5))
    s = evaluate_agent(DiscoveryAgent(gen), paths.evaluation / "test_cases.csv", out)
    print("SMOKE TEST OK. Agent cases passed:", f"{s['overall_pass_rate']:.0%}", "(numbers from this run are NOT research results)")


# ------------------------------------------------------------------ argument parser
def build_parser() -> argparse.ArgumentParser:
    from .train import TrainConfig

    parser = argparse.ArgumentParser(prog="molexplorer", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"molexplorer {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="download + preprocess QM9")
    _add_common(p, checkpoint=False)
    p.add_argument("--source-file", help="use your own QM9 SMILES file instead of downloading")
    p.add_argument("--force-download", action="store_true")
    p.add_argument("--max-molecules", type=int, default=None, help="DEBUG ONLY: keep a random subset (written to a separate folder)")
    p.add_argument("--processed-name", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("train", help="train the VAE")
    _add_common(p, checkpoint=False)
    p.add_argument("--resume", action="store_true", help="continue from checkpoints/<run>/last.pt")
    for f in dataclasses.fields(TrainConfig):
        if f.name != "run_name":
            p.add_argument("--" + f.name.replace("_", "-"), dest=f.name, type={"int": int, "float": float, "str": str}[f.type if isinstance(f.type, str) else f.type.__name__], default=None)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("diagnostics", help="latent-space evidence")
    _add_common(p)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_diagnostics)

    p = sub.add_parser("generate", help="generate molecules")
    _add_common(p)
    p.add_argument("--method", choices=["random", "neighborhood", "interpolation"], default="random")
    p.add_argument("--n", type=int, default=20, help="decoded points (interpolation: steps)")
    p.add_argument("--smiles", nargs="*", help="reference molecule(s): one for neighborhood, two for interpolation")
    p.add_argument("--sigma", type=float, default=0.5, help="neighborhood noise size")
    p.add_argument("--source", choices=["prior", "aggregate"], default="prior", help="random sampling distribution")
    p.add_argument("--mode", choices=["linear", "slerp"], default="linear")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--show", type=int, default=15)
    p.add_argument("--out", default=None, help="save a molecule grid PNG here")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("experiment", help="random vs structured exploration")
    _add_common(p)
    p.add_argument("--budget", type=int, default=5000, help="latent points decoded per method per seed")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--refs", type=int, default=100)
    p.add_argument("--pairs", type=int, default=100)
    p.add_argument("--sigmas", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
    p.set_defaults(func=cmd_experiment)

    p = sub.add_parser("agent", help="talk to the discovery agent")
    _add_common(p)
    p.add_argument("--request", default=None)
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--report", action="store_true", help="print a Markdown report instead of JSON")
    p.set_defaults(func=cmd_agent)

    p = sub.add_parser("evaluate-agent", help="run the predefined agent test cases")
    _add_common(p)
    p.add_argument("--cases", default=None)
    p.set_defaults(func=cmd_evaluate_agent)

    p = sub.add_parser("human-summary", help="summarise human review scores")
    _add_common(p, checkpoint=False)
    p.set_defaults(func=cmd_human_summary)

    p = sub.add_parser("report", help="write RESULTS.md")
    _add_common(p, checkpoint=False)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("smoke", help="tiny end-to-end check")
    _add_common(p, checkpoint=False)
    p.add_argument("--device", default="auto")
    p.add_argument("--molecules", type=int, default=4000)
    p.add_argument("--batches", type=int, default=15, help="training batches per epoch")
    p.set_defaults(func=cmd_smoke)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except MolExplorerError as exc:  # expected problems: short message, no traceback
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
