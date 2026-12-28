"""Command line entry point: cutoff-eval <command>."""

import argparse
import json
import os

from . import analyze, coverage, evaluate, goldens, llm, news
from .config import ROOT, load_config, load_env, require_env


ARTICLES = ROOT / "data" / "articles.jsonl"
COVERAGE_PLOT = ROOT / "data" / "coverage.png"


def cmd_fetch(args: argparse.Namespace) -> None:
    cfg = load_config()
    news.fetch(
        cfg,
        api_key=require_env("GUARDIAN_API_KEY"),
        out_path=ARTICLES,
        cache_dir=ROOT / "data" / "cache" / "guardian",
        start=args.start,
        end=args.end,
    )
    coverage.plot_coverage(ARTICLES, cfg, COVERAGE_PLOT)  # redraw whenever articles change


def cmd_coverage(args: argparse.Namespace) -> None:
    coverage.plot_coverage(ARTICLES, load_config(), COVERAGE_PLOT)


def cmd_build_goldens(args: argparse.Namespace) -> None:
    cfg = load_config()
    load_env()
    if not ARTICLES.exists():
        raise SystemExit("No data/articles.jsonl yet. Run `cutoff-eval fetch` first.")
    articles = [json.loads(line) for line in open(ARTICLES)]
    client = _client()
    catalog = llm.model_catalog(ROOT / "data" / "cache" / "openrouter_models.json")
    goldens.build(cfg, client, catalog, articles, ROOT / "data", assume_yes=args.yes)


def _client() -> llm.LLM:
    load_env()
    return llm.LLM(ROOT / "data" / "cache" / "llm", api_key=os.environ.get("OPENROUTER_API_KEY"),
                   fallback_keys=(os.environ.get("OPENAI_API_KEY_2"),))  # a second OpenRouter key


def _analyze(cfg: dict, model: str, answers: list[dict]) -> None:
    window = (cfg["window"]["start"], cfg["window"]["end"])
    result = analyze.analyze(answers, window, cfg["analysis"], cfg["seed"])
    analyze.write(result, model, evaluate.results_dir(model))
    lo, hi = result["t0_ci90"]
    print(f"{result['verdict']}  (t0 {result['t0']}, 90% CI {lo} to {hi}, low {result['low']:.2f}, "
          f"high {result['high']:.2f}, delta BIC {result['delta_bic']:.1f})")
    print(f"Wrote {evaluate.results_dir(model)}/fit.json and curve.png")


def cmd_run(args: argparse.Namespace) -> None:
    cfg = load_config()
    gold = [json.loads(line) for line in open(ROOT / "data" / "goldens.jsonl")]
    catalog = llm.model_catalog(ROOT / "data" / "cache" / "openrouter_models.json")
    answers = evaluate.run_model(cfg, _client(), catalog, args.model, gold, assume_yes=args.yes)
    _analyze(cfg, args.model, answers)


def cmd_analyze(args: argparse.Namespace) -> None:
    cfg = load_config()
    path = evaluate.results_dir(args.model) / "answers.jsonl"
    _analyze(cfg, args.model, [json.loads(line) for line in open(path)])


def main() -> None:
    parser = argparse.ArgumentParser(prog="cutoff-eval")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch", help="Fetch the Guardian news sample into data/articles.jsonl")
    p.add_argument("--start", help="first month YYYY-MM (default: config window)")
    p.add_argument("--end", help="last month YYYY-MM (default: config window)")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("coverage", help="Redraw data/coverage.png from data/articles.jsonl")
    p.set_defaults(func=cmd_coverage)

    p = sub.add_parser("build-goldens", help="Generate, review and shuffle questions into data/goldens.jsonl")
    p.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    p.set_defaults(func=cmd_build_goldens)

    p = sub.add_parser("run", help="Evaluate one model on the goldens, then fit and plot its cutoff")
    p.add_argument("--model", required=True, help="OpenRouter model id")
    p.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("analyze", help="Refit and replot from saved answers (no API calls)")
    p.add_argument("--model", required=True)
    p.set_defaults(func=cmd_analyze)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
