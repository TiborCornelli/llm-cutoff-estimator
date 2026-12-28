"""Command line entry point: cutoff-eval <command>."""

import argparse

from . import news
from .config import ROOT, load_config, require_env


def cmd_fetch(args: argparse.Namespace) -> None:
    cfg = load_config()
    news.fetch(
        cfg,
        api_key=require_env("GUARDIAN_API_KEY"),
        out_path=ROOT / "data" / "articles.jsonl",
        cache_dir=ROOT / "data" / "cache" / "guardian",
        start=args.start,
        end=args.end,
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="cutoff-eval")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch", help="Fetch the Guardian news sample into data/articles.jsonl")
    p.add_argument("--start", help="first month YYYY-MM (default: config window)")
    p.add_argument("--end", help="last month YYYY-MM (default: config window)")
    p.set_defaults(func=cmd_fetch)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
