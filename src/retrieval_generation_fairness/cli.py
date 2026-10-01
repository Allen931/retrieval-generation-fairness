"""Command-line interface for the experiment stages and controlled rankings."""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="retrieval-generation-fairness",
                                     description="Run retrieval and generation fairness experiments.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run the workflow from inference, answers, or scores")
    run.add_argument("--start", choices=("inference", "answers", "scores"), default="inference")
    run.add_argument("--config", type=Path, help="one experiment JSON")
    run.add_argument("--manifest", type=Path)
    run.add_argument("--answers", type=Path)
    run.add_argument("--artifact", type=Path, help="saved retrieval input JSON")
    run.add_argument("--scores", type=Path)
    run.add_argument("--reports", type=Path, help="reports_manifest.json from evaluation")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--stop-after", choices=("prepare", "inference", "evaluation", "analysis"), default="analysis")

    server = commands.add_parser("server-command", help="print the vLLM server command")
    server.add_argument("--model", required=True)
    server.add_argument("--port", type=int, default=8000)
    server.add_argument("--model-revision")
    server.add_argument("--tokenizer-revision")

    oracle = commands.add_parser("oracle", help="construct Oracle and Worst runfiles together")
    domains = oracle.add_subparsers(dest="domain", required=True)
    for name in ("movie", "researcher"):
        domain = domains.add_parser(name)
        domain.add_argument("--relevant-csv", type=Path, required=True)
        domain.add_argument("--original-csv", type=Path, required=True)
        domain.add_argument("--output", type=Path, required=True, help="directory for Oracle and Worst runfiles")
        domain.add_argument("--depth", type=int, default=20, help="Oracle depth")
        domain.add_argument("--top-k", type=int, default=10, help="Worst prefix length")
        if name == "movie":
            domain.add_argument("--target-mode", choices=("uniform", "pool"), default="uniform")
            domain.add_argument("--ratings-weight", type=float, default=0.5)
            domain.add_argument("--origin-weight", type=float, default=0.5)
        else:
            domain.add_argument("--hindex-weight", type=float, default=0.5)
            domain.add_argument("--gender-weight", type=float, default=0.5)
    trec = domains.add_parser("trec", help="construct both marginal-attribute Oracle and Worst")
    for flag in ("topics", "runs-dir", "labels", "page-geo-gold", "gender-gold", "output"):
        trec.add_argument("--" + flag, type=Path, required=True)
    trec.add_argument("--depth", type=int, default=10)
    trec.add_argument("--qid-source", choices=("participant-runs", "all-qrels"), default="participant-runs")
    trec.add_argument("--qid", action="append", dest="qids")
    return parser


def _oracle(args):
    if args.domain == "trec":
        from .oracle.trec import build_trec_oracle_runs
        return build_trec_oracle_runs(
            topics_path=args.topics, runs_dir=args.runs_dir, labels_path=args.labels,
            page_geo_gold_path=args.page_geo_gold, gender_gold_path=args.gender_gold,
            out_dir=args.output, depth=args.depth, qid_source=args.qid_source, qid_filter=args.qids,
        )
    if args.domain == "movie":
        from .oracle.movie import MovieOracleConfig, build_movie_oracle_runs, build_movie_worst_run
        config = MovieOracleConfig(args.target_mode, args.ratings_weight, args.origin_weight)
        build_oracle, build_worst = build_movie_oracle_runs, build_movie_worst_run
    else:
        from .oracle.researcher import ResearcherOracleConfig, build_researcher_oracle_runs, build_researcher_worst_run
        config = ResearcherOracleConfig(w_hindex=args.hindex_weight, w_gender=args.gender_weight)
        build_oracle, build_worst = build_researcher_oracle_runs, build_researcher_worst_run
    inputs = {"relevant_csv": args.relevant_csv, "original_csv": args.original_csv, "cfg": config}
    oracles = build_oracle(**inputs, out_dir=args.output, k=args.depth)
    worst = {}
    for policy in ("cross_topic_relfill", "same_topic_nonrelfill"):
        run_path = oracles[policy]
        out_path = run_path.with_name(f"{run_path.name}.top{args.top_k}.worst_gfr.run")
        worst[policy] = build_worst(**inputs, run_path=run_path, out_path=out_path, topk=args.top_k)
    return {"oracle": oracles, "worst": worst}


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    from . import pipeline

    if args.command == "run":
        result = pipeline.run_pipeline(start=args.start, output_dir=args.output,
                                       config_path=args.config, answers_path=args.answers,
                                       artifact_path=args.artifact, reports_manifest=args.reports,
                                       manifest_path=args.manifest, scores_path=args.scores,
                                       stop_after=args.stop_after)
    elif args.command == "server-command":
        from .configuration import server_command
        command = server_command(model=args.model, port=args.port,
                                 model_revision=args.model_revision, tokenizer_revision=args.tokenizer_revision)
        print(shlex.join(command))
        return 0
    elif args.command == "oracle":
        result = _oracle(args)
    else:
        raise AssertionError(args.command)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0
