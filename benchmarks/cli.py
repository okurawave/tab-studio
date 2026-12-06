"""Command-line interface for running and comparing Tab Studio transcription benchmarks."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Sequence

from benchmarks.cases import STANDARD_CASE_IDS, STANDARD_CASE_SPECS
from benchmarks.datasets import load_dataset
from benchmarks.report import LAYER_KEYS, compare_results, render_comparison_markdown, render_markdown_report
from benchmarks.runner import run_benchmark_suite


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks",
        description="Reproducible transcription benchmark suite for Tab Studio (raw API, MIDI, and GP5 layers).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="Run the benchmark suite against apps/api.")
    run_cmd.add_argument(
        "--api-url",
        default=None,
        help="Running Tab Studio API base URL (e.g. http://127.0.0.1:8000). Omit to use in-process FastAPI TestClient.",
    )
    run_cmd.add_argument(
        "--dataset",
        default="synthetic",
        help="Dataset source: 'synthetic' (default 6-case suite) or path to a JSON / GuitarSet JAMS directory.",
    )
    run_cmd.add_argument(
        "--dataset-format",
        choices=("auto", "synthetic", "json", "jams"),
        default="auto",
        help="Dataset format override (default: auto).",
    )
    run_cmd.add_argument(
        "--cases",
        default=None,
        help="Comma-separated list of case IDs to run (default: all cases in dataset).",
    )
    run_cmd.add_argument(
        "--generation-mode",
        choices=("OriginalReproduction", "OptimizedFingering", "Simplified"),
        default=None,
        help="Fingering layer mode to evaluate for raw_transcription (default: track activeGenerationMode).",
    )
    run_cmd.add_argument(
        "--transcription-backend",
        choices=("auto", "basic-pitch-onnx", "dsp"),
        default=None,
        help="transcriptionBackend sent to the import API (default: server configuration).",
    )
    run_cmd.add_argument(
        "--separation-backend",
        choices=("auto", "demucs", "dsp", "none"),
        default=None,
        help="separationBackend sent to the import API. 'none' skips separation and passes the original audio as the guitar stem.",
    )
    run_cmd.add_argument(
        "--seed-offset",
        type=int,
        default=0,
        help="Deterministic seed offset added to synthetic case base seeds (default: 0).",
    )
    run_cmd.add_argument(
        "--youtube-codec",
        choices=("opus", "aac"),
        default="opus",
        help="Codec for youtube_compressed case (default: opus).",
    )
    run_cmd.add_argument(
        "--youtube-bitrate",
        default="96k",
        help="Target bitrate for youtube_compressed case (default: 96k).",
    )
    run_cmd.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmarks/output"),
        help="Directory for benchmark outputs (default: benchmarks/output).",
    )
    run_cmd.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Path for JSON results output (default: <output-dir>/results.json).",
    )
    run_cmd.add_argument(
        "--md-out",
        type=Path,
        default=None,
        help="Path for Markdown report output (default: <output-dir>/report.md).",
    )
    run_cmd.add_argument(
        "--keep-audio",
        action="store_true",
        help="Persist generated synthetic audio files under <output-dir>/audio instead of cleaning up.",
    )
    run_cmd.add_argument(
        "--keep-projects",
        action="store_true",
        help="Do not delete created projects when running against --api-url.",
    )
    run_cmd.add_argument(
        "--job-timeout",
        type=float,
        default=180.0,
        help="Max seconds to wait per analysis job (default: 180).",
    )
    run_cmd.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print the Markdown report to stdout.",
    )

    cmp_cmd = sub.add_parser("compare", help="Compare two benchmark JSON results and print metric deltas.")
    cmp_cmd.add_argument("baseline", type=Path, help="Path to baseline results JSON.")
    cmp_cmd.add_argument("candidate", type=Path, help="Path to candidate results JSON.")
    cmp_cmd.add_argument(
        "--layer",
        choices=("all", *LAYER_KEYS),
        default="all",
        help="Layer to compare (default: all).",
    )
    cmp_cmd.add_argument(
        "--md-out",
        type=Path,
        default=None,
        help="Optional path to save the Markdown comparison table.",
    )
    cmp_cmd.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save the structured diff JSON.",
    )
    cmp_cmd.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print the Markdown comparison to stdout.",
    )

    sub.add_parser("list-cases", help="List built-in standard synthetic benchmark cases.")
    return parser


def _cmd_run(args: argparse.Namespace) -> int:
    case_ids = [item.strip() for item in args.cases.split(",") if item.strip()] if args.cases else None
    loader = load_dataset(
        args.dataset,
        dataset_format=args.dataset_format,
        case_ids=case_ids,
        seed_offset=args.seed_offset,
        youtube_codec=args.youtube_codec,
        youtube_bitrate=args.youtube_bitrate,
    )

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    json_out: Path = args.json_out or (output_dir / "results.json")
    md_out: Path = args.md_out or (output_dir / "report.md")

    temp_work_dir: Path | None = None
    if args.keep_audio:
        work_dir = output_dir
    else:
        temp_work_dir = Path(tempfile.mkdtemp(prefix="tabstudio-bench-work-"))
        work_dir = temp_work_dir

    try:
        result = run_benchmark_suite(
            loader,
            work_dir=work_dir,
            api_url=args.api_url,
            generation_mode=args.generation_mode,
            cleanup_projects=not args.keep_projects,
            dataset_label=str(args.dataset),
            seed_offset=args.seed_offset,
            job_timeout_s=args.job_timeout,
            transcription_backend=args.transcription_backend,
            separation_backend=args.separation_backend,
        )
    finally:
        if temp_work_dir is not None:
            shutil.rmtree(temp_work_dir, ignore_errors=True)

    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    markdown = render_markdown_report(result)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(markdown + "\n", encoding="utf-8")

    if not args.quiet:
        print(markdown)
        print(f"\nSaved JSON results to: {json_out}")
        print(f"Saved Markdown report to: {md_out}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    layers = LAYER_KEYS if args.layer == "all" else (args.layer,)
    diff = compare_results(baseline, candidate, layers=layers)
    markdown = render_comparison_markdown(diff)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(diff, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(markdown + "\n", encoding="utf-8")
    if not args.quiet:
        print(markdown)
    return 0


def _cmd_list_cases() -> int:
    for cid in STANDARD_CASE_IDS:
        spec = STANDARD_CASE_SPECS[cid]
        print(f"{spec.case_id:20s}  {spec.bpm:5.1f} BPM  {spec.bars} bars  {spec.description}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "compare":
        return _cmd_compare(args)
    if args.command == "list-cases":
        return _cmd_list_cases()
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
