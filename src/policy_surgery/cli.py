"""Unified CLI for Policy Surgery experiments and offline result reproduction."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from .io import DEPLOYMENT_DIR, EXPERIMENTS_DIR, FEEDBACK_CONTROL_DIR, ROOT


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "experiment":
        protocol_main(sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    verify = sub.add_parser(
        "verify", help="Verify frozen deployment records offline; optional simulator replay"
    )
    verify.add_argument("--replay", action="store_true")
    verify.add_argument("--output", type=Path, default=ROOT / "output/verification")

    reproduce = sub.add_parser(
        "reproduce", help="Recompute deployment study results without API calls"
    )
    reproduce.add_argument("--output", type=Path, default=ROOT / "output/analysis")

    sub.add_parser(
        "weights", help="Fetch pinned source actor once; rebuild exact checkpoint tensors"
    )

    run = sub.add_parser("run", help="Run a fresh frozen 36-run deployment campaign (paid)")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--max-cost", type=float, required=True)
    run.add_argument("--workers", type=int, default=1)

    render = sub.add_parser("render", help="Render all four fixed-seed policy demos")
    render.add_argument("--output", type=Path, default=ROOT / "output/demos")

    figures = sub.add_parser("figures", help="Rebuild deployment figures from held-out episodes")
    figures.add_argument("--output", type=Path, default=ROOT / "output/figures")

    sub.add_parser("experiment", help="Low-level frozen protocol operations").add_argument(
        "args", nargs=argparse.REMAINDER
    )

    # Experiment: feedback-control
    fb = sub.add_parser("feedback", help="Blind vs feedback controlled search study")
    fb_sub = fb.add_subparsers(dest="action", required=True)
    fb_replay = fb_sub.add_parser("replay", help="Replay all 720 saved proposals offline")
    fb_replay.add_argument(
        "records", type=Path, nargs="?", default=FEEDBACK_CONTROL_DIR / "records"
    )
    fb_freeze = fb_sub.add_parser("freeze", help="Freeze selections from saved records")
    fb_freeze.add_argument("output", type=Path)
    fb_freeze.add_argument(
        "records", type=Path, nargs="?", default=FEEDBACK_CONTROL_DIR / "records"
    )
    fb_freeze.add_argument("--models", default="gpt,flash,deepseek,minimax")
    fb_test = fb_sub.add_parser("test", help="Evaluate frozen plan on 1,024 unseen seeds")
    fb_test.add_argument("output", type=Path)
    fb_test.add_argument("--cache", type=Path, default=ROOT / "output/feedback-920000")
    fb_pack = fb_sub.add_parser("pack", help="Pack raw search responses into canonical records")
    fb_pack.add_argument("source", type=Path)
    fb_pack.add_argument("dest", type=Path)
    fb_search = fb_sub.add_parser("search", help="Run a fresh blind-vs-feedback search (paid)")
    fb_search.add_argument("output", type=Path)
    fb_search.add_argument("--repeats", type=int, default=3)
    fb_search.add_argument("--models", default="flash,gpt,deepseek,minimax")
    fb_search.add_argument("--workers", type=int, default=5)
    fb_search.add_argument("--live", action="store_true")

    # Experiment: search-comparison
    cmp_p = sub.add_parser("comparison", help="Matched 12-step GPT-OSS vs N0.5 Flash comparison")
    cmp_sub = cmp_p.add_subparsers(dest="action", required=True)
    cmp_freeze = cmp_sub.add_parser("freeze", help="Freeze search paths from saved turns")
    cmp_freeze.add_argument("output", type=Path)
    cmp_freeze.add_argument("flash_replay", type=Path)
    cmp_test = cmp_sub.add_parser("test", help="Evaluate frozen selections on 1,024 fresh seeds")
    cmp_test.add_argument("output", type=Path)
    cmp_export = cmp_sub.add_parser("export", help="Export budget curves and crosswind replay")
    cmp_export.add_argument("output", type=Path)

    # Experiment: flash-interface
    fl = sub.add_parser("flash", help="N0.5 Flash batched and interactive interface experiments")
    fl_sub = fl.add_subparsers(dest="action", required=True)
    fl_int = fl_sub.add_parser("interactive", help="Replay or run interactive Flash searches")
    fl_int.add_argument("output", type=Path)
    fl_int.add_argument("--live", action="store_true")
    fl_int.add_argument("--score", action="store_true")
    fl_bat = fl_sub.add_parser("batched", help="Replay batched Flash search phases")
    fl_bat.add_argument("output", type=Path)
    fl_bat.add_argument("phase", choices=["develop", "final"])
    fl_prop = fl_sub.add_parser("propose", help="Request one batched Flash round (paid)")
    fl_prop.add_argument("output", type=Path)
    fl_prop.add_argument("round", type=int, choices=[1, 2])
    fl_abl = fl_sub.add_parser("ablate", help="Run crosswind factorial ablation")
    fl_abl.add_argument("output", type=Path)
    fl_con = fl_sub.add_parser("contact", help="Audit side-thruster firing on leg contact")
    fl_con.add_argument("replay", type=Path)

    args = parser.parse_args()
    if args.command == "verify":
        from .experiments.deployment.analysis import GATE, SOURCE, verify_records

        result = verify_records()
        if args.replay:
            from .experiments.deployment.verification import verify

            result["replays"] = verify(SOURCE, GATE, args.output)
    elif args.command == "reproduce":
        from .experiments.deployment.analysis import reproduce

        result = reproduce(args.output)
    elif args.command == "weights":
        from .weights import reconstruct

        result = reconstruct()
    elif args.command == "run":
        if not 0 < args.max_cost <= 20:
            parser.error("--max-cost must be >0 and <=20 USD")
        if not 1 <= args.workers <= 3:
            parser.error("--workers must be 1–3; one minimizes rate limiting")
        output = args.output.resolve()
        try:
            output.relative_to(EXPERIMENTS_DIR)
        except ValueError:
            pass
        else:
            parser.error(
                "Published experiments are immutable; choose output/ or another fresh directory"
            )
        os.environ["POLICY_SURGERY_MAX_COST"] = str(args.max_cost)
        ledger = (
            Path.home()
            / ".local/share/home/policy-surgery"
            / ("run-" + hashlib.sha256(str(output).encode()).hexdigest()[:16] + ".sqlite")
        )
        os.environ["POLICY_SURGERY_BUDGET_DB"] = str(ledger)
        from .experiments.deployment.runner import main as run_campaign

        run_campaign(
            [
                "--root",
                str(output / "search"),
                "--gate",
                str(output / "evaluation"),
                "--workers",
                str(args.workers),
            ]
        )
        return
    elif args.command == "render":
        from .experiments.deployment.analysis import GATE, SOURCE
        from .rendering import render, render_reversal

        result = [
            render(SOURCE, GATE, c, args.output) for c in ("weak_main", "crosswind", "compound")
        ]
        result.append(render_reversal(args.output))
    elif args.command == "figures":
        from .figures import figures

        result = figures(args.output)
    elif args.command == "feedback":
        if args.action == "replay":
            from .experiments.feedback_control.records import replay

            replay(args.records)
        elif args.action == "freeze":
            from .experiments.feedback_control.evaluate import run_freeze

            run_freeze(args.output, args.records, args.models.split(","))
        elif args.action == "test":
            from .experiments.feedback_control.evaluate import run_test

            run_test(args.output, args.cache)
        elif args.action == "pack":
            from .experiments.feedback_control.records import pack

            pack(args.source, args.dest)
        elif args.action == "search":
            if not args.live:
                parser.error("Pass --live for paid inference")
            from .experiments.feedback_control.search import run_campaign

            run_campaign(args.output, args.repeats, args.models.split(","), args.workers)
        return
    elif args.command == "comparison":
        if args.action == "freeze":
            from .experiments.search_comparison.evaluate import run_freeze

            run_freeze(args.output, args.flash_replay)
        elif args.action == "test":
            from .experiments.search_comparison.evaluate import run_test

            run_test(args.output)
        elif args.action == "export":
            from .experiments.search_comparison.export import export

            export(args.output)
        return
    elif args.command == "flash":
        if args.action == "interactive":
            from .experiments.flash_interface.interactive import run as run_interactive

            run_interactive(args.output, live=args.live, score_only=args.score)
            return
        if args.action == "batched":
            from .experiments.flash_interface.batched import run as run_batched

            run_batched(args.output, args.phase)
            return
        if args.action == "propose":
            from .experiments.flash_interface.batched import propose

            propose(args.output, args.round)
            return
        if args.action == "ablate":
            from .experiments.flash_interface.ablation import run as run_ablation

            run_ablation(args.output)
            return
        from .experiments.flash_interface.contact import check

        result = check(args.replay)
    else:
        protocol_main(args.args)
        return
    print(json.dumps(result, indent=2))


def protocol_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "prepare",
            "search",
            "evaluate",
            "gate-init",
            "gate-select",
            "gate-approve",
            "gate-test",
            "gate-report",
        ],
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument(
        "--source", type=Path, default=DEPLOYMENT_DIR / "control-completion-search-v1"
    )
    parser.add_argument("--objective", choices=["completion", "reward"], default="completion")
    parser.add_argument("--condition", default="crosswind")
    parser.add_argument("--method", choices=["llm", "llm-glm", "scripted"], default="llm")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model")
    parser.add_argument("--input-price", type=float)
    parser.add_argument("--output-price", type=float)
    args = parser.parse_args(argv)
    if args.root is None:
        args.root = DEPLOYMENT_DIR / (
            "control-completion-v1"
            if args.action.startswith("gate-")
            else "control-completion-search-v1"
            if args.objective == "completion"
            else "control-v2"
        )
    try:
        from .experiments.deployment.campaign import (
            Search,
            final_evaluation,
            llm,
            prepare,
            scripted,
        )

        if args.action.startswith("gate-"):
            from . import acceptance

            if args.action == "gate-init":
                result = acceptance.initialize(args.source, args.root)
            elif args.action == "gate-select":
                result = acceptance.select(args.root)
            elif args.action == "gate-approve":
                result = acceptance.approve(args.root)
            elif args.action == "gate-test":
                result = acceptance.test(args.root)
            else:
                result = acceptance.report(args.root)
            if isinstance(result, list):
                result = [
                    {k: r.get(k) for k in ("run", "accepted", "decision_reasons")} for r in result
                ]
            elif "runs" in result and isinstance(result["runs"], list):
                result = [
                    {k: r.get(k) for k in ("run", "accepted", "reason", "reasons")}
                    for r in result["runs"]
                ]
        elif args.action == "prepare":
            result = prepare(args.root, objective=args.objective)
        elif args.action == "search":
            model = args.model or (
                "z-ai/glm-5.3" if args.method == "llm-glm" else "openai/gpt-oss-120b"
            )
            if args.method != "scripted":
                from prime_cli.api.inference import InferenceClient

                client = InferenceClient()
                try:
                    pricing = client.retrieve_model(model)["pricing"]
                finally:
                    client._client.close()
                input_price = (
                    args.input_price
                    if args.input_price is not None
                    else pricing["input_usd_per_mtok"]
                )
                output_price = (
                    args.output_price
                    if args.output_price is not None
                    else pricing["output_usd_per_mtok"]
                )
                if (
                    input_price < pricing["input_usd_per_mtok"]
                    or output_price < pricing["output_usd_per_mtok"]
                ):
                    raise ValueError("Supplied prices understate the current Prime catalog quote")
            search = Search(args.root, args.condition, args.method, args.seed)
            result = (
                scripted(search)
                if args.method == "scripted"
                else llm(search, model, input_price, output_price)
            )
        elif args.action == "evaluate":
            result = final_evaluation(args.root)
        print(json.dumps(result, indent=2))
    except ImportError:
        parser.exit(
            1, "Install policy-surgery[inference,weights] for the controller experiments.\n"
        )
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
