import argparse
import os
import sqlite3
import sys
from pathlib import Path
from typing import List, Optional

from .agents import SupervisorAgent
from .export import export_results
from .ingestion import AISchemaContextResolver, IngestionAgent
from .llm import LLMRouter
from .rules import DemoRuleProvider, JsonRuleProvider, NeuroSymbolicRuleProvider
from .supervisor import StatefulSupervisor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Normalize asset data and calculate illustrative depreciation amounts."
    )
    parser.add_argument("--input", action="append", required=True, help="Input .csv, .txt, or .eml file; repeatable")
    parser.add_argument("--output", default="tax-reconciliation.json", help="Output JSON path")
    parser.add_argument("--rules-file", help="Optional JSON rate map; omit to use non-filing demo rules")
    parser.add_argument("--timeout", type=float, default=10.0, help="Narration request timeout in seconds")
    parser.add_argument(
        "--state-db",
        default=os.environ.get("TAX_STATE_DB"),
        help=(
            "Use SQLite checkpointing at this path (legacy/local mode). "
            "Without this option, MySQL is the default."
        ),
    )
    parser.add_argument("--chaos", action="store_true", help="Simulate cloud failure for resilience testing")
    parser.add_argument(
        "--chaos-after",
        type=int,
        default=0,
        help="Start simulated failure after this many assets (0 means before the batch)",
    )
    parser.add_argument(
        "--neuro-symbolic",
        action="store_true",
        help="Allow configured LLMs to propose a restricted arithmetic formula",
    )
    parser.add_argument(
        "--rule-context-file",
        help="User-reviewed tax rule documentation provided to the formula proposer",
    )
    parser.add_argument(
        "--schema-cache",
        default=os.environ.get("TAX_SCHEMA_CACHE", ".schema_cache.json"),
        help="JSON cache path for schema mappings",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.timeout <= 0:
            raise ValueError("--timeout must be greater than zero")
        if args.chaos_after < 0:
            raise ValueError("--chaos-after cannot be negative")
        base_provider = JsonRuleProvider(Path(args.rules_file)) if args.rules_file else DemoRuleProvider()
        rule_context = (
            Path(args.rule_context_file).read_text(encoding="utf-8")
            if args.rule_context_file
            else ""
        )
        provider = base_provider
        if args.neuro_symbolic or args.rule_context_file:
            provider = NeuroSymbolicRuleProvider(
                base_provider,
                rule_context,
                LLMRouter.from_environment(args.timeout),
            )
        ingestion = IngestionAgent(
            AISchemaContextResolver(
                Path(args.schema_cache),
                LLMRouter.from_environment(args.timeout),
            )
        )
        supervisor = StatefulSupervisor(
            Path(args.state_db) if args.state_db else None,
            ingestion_agent=ingestion,
            narrator=SupervisorAgent.from_environment(args.timeout),
        )
        run = supervisor.run_files(
            [Path(value) for value in args.input],
            provider,
            chaos_mode=args.chaos,
            chaos_after=args.chaos_after,
        )
        export_results(
            run.results,
            run.audit_log,
            run.narrator_path,
            Path(args.output),
            telemetry=run.telemetry,
            batch_id=run.batch_id,
        )
    except (OSError, ValueError, ArithmeticError, sqlite3.Error, RuntimeError) as error:
        print("tax-reconciler: {}".format(error), file=sys.stderr)
        return 2
    print("Wrote {} assets to {}".format(len(run.results), args.output))
    return 0
