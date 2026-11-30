import json
from decimal import Decimal
from pathlib import Path
from typing import List

from .models import DepreciationResult


def result_payload(
    results: List[DepreciationResult],
    explanation: str,
    narrator: str,
    telemetry=None,
    batch_id=None,
) -> dict:
    payload = {
        "schema_version": "1.0",
        "batch_id": batch_id,
        "narrator": narrator,
        "results": [
            {
                "asset_id": result.asset.asset_id,
                "description": result.asset.description,
                "placed_in_service_date": result.asset.placed_in_service_date,
                "cost": _json_value(result.asset.cost),
                "region": result.asset.region,
                "tax_year": result.asset.tax_year,
                "useful_life_years": result.asset.useful_life_years,
                "annual_depreciation": _json_value(result.annual_depreciation),
                "rule_name": result.rule_name,
                "rule_source": result.rule_source,
                "formula": result.formula,
                "calculation": result.calculation,
                "source": result.asset.source,
                "contextual_overrides": dict(result.asset.contextual_overrides),
            }
            for result in results
        ],
        "audit_log": explanation,
    }
    if telemetry is not None:
        payload["telemetry"] = [
            item if isinstance(item, dict) else item.__dict__
            for item in telemetry
        ]
    return payload


def _json_value(value: Decimal) -> str:
    return format(value, "f")


def export_results(
    results: List[DepreciationResult],
    explanation: str,
    narrator: str,
    path: Path,
    telemetry=None,
    batch_id=None,
) -> None:
    payload = result_payload(results, explanation, narrator, telemetry, batch_id)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def audit_report(results, explanation: str, telemetry=None) -> str:
    rows = [
        "# Tax reconciliation audit report",
        "",
        "> Illustrative/provided rules only; verify legal applicability before filing.",
        "",
        explanation,
        "",
        "## Asset provenance and calculations",
        "",
        "| Asset | Source | Cost | Calculation | Depreciation | Rule |",
        "| --- | --- | ---: | --- | ---: | --- |",
    ]
    telemetry_items = telemetry or []
    for index, result in enumerate(results):
        source = result.asset.source or "unspecified"
        item = telemetry_items[index] if index < len(telemetry_items) else None
        if item:
            source += " ({}, {}, {})".format(
                item.ingestion_path,
                item.rule_engine_path,
                item.narrator_path,
            )
        rows.append(
            "| {} | {} | {} | {} | {} | {} |".format(
                result.asset.asset_id,
                source.replace("|", "\\|"),
                result.asset.cost,
                result.calculation.replace("|", "\\|"),
                result.annual_depreciation,
                result.rule_name.replace("|", "\\|"),
            )
        )
    return "\n".join(rows) + "\n"
