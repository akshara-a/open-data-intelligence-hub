from __future__ import annotations

import csv
import json
import urllib.request
from datetime import date
from pathlib import Path
from typing import Iterable

import joblib


STANDARD_FIELDS = (
    "asset_name",
    "asset_value",
    "purchase_date",
    "asset_category",
    "region",
    "quantity",
    "useful_life_years",
)


def parse_money(value: object) -> float:
    cleaned = str(value).strip().replace(",", "").replace("$", "").replace("Rs.", "").replace("₹", "")
    return float(cleaned)


class IngestionAgent:
    def __init__(self, model_path: Path):
        self.model = joblib.load(model_path)

    def normalize_csv(self, input_path: Path) -> list[dict]:
        normalized = []
        with input_path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            for source_row in reader:
                output = {}
                for raw_name, raw_value in source_row.items():
                    canonical = self.model.predict([raw_name])[0]
                    confidence = max(self.model.predict_proba([raw_name])[0])
                    if canonical in STANDARD_FIELDS and confidence >= 0.35:
                        output[canonical] = raw_value

                output["asset_name"] = output.get("asset_name") or output.get("description") or "Unknown asset"
                output["asset_value"] = parse_money(output.get("asset_value", 0))
                output["purchase_date"] = str(output.get("purchase_date") or date.today().isoformat())
                output["asset_category"] = str(output.get("asset_category") or "straight_line").lower()
                output["region"] = str(output.get("region") or "IN").upper()
                output["quantity"] = int(float(output.get("quantity") or 1))
                output["useful_life_years"] = int(float(output.get("useful_life_years") or 5))
                normalized.append(output)
        return normalized


class ReasoningAgent:
    def __init__(self, rules_path: Path):
        self.rules = json.loads(rules_path.read_text(encoding="utf-8"))

    def calculate(self, assets: Iterable[dict]) -> list[dict]:
        results = []
        for asset in assets:
            region_rules = self.rules.get(asset["region"], self.rules["IN"])
            rule = region_rules.get(asset["asset_category"], region_rules["straight_line"])
            life_years = rule["life_years"]
            annual_depreciation = asset["asset_value"] * asset["quantity"] / life_years
            deduction = annual_depreciation * rule["max_deduction_ratio"]
            results.append({
                **asset,
                "rule_life_years": life_years,
                "annual_depreciation": round(deduction, 2),
                "net_asset_value": round(asset["asset_value"] * asset["quantity"] - deduction, 2),
            })
        return results


class SupervisorAgent:
    def __init__(self, ingestion: IngestionAgent, reasoning: ReasoningAgent):
        self.ingestion = ingestion
        self.reasoning = reasoning

    def run(self, input_path: Path, audit_path: Path, export_path: Path) -> dict:
        try:
            assets = self.ingestion.normalize_csv(input_path)
        except (FileNotFoundError, csv.Error, ValueError) as exc:
            raise RuntimeError(f"Ingestion failed: {exc}") from exc

        try:
            results = self.reasoning.calculate(assets)
        except (KeyError, ValueError, ZeroDivisionError) as exc:
            raise RuntimeError(f"Tax calculation failed: {exc}") from exc

        audit_lines = ["Tax reconciliation audit", "=" * 25]
        for item in results:
            audit_lines.append(
                f"{item['asset_name']}: value={item['asset_value']} x quantity={item['quantity']} "
                f"/ life={item['rule_life_years']} * ratio={item['region']} rule "
                f"= annual depreciation {item['annual_depreciation']}; "
                f"net value={item['net_asset_value']}."
            )

        export_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        with export_path.open("w", newline="", encoding="utf-8") as handle:
            if results:
                writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
                writer.writeheader()
                writer.writerows(results)
        audit_path.write_text("\n".join(audit_lines), encoding="utf-8")
        return {"records": len(results), "export": str(export_path), "audit": str(audit_path)}


def cloud_fallback_probe(endpoint: str, timeout_seconds: float = 2.0) -> bool:
    """Optional cloud probe. No external package or credentials are required."""
    if not endpoint:
        return False
    try:
        request = urllib.request.Request(endpoint, method="HEAD")
        with urllib.request.urlopen(request, timeout=timeout_seconds):
            return True
    except Exception:
        return False
