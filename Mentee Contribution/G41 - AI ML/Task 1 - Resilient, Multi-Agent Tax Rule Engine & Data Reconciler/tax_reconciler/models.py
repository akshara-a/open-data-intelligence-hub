from dataclasses import dataclass
from decimal import Decimal
from typing import Tuple


@dataclass(frozen=True)
class AssetInput:
    asset_id: str
    description: str
    placed_in_service_date: str
    cost: Decimal
    region: str
    tax_year: int
    useful_life_years: int
    contextual_overrides: Tuple[Tuple[str, str], ...] = ()
    source: str = ""
    ingestion_path: str = "Alias Cache"


@dataclass(frozen=True)
class DepreciationResult:
    asset: AssetInput
    annual_depreciation: Decimal
    rule_name: str
    rule_source: str
    calculation: str
    formula: str = ""
    rule_engine_path: str = "deterministic"
