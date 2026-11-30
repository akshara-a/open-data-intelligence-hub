import csv
import hashlib
import json
import os
import re
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .llm import LLMRouter
from .models import AssetInput


FIELD_ALIASES = {
    "asset_id": {"asset_id", "asset number", "asset no", "asset tag", "id", "item id"},
    "description": {"description", "asset", "asset description", "item", "equipment name"},
    "placed_in_service_date": {
        "placed_in_service_date",
        "placed in service",
        "in service date",
        "service date",
        "commission date",
        "purchase date",
    },
    "cost": {"cost", "amount", "purchase price", "basis", "asset cost", "capitalized value"},
    "region": {"region", "jurisdiction", "state", "country"},
    "tax_year": {"tax_year", "tax year", "year"},
    "useful_life_years": {
        "useful_life_years",
        "useful life",
        "life years",
        "recovery period",
        "recovery term",
    },
}
REQUIRED_FIELDS = set(FIELD_ALIASES)
VALID_FIELDS = REQUIRED_FIELDS
ALIAS_TO_FIELD = {
    re.sub(r"[\s_-]+", " ", alias.strip().lower()): field
    for field, names in FIELD_ALIASES.items()
    for alias in names
}


class IncompleteAssetError(ValueError):
    pass


def _normalize_header(value: str) -> str:
    return re.sub(r"[\s_-]+", " ", value.strip().lower())


def _json_from_response(text: str) -> dict:
    candidate = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", candidate, re.DOTALL | re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1).strip()
    payload = json.loads(candidate)
    if not isinstance(payload, dict):
        raise ValueError("model response must be a JSON object")
    return payload


class AISchemaContextResolver:
    """Maps unfamiliar schemas and extracts context; no endpoint is used unless configured."""

    def __init__(
        self,
        cache_path: Path = Path(".schema_cache.json"),
        router: Optional[LLMRouter] = None,
    ) -> None:
        self.cache_path = Path(cache_path)
        self.router = router or LLMRouter.from_environment()
        self.chaos_mode = False

    def set_chaos_mode(self, enabled: bool) -> None:
        self.chaos_mode = enabled

    def _read_cache(self) -> dict:
        if not self.cache_path.exists():
            return {}
        with self.cache_path.open("r", encoding="utf-8") as stream:
            cache = json.load(stream)
        if not isinstance(cache, dict):
            raise ValueError("{} must contain a JSON object".format(self.cache_path))
        return cache

    def _write_cache(self, cache: dict) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.cache_path.with_name(self.cache_path.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(cache, stream, indent=2, sort_keys=True)
            stream.write("\n")
        temporary.replace(self.cache_path)

    @staticmethod
    def _fingerprint(headers: Sequence[str]) -> str:
        normalized = [_normalize_header(header) for header in headers]
        encoded = json.dumps(normalized, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _validate_mapping(headers: Sequence[str], mapping: object) -> Dict[str, str]:
        if not isinstance(mapping, dict):
            raise ValueError("schema mapping must be a JSON object")
        header_by_normalized = {_normalize_header(header): header for header in headers}
        result: Dict[str, str] = {}
        used_fields = set()
        for raw_header, raw_field in mapping.items():
            if not isinstance(raw_header, str) or not isinstance(raw_field, str):
                continue
            actual_header = header_by_normalized.get(_normalize_header(raw_header))
            field = raw_field.strip().lower()
            if actual_header is None or field not in VALID_FIELDS or field in used_fields:
                continue
            result[actual_header] = field
            used_fields.add(field)
        return result

    @staticmethod
    def _regex_mapping(headers: Sequence[str]) -> Dict[str, str]:
        mapping = {}
        patterns = {
            "asset_id": r"\b(asset|item).*(id|number|no)\b|\b(id|number|no)\b",
            "description": r"\b(description|asset name|item name)\b",
            "placed_in_service_date": r"\b(in service|service|acquired|purchase).*(date)\b|\bdate\b",
            "cost": r"\b(cost|amount|price|basis|value)\b",
            "region": r"\b(region|jurisdiction|state|country)\b",
            "tax_year": r"\btax year\b|\byear\b",
            "useful_life_years": r"\b(useful|recovery|life).*(life|period|year|years)\b",
        }
        used = set()
        for header in headers:
            normalized = _normalize_header(header)
            if normalized in ALIAS_TO_FIELD:
                continue
            for field, pattern in patterns.items():
                if field not in used and re.search(pattern, normalized):
                    mapping[header] = field
                    used.add(field)
                    break
        return mapping

    def resolve_headers(
        self,
        headers: Sequence[str],
        first_rows: Sequence[Mapping[str, object]],
    ) -> Tuple[Dict[str, str], str]:
        mapping = {
            header: ALIAS_TO_FIELD[_normalize_header(header)]
            for header in headers
            if _normalize_header(header) in ALIAS_TO_FIELD
        }
        unique_mapping = {}
        for header in headers:
            field = mapping.get(header)
            if field and field not in unique_mapping.values():
                unique_mapping[header] = field
        mapping = unique_mapping
        unknown = [header for header in headers if header not in mapping]
        if not unknown:
            return mapping, "Alias Cache"

        fingerprint = self._fingerprint(headers)
        cache = self._read_cache()
        cached = cache.get(fingerprint)
        if (
            isinstance(cached, dict)
            and isinstance(cached.get("headers"), list)
            and [_normalize_header(str(header)) for header in cached["headers"]]
            == [_normalize_header(header) for header in headers]
        ):
            cached_mapping = self._validate_mapping(headers, cached.get("mapping"))
            mapping.update(
                {
                    key: value
                    for key, value in cached_mapping.items()
                    if key not in mapping and value not in mapping.values()
                }
            )
            if REQUIRED_FIELDS.issubset(set(mapping.values())):
                return mapping, "Alias Cache"

        preview = {
            "headers": list(headers),
            "first_rows": [
                {str(key): value for key, value in row.items()}
                for row in first_rows[:3]
            ],
        }
        prompt = json.dumps(preview, ensure_ascii=False, default=str)
        system_prompt = (
            "Map source column names to only these canonical fields: "
            + ", ".join(sorted(VALID_FIELDS))
            + ". Return JSON only: {\"mapping\":{\"source header\":\"canonical_field\"}}. "
              "Ignore values that are ambiguous. This is financial input; do not infer missing data."
        )
        reply = self.router.generate(prompt, system_prompt, chaos=self.chaos_mode)
        path = reply.path
        if reply.text:
            try:
                generated = _json_from_response(reply.text)
                llm_mapping = self._validate_mapping(headers, generated.get("mapping"))
                mapping.update(
                    {
                        key: value
                        for key, value in llm_mapping.items()
                        if key not in mapping and value not in mapping.values()
                    }
                )
            except (ValueError, TypeError, json.JSONDecodeError):
                local_reply = (
                    self.router.generate(
                        prompt,
                        system_prompt,
                        chaos=self.chaos_mode,
                        local_only=True,
                    )
                    if reply.path == "Cloud LLM"
                    else reply
                )
                try:
                    generated = _json_from_response(local_reply.text or "")
                    llm_mapping = self._validate_mapping(headers, generated.get("mapping"))
                    mapping.update(
                        {
                            key: value
                            for key, value in llm_mapping.items()
                            if key not in mapping and value not in mapping.values()
                        }
                    )
                    path = local_reply.path
                except (ValueError, TypeError, json.JSONDecodeError):
                    mapping.update(self._regex_mapping(unknown))
                    path = "Deterministic regex"
        else:
            mapping.update(self._regex_mapping(unknown))
            path = "Deterministic regex"

        if REQUIRED_FIELDS.issubset(set(mapping.values())):
            cache[fingerprint] = {"headers": list(headers), "mapping": mapping}
            self._write_cache(cache)
        return mapping, path

    def resolve_email(self, text: str) -> Tuple[dict, str]:
        system_prompt = (
            "Extract only explicitly stated tax asset fields and contextual overrides. "
            "Return JSON only with shape {\"asset\":{...},\"contextual_overrides\":{...}}. "
            "Allowed asset keys: asset_id, description, placed_in_service_date, cost, region, "
            "tax_year, useful_life_years. Allowed context: bonus_depreciation_rate, "
            "applicable_quarter. Do not infer legal rules or missing values."
        )
        reply = self.router.generate(text, system_prompt, chaos=self.chaos_mode)
        if not reply.text:
            return {}, "Deterministic regex"
        try:
            payload = _json_from_response(reply.text)
        except (ValueError, TypeError, json.JSONDecodeError):
            if reply.path != "Cloud LLM":
                return {}, "Deterministic regex"
            local_reply = self.router.generate(
                text,
                system_prompt,
                chaos=self.chaos_mode,
                local_only=True,
            )
            if not local_reply.text:
                return {}, "Deterministic regex"
            try:
                payload = _json_from_response(local_reply.text)
            except (ValueError, TypeError, json.JSONDecodeError):
                return {}, "Deterministic regex"
            return payload, local_reply.path
        return payload, reply.path


def _canonicalize(
    row: Mapping[str, object],
    source: str,
    column_mapping: Optional[Mapping[str, str]] = None,
    ingestion_path: str = "Alias Cache",
    contextual_overrides: Optional[Mapping[str, str]] = None,
) -> AssetInput:
    values: Dict[str, str] = {}
    mapping = column_mapping or {
        key: ALIAS_TO_FIELD[_normalize_header(key)]
        for key in row
        if key is not None and _normalize_header(key) in ALIAS_TO_FIELD
    }
    for key, value in row.items():
        if key is not None:
            field = mapping.get(key)
            if field and value is not None and str(value).strip():
                values[field] = str(value).strip()

    missing = sorted(REQUIRED_FIELDS - values.keys())
    if missing:
        raise IncompleteAssetError(
            "{}: missing required fields: {}".format(source, ", ".join(missing))
        )

    try:
        cost_text = values["cost"].replace("$", "").replace(",", "").strip()
        cost = Decimal(cost_text)
        tax_year = int(values["tax_year"])
        useful_life_years = int(values["useful_life_years"])
    except (ValueError, ArithmeticError) as error:
        raise ValueError("{}: invalid cost, tax_year, or useful_life_years".format(source)) from error

    if not cost.is_finite() or cost <= 0:
        raise ValueError("{}: cost must be a positive finite number".format(source))
    if useful_life_years <= 0:
        raise ValueError("{}: useful_life_years must be a positive integer".format(source))
    try:
        parsed_date = date.fromisoformat(values["placed_in_service_date"])
    except ValueError as error:
        raise ValueError("{}: placed_in_service_date must use YYYY-MM-DD".format(source)) from error
    if parsed_date.isoformat() != values["placed_in_service_date"]:
        raise ValueError("{}: placed_in_service_date must use YYYY-MM-DD".format(source))
    if not values["asset_id"] or not values["description"] or not values["region"]:
        raise ValueError("{}: asset_id, description, and region cannot be blank".format(source))
    for key, value in (contextual_overrides or {}).items():
        if key == "bonus_depreciation_rate":
            try:
                rate = Decimal(value)
            except ArithmeticError as error:
                raise ValueError("{}: invalid bonus_depreciation_rate".format(source)) from error
            if not rate.is_finite() or not Decimal(0) <= rate <= Decimal(1):
                raise ValueError("{}: bonus_depreciation_rate must be between 0 and 1".format(source))
        elif key == "applicable_quarter" and value not in {"1", "2", "3", "4"}:
            raise ValueError("{}: applicable_quarter must be 1 through 4".format(source))

    return AssetInput(
        asset_id=values["asset_id"],
        description=values["description"],
        placed_in_service_date=values["placed_in_service_date"],
        cost=cost,
        region=values["region"],
        tax_year=tax_year,
        useful_life_years=useful_life_years,
        contextual_overrides=tuple(sorted((contextual_overrides or {}).items())),
        source=source,
        ingestion_path=ingestion_path,
    )


class EmailContextOnlyError(ValueError):
    def __init__(self, source: str, contextual_overrides: Mapping[str, str], ingestion_path: str) -> None:
        super().__init__("{}: email contains context but no asset record".format(source))
        self.contextual_overrides = dict(contextual_overrides)
        self.ingestion_path = ingestion_path


def _validated_context(context: Mapping[str, object], source: str) -> Dict[str, str]:
    result = {}
    for key, raw_value in context.items():
        if key == "bonus_depreciation_rate":
            try:
                rate = Decimal(str(raw_value))
            except (ArithmeticError, ValueError) as error:
                raise ValueError("{}: invalid bonus_depreciation_rate".format(source)) from error
            if not rate.is_finite() or not Decimal(0) <= rate <= Decimal(1):
                raise ValueError("{}: bonus_depreciation_rate must be between 0 and 1".format(source))
            result[key] = str(rate)
        elif key == "applicable_quarter":
            quarter = str(raw_value).strip()
            if quarter not in {"1", "2", "3", "4"}:
                raise ValueError("{}: applicable_quarter must be 1 through 4".format(source))
            result[key] = quarter
    return result


def _table_assets(
    headers: Sequence[str],
    rows: Sequence[Mapping[str, object]],
    source: str,
    resolver: AISchemaContextResolver,
) -> List[AssetInput]:
    mapping, path = resolver.resolve_headers(headers, rows[:3])
    if not REQUIRED_FIELDS.issubset(set(mapping.values())):
        missing = sorted(REQUIRED_FIELDS - set(mapping.values()))
        raise ValueError("{}: unable to map required fields: {}".format(source, ", ".join(missing)))
    assets = [
        _canonicalize(row, "{} row {}".format(source, row_number), mapping, path)
        for row_number, row in enumerate(rows, start=2)
    ]
    if not assets:
        raise ValueError("{}: input contains no asset rows".format(source))
    return assets


def parse_csv(path: Path, resolver: Optional[AISchemaContextResolver] = None) -> List[AssetInput]:
    resolver = resolver or AISchemaContextResolver(
        Path(os.environ.get("TAX_SCHEMA_CACHE", ".schema_cache.json"))
    )
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError("{}: CSV has no header row".format(path))
        rows = list(reader)
    return _table_assets(reader.fieldnames, rows, path.name, resolver)


def parse_xlsx(path: Path, resolver: Optional[AISchemaContextResolver] = None) -> List[AssetInput]:
    try:
        from openpyxl import load_workbook
    except ImportError as error:
        raise ValueError(
            "Excel input requires optional dependency openpyxl; install it with "
            "`python -m pip install openpyxl`"
        ) from error
    resolver = resolver or AISchemaContextResolver(
        Path(os.environ.get("TAX_SCHEMA_CACHE", ".schema_cache.json"))
    )
    workbook = load_workbook(str(path), read_only=True, data_only=True)
    try:
        sheet = workbook.active
        iterator = sheet.iter_rows(values_only=True)
        header_values = next(iterator, None)
        if not header_values:
            raise ValueError("{}: worksheet has no header row".format(path))
        headers = [str(value).strip() if value is not None else "" for value in header_values]
        rows = [
            {headers[index]: value for index, value in enumerate(values) if index < len(headers)}
            for values in iterator
            if any(value is not None for value in values)
        ]
    finally:
        workbook.close()
    if any(not header for header in headers):
        raise ValueError("{}: Excel header cells cannot be blank".format(path))
    return _table_assets(headers, rows, path.name, resolver)


EMAIL_LABELS = {
    "asset id": "asset_id",
    "asset number": "asset_id",
    "description": "description",
    "asset": "description",
    "placed in service date": "placed_in_service_date",
    "in service date": "placed_in_service_date",
    "cost": "cost",
    "purchase price": "cost",
    "region": "region",
    "jurisdiction": "region",
    "tax year": "tax_year",
    "useful life years": "useful_life_years",
    "useful life": "useful_life_years",
    "recovery period": "useful_life_years",
}


def extract_context_overrides(text: str) -> Dict[str, str]:
    overrides: Dict[str, str] = {}
    bonus = re.search(
        r"(?:(\d+(?:\.\d+)?)\s*%\s*(?:bonus\s+)?depreciation|"
        r"bonus\s+depreciation(?:\s+of)?\s+(\d+(?:\.\d+)?)\s*%)",
        text,
        re.IGNORECASE,
    )
    if bonus:
        percentage = Decimal(bonus.group(1) or bonus.group(2)) / Decimal(100)
        if Decimal(0) <= percentage <= Decimal(1):
            overrides["bonus_depreciation_rate"] = str(percentage)
    quarter = re.search(r"\bQ([1-4])\b", text, re.IGNORECASE)
    if quarter:
        overrides["applicable_quarter"] = quarter.group(1)
    return overrides


def _email_fields(text: str) -> Dict[str, str]:
    values: Dict[str, str] = {}
    for line in text.splitlines():
        match = re.match(r"\s*([^:]+):\s*(.*?)\s*$", line)
        if match:
            field = EMAIL_LABELS.get(_normalize_header(match.group(1)))
            if field:
                values[field] = match.group(2)
    return values


def parse_email(
    text: str,
    source: str = "email",
    resolver: Optional[AISchemaContextResolver] = None,
) -> AssetInput:
    resolver = resolver or AISchemaContextResolver(
        Path(os.environ.get("TAX_SCHEMA_CACHE", ".schema_cache.json"))
    )
    overrides = extract_context_overrides(text)
    values: Dict[str, object] = _email_fields(text)
    path = "Alias Cache" if REQUIRED_FIELDS.issubset(values.keys()) else "Deterministic regex"
    if not REQUIRED_FIELDS.issubset(values.keys()):
        structured, path = resolver.resolve_email(text)
        asset = structured.get("asset", {})
        if isinstance(asset, dict):
            values.update(asset)
        structured_context = structured.get("contextual_overrides", {})
        if isinstance(structured_context, dict):
            overrides.update(_validated_context(structured_context, source))
    if not REQUIRED_FIELDS.issubset(values.keys()) and not values.get("asset_id") and overrides:
        raise EmailContextOnlyError(source, overrides, path)
    if "tax_year" not in values and "placed_in_service_date" in values:
        values["tax_year"] = str(values["placed_in_service_date"])[:4]
    return _canonicalize(values, source, ingestion_path=path, contextual_overrides=overrides)


def _merge_overrides(
    asset: AssetInput,
    context: Mapping[str, str],
    context_path: str = "Deterministic regex",
) -> AssetInput:
    overrides = dict(asset.contextual_overrides)
    overrides.update(context)
    return AssetInput(
        asset_id=asset.asset_id,
        description=asset.description,
        placed_in_service_date=asset.placed_in_service_date,
        cost=asset.cost,
        region=asset.region,
        tax_year=asset.tax_year,
        useful_life_years=asset.useful_life_years,
        contextual_overrides=tuple(sorted(overrides.items())),
        source=asset.source,
        ingestion_path=(
            context_path
            if context_path in {"Cloud LLM", "Ollama"}
            else asset.ingestion_path
        ),
    )


class IngestionAgent:
    def __init__(self, resolver: Optional[AISchemaContextResolver] = None) -> None:
        self.resolver = resolver or AISchemaContextResolver(
            Path(os.environ.get("TAX_SCHEMA_CACHE", ".schema_cache.json"))
        )

    def set_chaos_mode(self, enabled: bool) -> None:
        self.resolver.set_chaos_mode(enabled)

    def ingest(self, paths: Iterable[Path]) -> List[AssetInput]:
        assets: List[AssetInput] = []
        contextual_emails = []
        for path in paths:
            suffix = path.suffix.lower()
            if suffix == ".csv":
                assets.extend(parse_csv(path, self.resolver))
            elif suffix == ".xlsx":
                assets.extend(parse_xlsx(path, self.resolver))
            elif suffix in {".txt", ".eml"}:
                text = path.read_text(encoding="utf-8")
                try:
                    assets.append(parse_email(text, path.name, self.resolver))
                except EmailContextOnlyError as error:
                    contextual_emails.append(
                        (text, error.contextual_overrides, error.ingestion_path)
                    )
            else:
                raise ValueError(
                    "{}: unsupported input type; use .csv, .xlsx, .txt, or .eml".format(path)
                )
        if not assets:
            raise ValueError("provide at least one asset input file")
        for text, context, context_path in contextual_emails:
            quarter = context.get("applicable_quarter")
            asset_ids = {
                asset.asset_id
                for asset in assets
                if re.search(r"\b{}\b".format(re.escape(asset.asset_id)), text, re.IGNORECASE)
            }
            for index, asset in enumerate(assets):
                month = int(asset.placed_in_service_date[5:7])
                asset_quarter = (month - 1) // 3 + 1
                matches_quarter = quarter is None or str(asset_quarter) == quarter
                matches_asset = not asset_ids or asset.asset_id in asset_ids
                if matches_quarter and matches_asset:
                    assets[index] = _merge_overrides(asset, context, context_path)
        return assets
