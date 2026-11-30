import hashlib
import json
import os
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from .agents import ReasoningAgent, SupervisorAgent
from .ingestion import IngestionAgent
from .models import AssetInput, DepreciationResult
from .rules import TaxRuleProvider


@dataclass(frozen=True)
class AssetTelemetry:
    asset_id: str
    source: str
    ingestion_path: str
    rule_engine_path: str
    narrator_path: str
    latency_ms: float
    chaos_triggered: bool


@dataclass(frozen=True)
class PipelineRun:
    batch_id: str
    results: List[DepreciationResult]
    telemetry: List[AssetTelemetry]
    audit_log: str
    narrator_path: str
    audit_entries: List[str]


ProgressCallback = Callable[[int, int, AssetTelemetry], None]


def _asset_to_dict(asset: AssetInput) -> dict:
    return {
        "asset_id": asset.asset_id,
        "description": asset.description,
        "placed_in_service_date": asset.placed_in_service_date,
        "cost": str(asset.cost),
        "region": asset.region,
        "tax_year": asset.tax_year,
        "useful_life_years": asset.useful_life_years,
        "contextual_overrides": dict(asset.contextual_overrides),
        "source": asset.source,
        "ingestion_path": asset.ingestion_path,
    }


def _asset_from_dict(payload: dict) -> AssetInput:
    return AssetInput(
        asset_id=payload["asset_id"],
        description=payload["description"],
        placed_in_service_date=payload["placed_in_service_date"],
        cost=Decimal(payload["cost"]),
        region=payload["region"],
        tax_year=int(payload["tax_year"]),
        useful_life_years=int(payload["useful_life_years"]),
        contextual_overrides=tuple(sorted(payload.get("contextual_overrides", {}).items())),
        source=payload.get("source", ""),
        ingestion_path=payload.get("ingestion_path", "Alias Cache"),
    )


def _result_to_dict(result: DepreciationResult) -> dict:
    return {
        "asset": _asset_to_dict(result.asset),
        "annual_depreciation": str(result.annual_depreciation),
        "rule_name": result.rule_name,
        "rule_source": result.rule_source,
        "calculation": result.calculation,
        "formula": result.formula,
        "rule_engine_path": result.rule_engine_path,
    }


def _result_from_dict(payload: dict) -> DepreciationResult:
    return DepreciationResult(
        asset=_asset_from_dict(payload["asset"]),
        annual_depreciation=Decimal(payload["annual_depreciation"]),
        rule_name=payload["rule_name"],
        rule_source=payload["rule_source"],
        calculation=payload["calculation"],
        formula=payload.get("formula", ""),
        rule_engine_path=payload.get("rule_engine_path", "deterministic"),
    )


def _telemetry_to_dict(telemetry: AssetTelemetry) -> dict:
    return asdict(telemetry)


def _telemetry_from_dict(payload: dict) -> AssetTelemetry:
    return AssetTelemetry(**payload)


class SQLiteCheckpointer:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS asset_checkpoints (
                    batch_id TEXT NOT NULL,
                    asset_key TEXT NOT NULL,
                    asset_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result_json TEXT,
                    telemetry_json TEXT,
                    audit_log TEXT,
                    PRIMARY KEY (batch_id, asset_key)
                )
                """
            )

    @contextmanager
    def _connection(self):
        connection = sqlite3.connect(str(self.path))
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def prepare(self, batch_id: str, assets: List[AssetInput]) -> None:
        with self._connection() as connection:
            for index, asset in enumerate(assets):
                connection.execute(
                    """
                    INSERT OR IGNORE INTO asset_checkpoints
                    (batch_id, asset_key, asset_json, status)
                    VALUES (?, ?, ?, 'pending')
                    """,
                    (batch_id, str(index), json.dumps(_asset_to_dict(asset), sort_keys=True)),
                )

    def completed(self, batch_id: str) -> Dict[str, Tuple[DepreciationResult, AssetTelemetry, str]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT asset_key, result_json, telemetry_json, audit_log
                FROM asset_checkpoints
                WHERE batch_id = ? AND status = 'complete'
                """,
                (batch_id,),
            ).fetchall()
        return {
            key: (
                _result_from_dict(json.loads(result_json)),
                _telemetry_from_dict(json.loads(telemetry_json)),
                audit_log or "",
            )
            for key, result_json, telemetry_json, audit_log in rows
        }

    def save_completed(
        self,
        batch_id: str,
        asset_key: str,
        result: DepreciationResult,
        telemetry: AssetTelemetry,
        audit_log: str,
    ) -> None:
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE asset_checkpoints
                SET status = 'complete', result_json = ?, telemetry_json = ?, audit_log = ?
                WHERE batch_id = ? AND asset_key = ?
                """,
                (
                    json.dumps(_result_to_dict(result), sort_keys=True),
                    json.dumps(_telemetry_to_dict(telemetry), sort_keys=True),
                    audit_log,
                    batch_id,
                    asset_key,
                ),
            )
            if cursor.rowcount != 1:
                raise RuntimeError("asset checkpoint disappeared during processing")


class MySQLCheckpointer:
    def __init__(
        self,
        connection_options: Optional[dict] = None,
        connect_factory=None,
    ) -> None:
        options = dict(connection_options or {})
        self.database = options.pop("database", os.environ.get("MYSQL_DATABASE", "tax_reconciler"))
        options.setdefault("host", os.environ.get("MYSQL_HOST", "127.0.0.1"))
        options.setdefault("port", int(os.environ.get("MYSQL_PORT", "3306")))
        options.setdefault("user", os.environ.get("MYSQL_USER", "root"))
        options.setdefault("password", os.environ.get("MYSQL_PASSWORD", ""))
        options.setdefault("connection_timeout", int(os.environ.get("MYSQL_CONNECT_TIMEOUT", "5")))
        options.setdefault("charset", "utf8mb4")
        options.setdefault("use_unicode", True)
        if not self.database.replace("_", "").isalnum():
            raise ValueError("MYSQL_DATABASE must contain only letters, numbers, and underscores")
        self.connection_options = options
        self.connector_error = RuntimeError
        if connect_factory is None:
            try:
                import mysql.connector
            except ImportError as error:
                raise RuntimeError(
                    "MySQL checkpointing requires mysql-connector-python. "
                    "Install dependencies with `python -m pip install -r requirements.txt`."
                ) from error
            connect_factory = mysql.connector.connect
            self.connector_error = mysql.connector.Error
        self.connect_factory = connect_factory
        try:
            with self._connection() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        CREATE TABLE IF NOT EXISTS asset_checkpoints (
                            batch_id CHAR(64) NOT NULL,
                            asset_key VARCHAR(32) NOT NULL,
                            asset_json LONGTEXT NOT NULL,
                            status VARCHAR(16) NOT NULL,
                            result_json LONGTEXT NULL,
                            telemetry_json LONGTEXT NULL,
                            audit_log LONGTEXT NULL,
                            PRIMARY KEY (batch_id, asset_key)
                        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
                        """
                    )
        except self.connector_error as error:
            raise RuntimeError(
                "Unable to initialize MySQL checkpointing for database {!r} on {}:{}: {}. "
                "Create the database and verify MYSQL_HOST, MYSQL_PORT, MYSQL_USER, "
                "MYSQL_PASSWORD, and MYSQL_DATABASE.".format(
                    self.database,
                    self.connection_options.get("host"),
                    self.connection_options.get("port"),
                    error,
                )
            ) from error

    @classmethod
    def from_environment(cls) -> "MySQLCheckpointer":
        return cls()

    @contextmanager
    def _connection(self):
        connection = self.connect_factory(
            database=self.database,
            **self.connection_options
        )
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def prepare(self, batch_id: str, assets: List[AssetInput]) -> None:
        with self._connection() as connection:
            with connection.cursor() as cursor:
                for index, asset in enumerate(assets):
                    cursor.execute(
                        """
                        INSERT IGNORE INTO asset_checkpoints
                        (batch_id, asset_key, asset_json, status)
                        VALUES (%s, %s, %s, 'pending')
                        """,
                        (
                            batch_id,
                            str(index),
                            json.dumps(_asset_to_dict(asset), sort_keys=True),
                        ),
                    )

    def completed(self, batch_id: str) -> Dict[str, Tuple[DepreciationResult, AssetTelemetry, str]]:
        with self._connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT asset_key, result_json, telemetry_json, audit_log
                    FROM asset_checkpoints
                    WHERE batch_id = %s AND status = 'complete'
                    """,
                    (batch_id,),
                )
                rows = cursor.fetchall()
        return {
            key: (
                _result_from_dict(json.loads(result_json)),
                _telemetry_from_dict(json.loads(telemetry_json)),
                audit_log or "",
            )
            for key, result_json, telemetry_json, audit_log in rows
        }

    def save_completed(
        self,
        batch_id: str,
        asset_key: str,
        result: DepreciationResult,
        telemetry: AssetTelemetry,
        audit_log: str,
    ) -> None:
        with self._connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE asset_checkpoints
                    SET status = 'complete', result_json = %s, telemetry_json = %s, audit_log = %s
                    WHERE batch_id = %s AND asset_key = %s
                    """,
                    (
                        json.dumps(_result_to_dict(result), sort_keys=True),
                        json.dumps(_telemetry_to_dict(telemetry), sort_keys=True),
                        audit_log,
                        batch_id,
                        asset_key,
                    ),
                )
                if cursor.rowcount != 1:
                    raise RuntimeError("asset checkpoint disappeared during processing")


class StatefulSupervisor:
    """Orchestrates agents and checkpoints each normalized asset before calculation."""

    def __init__(
        self,
        state_path: Optional[Path] = None,
        ingestion_agent: Optional[IngestionAgent] = None,
        narrator: Optional[SupervisorAgent] = None,
        checkpointer=None,
    ) -> None:
        if checkpointer is not None:
            self.checkpointer = checkpointer
        elif state_path is not None:
            self.checkpointer = SQLiteCheckpointer(state_path)
        else:
            self.checkpointer = MySQLCheckpointer.from_environment()
        self.ingestion_agent = ingestion_agent or IngestionAgent()
        self.narrator = narrator or SupervisorAgent.from_environment()

    @staticmethod
    def _batch_id(
        assets: List[AssetInput],
        provider: TaxRuleProvider,
        chaos_mode: bool,
        chaos_after: int,
    ) -> str:
        fingerprint = getattr(provider, "fingerprint", None)
        provider_signature = fingerprint() if callable(fingerprint) else type(provider).__name__
        payload = {
            "assets": [_asset_to_dict(asset) for asset in assets],
            "provider": provider_signature,
            "chaos_mode": chaos_mode,
            "chaos_after": chaos_after,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()

    def run_files(
        self,
        paths: Iterable[Path],
        provider: TaxRuleProvider,
        chaos_mode: Optional[bool] = None,
        chaos_after: int = 0,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> PipelineRun:
        if chaos_after < 0:
            raise ValueError("chaos_after cannot be negative")
        chaos = (
            os.environ.get("CHAOS_MODE") == "1"
            if chaos_mode is None
            else chaos_mode or os.environ.get("CHAOS_MODE") == "1"
        )
        self.ingestion_agent.set_chaos_mode(chaos and chaos_after == 0)
        started = time.perf_counter()
        assets = self.ingestion_agent.ingest(paths)
        ingestion_ms = (time.perf_counter() - started) * 1000
        return self.run_assets(
            assets,
            provider,
            chaos_mode=chaos,
            chaos_after=chaos_after,
            ingestion_ms=ingestion_ms,
            progress_callback=progress_callback,
        )

    def run_assets(
        self,
        assets: List[AssetInput],
        provider: TaxRuleProvider,
        chaos_mode: Optional[bool] = None,
        chaos_after: int = 0,
        ingestion_ms: float = 0.0,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> PipelineRun:
        if not assets:
            raise ValueError("provide at least one asset to process")
        if chaos_after < 0:
            raise ValueError("chaos_after cannot be negative")
        chaos = (
            os.environ.get("CHAOS_MODE") == "1"
            if chaos_mode is None
            else chaos_mode or os.environ.get("CHAOS_MODE") == "1"
        )
        batch_id = self._batch_id(assets, provider, chaos, chaos_after)
        self.checkpointer.prepare(batch_id, assets)
        completed = self.checkpointer.completed(batch_id)
        reasoning = ReasoningAgent(provider)
        per_asset_ingestion_ms = ingestion_ms / len(assets)
        results: List[DepreciationResult] = []
        telemetry_items: List[AssetTelemetry] = []
        audit_entries: List[str] = []

        for index, asset in enumerate(assets):
            key = str(index)
            if key in completed:
                result, telemetry, audit = completed[key]
            else:
                started = time.perf_counter()
                chaos_for_asset = chaos and index >= chaos_after
                set_chaos_mode = getattr(provider, "set_chaos_mode", None)
                if callable(set_chaos_mode):
                    set_chaos_mode(chaos_for_asset)
                result = reasoning.calculate([asset])[0]
                explanation, narrator_path = self.narrator.explain(
                    [result],
                    chaos_mode=chaos_for_asset,
                )
                telemetry = AssetTelemetry(
                    asset_id=asset.asset_id,
                    source=asset.source,
                    ingestion_path=asset.ingestion_path,
                    rule_engine_path=result.rule_engine_path,
                    narrator_path=narrator_path,
                    latency_ms=round(
                        per_asset_ingestion_ms + (time.perf_counter() - started) * 1000,
                        3,
                    ),
                    chaos_triggered=chaos_for_asset,
                )
                audit = explanation
                self.checkpointer.save_completed(
                    batch_id, key, result, telemetry, audit
                )
            results.append(result)
            telemetry_items.append(telemetry)
            audit_entries.append(audit)
            if progress_callback:
                progress_callback(index + 1, len(assets), telemetry)

        paths = {item.narrator_path for item in telemetry_items}
        narrator_path = next(iter(paths)) if len(paths) == 1 else "mixed"
        return PipelineRun(
            batch_id=batch_id,
            results=results,
            telemetry=telemetry_items,
            audit_log="\n\n".join(audit_entries),
            narrator_path=narrator_path,
            audit_entries=audit_entries,
        )
