import json
import os
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest import mock

from tax_reconciler.agents import SupervisorAgent
from tax_reconciler.cli import main
from tax_reconciler.export import export_results
from tax_reconciler.ingestion import (
    AISchemaContextResolver,
    IngestionAgent,
    parse_csv,
    parse_email,
    parse_xlsx,
)
from tax_reconciler.llm import LLMReply
from tax_reconciler.models import AssetInput, DepreciationResult
from tax_reconciler.rules import (
    DemoRuleProvider,
    JsonRuleProvider,
    NeuroSymbolicRuleProvider,
    calculate_depreciation,
    evaluate_formula,
)
from tax_reconciler.supervisor import MySQLCheckpointer, StatefulSupervisor


class FailingNarrator:
    def __init__(self, error):
        self.error = error

    def explain(self, results):
        raise self.error


class FixedNarrator:
    def __init__(self):
        self.calls = 0

    def explain(self, results):
        self.calls += 1
        return "Local explanation."


class StubRouter:
    def __init__(self, text, path="Cloud LLM"):
        self.text = text
        self.path = path
        self.calls = []

    def generate(self, prompt, system_prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        path = "Ollama" if kwargs.get("chaos") or kwargs.get("local_only") else self.path
        return LLMReply(self.text, path)


class FakeMySQLCursor:
    def __init__(self, connection):
        self.connection = connection
        self.rowcount = 1

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def execute(self, query, parameters=None):
        self.connection.statements.append((query, parameters))

    def fetchall(self):
        return []


class FakeMySQLConnection:
    def __init__(self):
        self.statements = []
        self.committed = 0
        self.closed = False

    def cursor(self):
        return FakeMySQLCursor(self)

    def commit(self):
        self.committed += 1

    def rollback(self):
        pass

    def close(self):
        self.closed = True


class ReconcilerTests(unittest.TestCase):
    def test_csv_aliases_normalize_and_keep_decimal_precision(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "assets.csv"
            path.write_text(
                "Asset No,Asset Description,In Service Date,Purchase Price,State,Tax Year,Recovery Period\n"
                "A-1,Server,2024-01-15,\"$1,200.00\",CA,2024,5\n",
                encoding="utf-8",
            )
            asset = parse_csv(path)[0]
        result = calculate_depreciation(asset, DemoRuleProvider())
        self.assertEqual(asset.cost, Decimal("1200.00"))
        self.assertEqual(result.annual_depreciation, Decimal("240.00"))

    def test_email_extracts_tax_year_from_service_date(self):
        asset = parse_email(
            "Asset ID: A-2\nDescription: Laptop\nPlaced in service date: 2023-08-01\n"
            "Cost: 1500\nRegion: NY\nUseful life years: 5\n"
        )
        self.assertEqual(asset.tax_year, 2023)

    def test_missing_fields_are_reported(self):
        with self.assertRaisesRegex(ValueError, "missing required fields"):
            parse_email("Description: Missing cost\n")

    def test_invalid_calendar_date_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "placed_in_service_date must use YYYY-MM-DD"):
            parse_email(
                "Asset ID: A-3\nDescription: Monitor\nPlaced in service date: 2024-02-31\n"
                "Cost: 100\nRegion: CA\nUseful life: 5\n"
            )

    def test_configured_rule_rate_and_invalid_lookup(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rates.json"
            path.write_text('{"CA":{"5":"0.2"}}', encoding="utf-8")
            provider = JsonRuleProvider(path)
        asset = AssetInput("A", "Asset", "2024-01-01", Decimal("100"), "CA", 2024, 5)
        self.assertEqual(calculate_depreciation(asset, provider).annual_depreciation, Decimal("20.00"))
        with self.assertRaisesRegex(ValueError, "no configured depreciation rule"):
            provider.get_rule("NY", 5)

    def test_invalid_configured_rate_is_rejected_at_load(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rates.json"
            path.write_text('{"CA":{"5":"1.2"}}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "annual rate"):
                JsonRuleProvider(path)

    def test_supervisor_falls_back_to_local_then_deterministic(self):
        result = DepreciationResult(
            AssetInput("A", "Asset", "2024-01-01", Decimal("100"), "CA", 2024, 5),
            Decimal("20.00"),
            "Demo",
            "demo",
            "100 x 0.2 = 20.00",
        )
        text, narrator = SupervisorAgent(
            cloud=FailingNarrator(ConnectionError("offline")),
            local=FixedNarrator(),
        ).explain([result])
        self.assertEqual(narrator, "ollama")
        self.assertIn("Local explanation.", text)

        text, narrator = SupervisorAgent(
            cloud=FailingNarrator(ConnectionError("offline")),
            local=FailingNarrator(ConnectionError("offline")),
        ).explain([result])
        self.assertEqual(narrator, "deterministic")
        self.assertIn("100 x 0.2 = 20.00", text)
        self.assertIn("Fallback details:", text)

    def test_cli_writes_complete_audit_export(self):
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "assets.csv"
            output_path = Path(directory) / "result.json"
            input_path.write_text(
                "asset_id,description,placed_in_service_date,cost,region,tax_year,useful_life_years\n"
                "A-1,Server,2024-01-15,1000,CA,2024,5\n",
                encoding="utf-8",
            )
            self.assertEqual(
                main([
                    "--input", str(input_path),
                    "--output", str(output_path),
                    "--state-db", str(Path(directory) / "state.db"),
                    "--schema-cache", str(Path(directory) / "schema.json"),
                ]),
                0,
            )
            payload = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["results"][0]["annual_depreciation"], "200.00")
        self.assertIn("1000 x 0.2 = 200.00", payload["audit_log"])

    def test_json_export_is_stable_and_contains_audit(self):
        result = DepreciationResult(
            AssetInput("A", "Asset", "2024-01-01", Decimal("100"), "CA", 2024, 5),
            Decimal("20.00"),
            "Demo",
            "demo",
            "100 x 0.2 = 20.00",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            export_results([result], "Audit", "deterministic", path)
            content = path.read_text(encoding="utf-8")
        self.assertTrue(content.endswith("\n"))
        self.assertEqual(json.loads(content)["audit_log"], "Audit")

    def test_schema_mapping_is_cached_and_preview_is_limited_to_three_rows(self):
        headers = [
            "asset_key", "asset_label", "commission_date", "capitalized_value",
            "jurisdiction", "filing_year", "recovery_term",
        ]
        mapping = {
            "asset_key": "asset_id",
            "asset_label": "description",
            "commission_date": "placed_in_service_date",
            "capitalized_value": "cost",
            "jurisdiction": "region",
            "filing_year": "tax_year",
            "recovery_term": "useful_life_years",
        }
        router = StubRouter(json.dumps({"mapping": mapping}))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "schema.json"
            resolver = AISchemaContextResolver(path, router)
            rows = [{"row": index} for index in range(5)]
            first, first_path = resolver.resolve_headers(headers, rows)
            second, second_path = resolver.resolve_headers(
                [header.upper() for header in headers],
                rows,
            )
            cache = json.loads(path.read_text(encoding="utf-8"))
        prompt = json.loads(router.calls[0][0])
        self.assertEqual(len(prompt["first_rows"]), 3)
        self.assertEqual(set(first.values()), set(second.values()))
        self.assertEqual(first_path, "Cloud LLM")
        self.assertEqual(second_path, "Alias Cache")
        self.assertEqual(len(cache), 1)

    def test_pre_batch_chaos_routes_schema_resolution_away_from_cloud(self):
        mapping = {
            "asset_key": "asset_id",
            "asset_label": "description",
            "commission_date": "placed_in_service_date",
            "capitalized_value": "cost",
            "jurisdiction": "region",
            "filing_year": "tax_year",
            "recovery_term": "useful_life_years",
        }
        router = StubRouter(json.dumps({"mapping": mapping}))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "assets.csv"
            path.write_text(
                "asset_key,asset_label,commission_date,capitalized_value,jurisdiction,filing_year,recovery_term\n"
                "A-1,Server,2024-01-01,1000,CA,2024,5\n",
                encoding="utf-8",
            )
            resolver = AISchemaContextResolver(Path(directory) / "schema.json", router)
            supervisor = StatefulSupervisor(
                Path(directory) / "state.db",
                ingestion_agent=IngestionAgent(resolver),
            )
            result = supervisor.run_files(
                [path],
                DemoRuleProvider(),
                chaos_mode=True,
            )
        self.assertTrue(router.calls[0][1]["chaos"])
        self.assertEqual(result.telemetry[0].ingestion_path, "Ollama")

    def test_context_email_attaches_q4_bonus_only_to_matching_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "assets.csv"
            email_path = Path(directory) / "context.eml"
            csv_path.write_text(
                "asset_id,description,placed_in_service_date,cost,region,tax_year,useful_life_years\n"
                "Q4-1,Server,2024-10-15,1000,CA,2024,5\n"
                "Q2-1,Monitor,2024-05-15,500,CA,2024,5\n",
                encoding="utf-8",
            )
            email_path.write_text(
                "Note: Assets acquired in Q4 qualify for 50% bonus depreciation.\n",
                encoding="utf-8",
            )
            assets = IngestionAgent(
                AISchemaContextResolver(Path(directory) / "schema.json", StubRouter(""))
            ).ingest([csv_path, email_path])
        self.assertEqual(dict(assets[0].contextual_overrides)["bonus_depreciation_rate"], "0.5")
        self.assertEqual(dict(assets[0].contextual_overrides)["applicable_quarter"], "4")
        self.assertEqual(assets[1].contextual_overrides, ())

    def test_ai_email_context_is_attached_to_assets(self):
        context_router = StubRouter(
            json.dumps(
                {
                    "asset": {},
                    "contextual_overrides": {
                        "bonus_depreciation_rate": "0.4",
                        "applicable_quarter": "4",
                    },
                }
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "assets.csv"
            email_path = Path(directory) / "context.eml"
            csv_path.write_text(
                "asset_id,description,placed_in_service_date,cost,region,tax_year,useful_life_years\n"
                "Q4-1,Server,2024-10-15,1000,CA,2024,5\n",
                encoding="utf-8",
            )
            email_path.write_text(
                "Our client states that this quarter's special allowance applies.\n",
                encoding="utf-8",
            )
            assets = IngestionAgent(
                AISchemaContextResolver(Path(directory) / "schema.json", context_router)
            ).ingest([csv_path, email_path])
        self.assertEqual(dict(assets[0].contextual_overrides)["bonus_depreciation_rate"], "0.4")
        self.assertEqual(assets[0].ingestion_path, "Cloud LLM")

    def test_xlsx_ingestion_and_optional_dependency_error(self):
        try:
            from openpyxl import Workbook
        except ImportError:
            self.skipTest("openpyxl is optional for the core CLI")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "assets.xlsx"
            workbook = Workbook()
            sheet = workbook.active
            sheet.append([
                "asset_id", "description", "placed_in_service_date", "cost",
                "region", "tax_year", "useful_life_years",
            ])
            sheet.append(["X-1", "Laptop", "2024-01-01", 100, "CA", 2024, 5])
            workbook.save(path)
            asset = parse_xlsx(
                path,
                AISchemaContextResolver(Path(directory) / "schema.json", StubRouter("")),
            )[0]
            with mock.patch.dict(sys.modules, {"openpyxl": None}):
                with self.assertRaisesRegex(ValueError, "requires optional dependency openpyxl"):
                    parse_xlsx(path)
        self.assertEqual(asset.cost, Decimal("100"))

    def test_neuro_symbolic_formula_uses_decimal_and_rejects_unsafe_syntax(self):
        expression = "cost * bonus_rate + (cost - cost * bonus_rate) * annual_rate"
        provider = NeuroSymbolicRuleProvider(
            DemoRuleProvider(),
            "Reviewed illustrative bonus rule",
            StubRouter(expression),
        )
        asset = AssetInput(
            "A-1", "Server", "2024-10-15", Decimal("1000"), "CA", 2024, 5,
            contextual_overrides=(("bonus_depreciation_rate", "0.5"),),
        )
        result = calculate_depreciation(asset, provider)
        self.assertEqual(result.annual_depreciation, Decimal("600.00"))
        self.assertEqual(result.rule_engine_path, "Cloud LLM")
        with self.assertRaisesRegex(ValueError, "unsupported syntax"):
            evaluate_formula("__import__('os').system('whoami')", Decimal("10"), Decimal("0.2"))

    def test_neuro_symbolic_fallback_uses_explicit_context_deterministically(self):
        provider = NeuroSymbolicRuleProvider(
            DemoRuleProvider(),
            router=StubRouter(""),
        )
        asset = AssetInput(
            "A-2", "Server", "2024-10-15", Decimal("1000"), "CA", 2024, 5,
            contextual_overrides=(("bonus_depreciation_rate", "0.5"),),
        )
        result = calculate_depreciation(asset, provider)
        self.assertEqual(result.annual_depreciation, Decimal("600.00"))
        self.assertEqual(result.rule_engine_path, "Deterministic fallback")

    def test_formula_runtime_edge_falls_back_to_deterministic_expression(self):
        provider = NeuroSymbolicRuleProvider(
            DemoRuleProvider(),
            router=StubRouter("cost * annual_rate / (cost - 999)"),
        )
        asset = AssetInput("A-3", "Asset", "2024-01-01", Decimal("999"), "CA", 2024, 5)
        result = calculate_depreciation(asset, provider)
        self.assertEqual(result.annual_depreciation, Decimal("199.80"))
        self.assertEqual(result.rule_engine_path, "Deterministic fallback")
        self.assertIn("invalid generated formula", result.rule_source)

    def test_chaos_mode_fails_over_and_checkpoints_completed_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            cloud = FailingNarrator(ConnectionError("simulated outage"))
            local = FixedNarrator()
            supervisor = StatefulSupervisor(
                Path(directory) / "state.db",
                narrator=SupervisorAgent(cloud=cloud, local=local),
            )
            asset = AssetInput("A-1", "Server", "2024-01-01", Decimal("1000"), "CA", 2024, 5)
            router = StubRouter("cost * annual_rate")
            provider = NeuroSymbolicRuleProvider(DemoRuleProvider(), router=router)
            first = supervisor.run_assets([asset], provider, chaos_mode=True)
            second = supervisor.run_assets([asset], provider, chaos_mode=True)
        self.assertEqual(first.telemetry[0].narrator_path, "ollama")
        self.assertEqual(first.telemetry[0].rule_engine_path, "Ollama")
        self.assertTrue(first.telemetry[0].chaos_triggered)
        self.assertTrue(router.calls[0][1]["chaos"])
        self.assertEqual(local.calls, 1)
        self.assertEqual(first.results, second.results)

    def test_chaos_environment_flag_triggers_failover(self):
        with tempfile.TemporaryDirectory() as directory:
            local = FixedNarrator()
            supervisor = StatefulSupervisor(
                Path(directory) / "state.db",
                narrator=SupervisorAgent(cloud=FailingNarrator(ConnectionError("offline")), local=local),
            )
            asset = AssetInput("ENV-1", "Asset", "2024-01-01", Decimal("100"), "CA", 2024, 5)
            with mock.patch.dict(os.environ, {"CHAOS_MODE": "1"}):
                result = supervisor.run_assets([asset], DemoRuleProvider())
        self.assertTrue(result.telemetry[0].chaos_triggered)
        self.assertEqual(result.telemetry[0].narrator_path, "ollama")

    def test_mysql_checkpointer_creates_schema_and_uses_parameterized_queries(self):
        connections = []
        options_seen = []

        def connect_factory(**options):
            options_seen.append(options)
            connection = FakeMySQLConnection()
            connections.append(connection)
            return connection

        checkpointer = MySQLCheckpointer(
            connection_options={
                "database": "tax_test",
                "host": "db.example",
                "user": "test_user",
                "password": "do-not-log",
            },
            connect_factory=connect_factory,
        )
        asset = AssetInput("MYSQL-1", "Server", "2024-01-01", Decimal("100"), "CA", 2024, 5)
        checkpointer.prepare("batch-1", [asset])
        self.assertEqual(checkpointer.completed("batch-1"), {})
        self.assertEqual(options_seen[0]["database"], "tax_test")
        self.assertEqual(options_seen[0]["host"], "db.example")
        all_statements = [statement for connection in connections for statement in connection.statements]
        self.assertTrue(any("CREATE TABLE IF NOT EXISTS asset_checkpoints" in query for query, _ in all_statements))
        inserts = [(query, parameters) for query, parameters in all_statements if "INSERT IGNORE" in query]
        self.assertEqual(inserts[0][1][0:2], ("batch-1", "0"))
        self.assertTrue(all(connection.closed for connection in connections))


if __name__ == "__main__":
    unittest.main()
