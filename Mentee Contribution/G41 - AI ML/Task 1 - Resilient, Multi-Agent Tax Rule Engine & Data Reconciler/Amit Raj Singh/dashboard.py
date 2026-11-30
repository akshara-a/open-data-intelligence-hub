import json
import os
import sqlite3
import tempfile
from decimal import Decimal
from pathlib import Path

import plotly.express as px
import streamlit as st

from tax_reconciler.agents import SupervisorAgent
from tax_reconciler.export import audit_report, result_payload
from tax_reconciler.ingestion import AISchemaContextResolver, IngestionAgent
from tax_reconciler.llm import LLMRouter
from tax_reconciler.rules import DemoRuleProvider, JsonRuleProvider, NeuroSymbolicRuleProvider
from tax_reconciler.supervisor import StatefulSupervisor


st.set_page_config(page_title="Tax Reconciler Observability", layout="wide")
st.title("Multi-Agent Tax Rule Engine")
st.caption("Deterministic Decimal calculations, observable routing, resumable checkpoints.")


def _environment_field(label, key, secret=False):
    current = os.environ.get(key, "")
    value = st.sidebar.text_input(label, value=current, type="password" if secret else "default")
    if value:
        os.environ[key] = value
    else:
        os.environ.pop(key, None)


st.sidebar.header("Agent endpoints")
_environment_field("Cloud API base URL", "TAX_CLOUD_BASE_URL")
_environment_field("Cloud model", "TAX_CLOUD_MODEL")
_environment_field("Cloud API key", "TAX_CLOUD_API_KEY", secret=True)
_environment_field("Ollama model", "TAX_OLLAMA_MODEL")
_environment_field("Ollama base URL", "TAX_OLLAMA_BASE_URL")

st.sidebar.header("Resilience controls")
chaos_mode = st.sidebar.toggle("Simulate Cloud API Outage (Chaos Monkey)", value=False)
chaos_after = st.sidebar.number_input(
    "Trigger after this many assets (0 = before first)",
    min_value=0,
    value=0,
    step=1,
)
use_neuro_symbolic = st.sidebar.toggle("Use neuro-symbolic formula proposer", value=True)
rule_context = st.sidebar.text_area(
    "Reviewed tax-rule documentation/context",
    help="Only supplied text is used as formula context. Verify tax law independently.",
)
rules_file = st.sidebar.text_input("Optional configured rate JSON path", value="")

st.sidebar.header("Checkpoint database")
checkpoint_backend = st.sidebar.selectbox(
    "Backend",
    ["MySQL", "SQLite"],
    index=0,
)
if checkpoint_backend == "MySQL":
    _environment_field("MySQL host", "MYSQL_HOST")
    _environment_field("MySQL port", "MYSQL_PORT")
    _environment_field("MySQL database", "MYSQL_DATABASE")
    _environment_field("MySQL user", "MYSQL_USER")
    state_path = None
else:
    state_path = Path(
        st.sidebar.text_input(
            "SQLite state database path",
            value=os.environ.get("TAX_STATE_DB", "tax_reconciler_state.db"),
        )
    )

uploads = st.file_uploader(
    "Upload client inputs",
    type=["csv", "xlsx", "eml", "txt"],
    accept_multiple_files=True,
)
sample_clicked = st.button("Load sample messy multi-format files")
process_clicked = st.button("Run reconciliation", type="primary")


def _sample_inputs(directory):
    csv_path = Path(directory) / "messy_assets.csv"
    email_path = Path(directory) / "client_context.eml"
    csv_path.write_text(
        "Asset Tag,Equipment Name,Commission Date,Capitalized Value,Jurisdiction,Filing Year,Recovery Term\n"
        "SRV-101,Database server,2024-10-15,\"$1,200.00\",CA,2024,5\n"
        "MON-202,Office monitor,2024-05-10,\"$500.00\",CA,2024,5\n",
        encoding="utf-8",
    )
    email_path.write_text(
        "Note: Assets acquired in Q4 qualify for 50% bonus depreciation.\n",
        encoding="utf-8",
    )
    return [csv_path, email_path]


if process_clicked or sample_clicked:
    if not uploads and not sample_clicked:
        st.error("Upload at least one CSV, XLSX, EML, or TXT file.")
    else:
        with tempfile.TemporaryDirectory(prefix="tax-reconciler-dashboard-") as directory:
            input_paths = []
            if sample_clicked:
                input_paths.extend(_sample_inputs(directory))
            else:
                for index, uploaded in enumerate(uploads):
                    target = Path(directory) / "{}-{}".format(index, Path(uploaded.name).name)
                    target.write_bytes(uploaded.getvalue())
                    input_paths.append(target)
            try:
                router = LLMRouter.from_environment()
                resolver = AISchemaContextResolver(
                    Path(os.environ.get("TAX_SCHEMA_CACHE", ".schema_cache.json")),
                    router,
                )
                ingestion = IngestionAgent(resolver)
                base_provider = (
                    JsonRuleProvider(Path(rules_file))
                    if rules_file.strip()
                    else DemoRuleProvider()
                )
                provider = (
                    NeuroSymbolicRuleProvider(base_provider, rule_context, router)
                    if use_neuro_symbolic
                    else base_provider
                )
                supervisor = StatefulSupervisor(
                    state_path,
                    ingestion_agent=ingestion,
                    narrator=SupervisorAgent.from_environment(),
                )
                progress = st.progress(0)
                with st.status("Processing the batch", expanded=True) as status:
                    def report_progress(completed, total, telemetry):
                        progress.progress(completed / total)
                        status.write(
                            "{} · {} · {} · {:.2f} ms{}".format(
                                completed,
                                telemetry.asset_id,
                                telemetry.narrator_path,
                                telemetry.latency_ms,
                                " · chaos failover" if telemetry.chaos_triggered else "",
                            )
                        )

                    run = supervisor.run_files(
                        input_paths,
                        provider,
                        chaos_mode=chaos_mode,
                        chaos_after=int(chaos_after),
                        progress_callback=report_progress,
                    )
                    status.update(label="Batch processing complete", state="complete")
            except (OSError, ValueError, ArithmeticError, sqlite3.Error, RuntimeError) as error:
                st.error(
                    "Pipeline failed: {}. Check the MySQL connection fields in the sidebar, "
                    "or select SQLite for local checkpointing.".format(error)
                )
                run = None

        if run:
            telemetry = run.telemetry
            average_latency = (
                sum(item.latency_ms for item in telemetry) / len(telemetry)
                if telemetry
                else 0
            )
            total_depreciation = sum(
                (result.annual_depreciation for result in run.results),
                Decimal("0"),
            )
            st.subheader("Pipeline status")
            stages = st.columns(3)
            stages[0].success("1 · Ingestion Agent\n\n{} assets normalized".format(len(run.results)))
            stages[1].success(
                "2 · Neuro-Symbolic Rule Engine\n\n{} exact Decimal calculations".format(
                    len(run.results)
                )
            )
            paths = sorted({item.narrator_path for item in telemetry})
            stages[2].info("3 · Supervisor & Narrator\n\n{}".format(", ".join(paths)))

            kpis = st.columns(3)
            kpis[0].metric("Average latency", "{:.2f} ms".format(average_latency))
            kpis[1].metric("Total annual depreciation", "${:,.2f}".format(total_depreciation))
            kpis[2].metric("Chaos failovers", sum(item.chaos_triggered for item in telemetry))

            counts = {"Cloud": 0, "Local Ollama": 0, "Deterministic Fallback": 0}
            for item in telemetry:
                category = {
                    "cloud": "Cloud",
                    "ollama": "Local Ollama",
                }.get(item.narrator_path, "Deterministic Fallback")
                counts[category] += 1
            breakdown = [
                {"Narrator path": label, "Assets": count, "Percent": count * 100 / len(telemetry)}
                for label, count in counts.items()
            ]
            st.plotly_chart(
                px.bar(
                    breakdown,
                    x="Narrator path",
                    y="Percent",
                    color="Narrator path",
                    hover_data=["Assets"],
                    title="Cloud vs local vs deterministic narration (%)",
                    range_y=[0, 100],
                ),
                width="stretch",
            )

            rows = []
            for result, item in zip(run.results, telemetry):
                badge = {
                    "cloud": "☁️ Cloud",
                    "ollama": "🏠 Ollama",
                    "deterministic": "⚙️ Deterministic",
                }.get(item.narrator_path, item.narrator_path)
                rows.append(
                    {
                        "Raw input source": result.asset.source,
                        "Asset ID": result.asset.asset_id,
                        "Description": result.asset.description,
                        "Cost": str(result.asset.cost),
                        "Placed in service": result.asset.placed_in_service_date,
                        "Region / year": "{} / {}".format(result.asset.region, result.asset.tax_year),
                        "Context overrides": dict(result.asset.contextual_overrides),
                        "Tax rule": result.rule_name,
                        "Formula": result.formula,
                        "Exact Decimal math": result.calculation,
                        "Depreciation": str(result.annual_depreciation),
                        "Narrator": badge,
                        "Ingestion path": item.ingestion_path,
                        "Rule path": item.rule_engine_path,
                        "Latency (ms)": item.latency_ms,
                        "Chaos triggered": item.chaos_triggered,
                    }
                )
            st.subheader("Audit & provenance explorer")
            st.dataframe(rows, width="stretch", hide_index=True)
            for result, item, audit_entry in zip(run.results, telemetry, run.audit_entries):
                with st.expander("Audit: {}".format(result.asset.asset_id)):
                    st.text(
                        "{}\n\nNarrator: {}; rule path: {}; latency: {:.3f} ms; chaos: {}"
                        .format(
                            audit_entry,
                            item.narrator_path,
                            item.rule_engine_path,
                            item.latency_ms,
                            item.chaos_triggered,
                        )
                    )

            output = result_payload(
                run.results,
                run.audit_log,
                run.narrator_path,
                telemetry=run.telemetry,
                batch_id=run.batch_id,
            )
            result_json = json.dumps(output, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
            report = audit_report(run.results, run.audit_log, telemetry)
            download_columns = st.columns(2)
            download_columns[0].download_button(
                "Download result.json",
                result_json,
                file_name="result.json",
                mime="application/json",
            )
            download_columns[1].download_button(
                "Download audit_report.md",
                report,
                file_name="audit_report.md",
                mime="text/markdown",
            )
