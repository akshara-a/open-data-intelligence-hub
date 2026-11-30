# Resilient Tax Rule Engine & Data Reconciler

This project is a local-first, multi-agent prototype for normalizing client asset data, applying deterministic Decimal calculations, and producing traceable JSON/audit outputs. The original CLI remains available:

```powershell
python -m tax_reconciler --input assets.csv --input client-email.eml --output result.json
python -m unittest discover -s tests -v
```

The CLI's calculations use the Python standard library. The default checkpoint store is MySQL; install `mysql-connector-python` from `requirements.txt` and configure the connection below. To retain fully zero-dependency/local operation, explicitly supply `--state-db path-to-state.db` to use SQLite. The default tax provider is an **illustrative straight-line demo**, not a tax library and not appropriate for tax filing. The implementation does not supply or certify MACRS, Section 179, bonus depreciation, WDV, mid-quarter, or other jurisdictional law. Verify tax treatment with authoritative, current sources and a qualified tax professional.

## Input normalization

Repeat `--input` for `.csv`, `.xlsx`, `.txt`, or `.eml` files. CSV and Excel headers use a deterministic alias mapper first. Unrecognized headers are offered to the optional AI schema resolver, then mapped using deterministic regular expressions. Successful mappings are cached by header fingerprint in `.schema_cache.json` (override with `--schema-cache` or `TAX_SCHEMA_CACHE`). For the AI mapping request, the resolver sends the headers and at most the first three rows; do not enable a cloud endpoint for data that is not approved to leave the machine. Excel support loads `openpyxl` only when needed; install the optional dependencies with `python -m pip install -r requirements.txt`.

Labeled text/email records require asset ID, description, placed-in-service date (`YYYY-MM-DD`), cost, region, tax year, and useful life in years. A labeled email may omit tax year; the date's year is then used. Context-only email notes such as “Q4 assets qualify for 50% bonus depreciation” are parsed deterministically and attached to matching Q4 asset records. Context is retained for audit; a rule provider must explicitly consume it before it changes a calculation.

## Optional LLM routing and restricted formulas

No model endpoint is contacted unless configured. Set:

```powershell
$env:TAX_CLOUD_BASE_URL = "https://api.example/v1"
$env:TAX_CLOUD_MODEL = "model-name"
$env:TAX_CLOUD_API_KEY = "..."
$env:TAX_OLLAMA_MODEL = "llama3"
$env:TAX_OLLAMA_BASE_URL = "http://localhost:11434"
```

The OpenAI-compatible endpoint is tried first, then local Ollama, then a deterministic fallback. Schema resolution sends headers and three sample rows; unstructured-email extraction may send the email body; formula proposal sends supplied rule documentation and extracted context; optional narration sends calculation facts. Use only endpoints approved for the data involved.

The neuro-symbolic provider is opt-in:

```powershell
python -m tax_reconciler --input assets.csv --neuro-symbolic --rule-context-file reviewed-rules.txt
```

The model may propose an arithmetic expression only. The expression is parsed against a small AST allowlist (names: `cost`, `annual_rate`, `bonus_rate`; operators: `+`, `-`, `*`, `/`), checked against zero- and positive-basis edge cases, and evaluated with Decimal values in a namespace with builtins removed. Invalid or unavailable model output falls back to a deterministic expression. This containment is not legal validation: a formula and its supplied documentation still require human review. The built-in fallback may use an explicitly parsed bonus rate as an illustrative input; it is not a determination that the treatment is legally available.

The existing configured-rate provider remains available:

```json
{
  "CA": {"5": "0.20", "7": "0.142857"},
  "NY": {"5": "0.20"}
}
```

Run it with `--rules-file rules.json`. It applies the configured annual rate to full cost in every processed year; this format is for integration/testing, not an official tax library.

## Checkpointing, telemetry, and chaos mode

By default, the supervisor stores normalized inputs, completed calculations, audit explanations, and per-asset telemetry in a MySQL `asset_checkpoints` table. Create the database and an appropriately permissioned user:

```sql
CREATE DATABASE tax_reconciler CHARACTER SET utf8mb4;
CREATE USER 'tax_app'@'localhost' IDENTIFIED BY 'use-a-secret-manager';
GRANT SELECT, INSERT, UPDATE, CREATE ON tax_reconciler.* TO 'tax_app'@'localhost';
```

Set the connection values before running the CLI:

```powershell
$env:MYSQL_HOST = "127.0.0.1"
$env:MYSQL_PORT = "3306"
$env:MYSQL_DATABASE = "tax_reconciler"
$env:MYSQL_USER = "tax_app"
$env:MYSQL_PASSWORD = "..."
python -m pip install -r requirements.txt
python -m tax_reconciler --input assets.csv
```

`MYSQL_DATABASE` defaults to `tax_reconciler`; host defaults to `127.0.0.1`, port to `3306`, and user to `root`. MySQL creates the checkpoint table automatically, but the database itself must already exist. For SQLite compatibility, use `--state-db state.db` or set `TAX_STATE_DB`. Re-running an identical batch/provider resumes completed asset checkpoints. Protect database records and credentials as financial data. The JSON export includes source provenance, formula, exact math, narrator path, and telemetry.

Simulate a cloud outage before the batch, or after the first asset:

```powershell
python -m tax_reconciler --input assets.csv --chaos --state-db state.db
python -m tax_reconciler --input assets.csv --chaos --chaos-after 1 --state-db state.db
$env:CHAOS_MODE = "1"
python -m tax_reconciler --input assets.csv --state-db state.db
```

The supervisor routes generative reasoning and narration to Ollama when configured, otherwise to deterministic fallbacks. The cloud circuit breaker opens on failure and cools down after its recovery window. Financial calculations remain Decimal-based and do not depend on a narrator.

## Streamlit observability dashboard

Install the UI, Excel, and default MySQL dependencies, configure MySQL as above, then launch:

```powershell
python -m pip install -r requirements.txt
streamlit run dashboard.py
```

The dashboard configures endpoint and MySQL values, runs uploaded CSV/XLSX/EML/TXT files or generated sample files, and exposes pipeline cards, narrator percentages, latency, depreciation totals, per-asset provenance/formulas, and downloadable `result.json` and `audit_report.md`. Select SQLite in the sidebar for a local file checkpoint store. Its chaos toggle can trigger failover before or midway through a batch. All financial outputs are illustrative until connected to reviewed rules and validated by a tax professional.
