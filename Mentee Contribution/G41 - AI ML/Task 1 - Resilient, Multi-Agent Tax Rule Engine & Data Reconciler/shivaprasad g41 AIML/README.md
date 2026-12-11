
# Resilient Multi-Agent Tax Rule Engine & Data Reconciler

**Student:** CHAKALI SHIVA PRASAD  |  **Batch:** G41 AI/ML  |  **Task:** Task 1**

---

## 🎯 Objective

I built and documented a multi-agent system that takes inconsistent financial inputs (CSV, Excel, emails, plain text), standardises them into one schema, and applies **versioned, human-approved tax depreciation rules** to produce an audited output.

Core idea: **AI interprets, Python calculates, humans approve.**

What the system does:
- **Ingestion Agent:** converts messy files into validated asset records. Missing or invalid data is sent to a human review queue and never guessed.
- **Reasoning Agent:** resolves the asset category, picks the correct rule version for the purchase date, and calls the calculation engine.
- **Depreciation engine:** deterministic `Decimal` maths (WDV, straight-line, instant write-off, partial year, thresholds, multi-year).
- **Supervisor Agent:** job states, checkpoints, crash recovery, duplicate prevention and independent verification.
- **Model Router:** cloud LLM (OpenAI) with automatic fallback to a local LLM (Ollama). Invalid AI answers go to human review.
- **Open Data pipeline:** extracts candidate rules from official documents. They stay unusable until a named human approves them.
- **Outputs:** `tax_output.json`, `tax_output.csv`, `audit_report.txt`, `processing_log.json`, `audit_records.json`.

> ⚠️ The tax rates in this project are **invented demo rates** (`SAMPLE_DEMO`), not real tax law.

The notebook `Tax_Rule_Engine_Walkthrough.ipynb` walks through the whole process step by step with explanations.

---

## ⚙️ How to Run

**Requirements:** Python 3.11+ and the packages `pandas`, `openpyxl`, `pydantic`, `requests`, `python-dotenv`, `fastapi`, `uvicorn`, `streamlit`, `pytest`.

```powershell
# 1. Go to the project folder
cd C:\tax_rule_engine

# 2. (Optional) create a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install packages
python -m pip install -r requirements.txt
python -m pip install notebook

# 4. Run the walkthrough notebook (opens at http://localhost:8888)
python -m notebook
# open Tax_Rule_Engine_Walkthrough.ipynb, then Kernel -> Restart & Run All
```

**Other ways to run**

| What | Command |
|---|---|
| Process files (CLI) | `python main.py run data\sample_inputs\clientA_assets.csv data\sample_inputs\clientB_assets.csv data\sample_inputs\clientC_register.xlsx --fy 2026-27 --client Demo --jurisdiction IN --currency INR` |
| Dashboard | `python -m streamlit run frontend\app.py`  (http://localhost:8501) |
| API | `python -m uvicorn api:app --reload`  (http://127.0.0.1:8000/docs) |
| Run tests | `python -m pytest -v` |

No API key or internet is needed for the notebook or the tests. For real AI, copy `.env.example` to `.env` and set `OPENAI_API_KEY`.

---

## 📊 Results

Running the three sample client files (FY 2026-27, demo rules):

| Finding | Result |
|---|---|
| Files ingested | 3 files with different formats, 10 records, all normalised to one schema |
| Calculated automatically | 9 assets |
| Sent to human review | 1 asset (Pocket Calculator: category could not be resolved, not guessed) |
| After human approval | Job moved from `NEEDS_HUMAN_REVIEW` to `COMPLETED` with all 10 assets calculated |
| Example calculation | Laptop ₹80,000, WDV 10% → depreciation ₹8,000.00, closing value ₹72,000.00 |
| Bad data handling | Duplicate row skipped; missing, negative or non-numeric costs and invalid dates sent to review |
| Duplicate protection | Submitting identical input again returns the original job, with no reprocessing |
| Cloud outage | With the cloud AI down, the local model took over and the financial results were **identical** |
| Crash recovery | After a simulated crash, the job resumed with no repeated AI calls |
| Rule safety | AI-extracted rules stay `PENDING_VERIFICATION` until approved; invented quotes and wrong rates are rejected |

**Screenshots / demo:** *(add screenshots of the notebook output, dashboard or audit report here)*

```
screenshots/
 ├── ingestion_output.png
 ├── depreciation_steps.png
 └── audit_report.png
```

---

## ⚠️ Limitations

- Demo rules only; real use needs rules approved against official documents.
- Full asset-block accounting and currency conversion are not implemented.
- Live OpenAI, Ollama and government-website access were not exercised by the original author.
- SQLite is not encrypted, and the dashboard and API have no login.
