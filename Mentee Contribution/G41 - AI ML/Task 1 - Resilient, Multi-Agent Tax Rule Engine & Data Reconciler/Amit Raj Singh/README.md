# Resilient Tax Rule Engine and Data Reconciler

**Author:** Amit Raj Singh


**Batch:** G41 AIML

## What is included

- Trained column-schema mapping model for messy CSV headers
- Synthetic training dataset in `data/schema_mapping.csv`
- Local deterministic tax calculation rules in `tax_rules.json`
- Ingestion, reasoning, and supervisor agent classes
- Optional cloud availability probe with automatic local fallback
- CSV export and human-readable audit output

The core tax pipeline has no cloud API dependency. It works locally and records results in `output/`.

## Setup

```powers
cd "Amit Raj Singh"
py -m pip install -r requirements.txt
py train_model.py
```

## Train the model

`train_model.py` creates the synthetic dataset, trains a character-level TF-IDF and Logistic Regression schema mapper, and saves:

- `data/schema_mapping.csv`
- `models/schema_mapper.joblib`
- `models/training_metrics.json`

The model maps inconsistent source column names to canonical fields such as `asset_value`, `purchase_date`, `region`, and `useful_life_years`.

## Run reconciliation

```powers
py main.py --input sample_input.csv
```

Outputs:

- `output/tax_export.csv`
- `output/audit.txt`

Optional cloud probe:

```powers
$env:CLOUD_LLM_ENDPOINT="https://example.invalid"
py main.py
```

If the endpoint is absent or unreachable, the supervisor automatically uses the local deterministic reasoning mode. No data is sent to an external service.

## Run tests

```powers
py -m pytest -q
```
