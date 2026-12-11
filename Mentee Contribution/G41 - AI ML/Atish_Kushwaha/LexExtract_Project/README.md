# Legal Clause Classification and Entity Extraction

A reproducible extractive NLP baseline for contract text.

## Features
- Reads CUAD SQuAD-style `CUAD_v1.json`.
- Builds clause examples from non-empty, exact CUAD answer spans.
- Trains a TF-IDF + Logistic Regression multi-class classifier.
- Extracts DATE and MONEY with conservative regex patterns.
- Extracts ORG with spaCy NER when `en_core_web_sm` is installed; otherwise uses an organization-suffix fallback.
- Validates every returned entity span against the original source.
- Provides Streamlit UI, CLI, JSON output, and tests.

## Scope and limitations
This runnable version is a traditional NLP baseline, **not** a BERT + BiLSTM-CRF implementation. CUAD does not directly supply complete token-level ORG/DATE/MONEY BIO labels, nor complete target labels for Indemnification and Force Majeure. Do not claim those missing labels were trained from CUAD. Add separately reviewed annotations before training those classes or a sequence tagger. Predictions require legal review; this is not legal advice.

Offsets are zero-based Python character offsets into the exact original text; `end` is exclusive. Returned entity text must equal `source[start:end]`.

## Setup (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Optional spaCy ORG model:
```powershell
python -m spacy download en_core_web_sm
```

## Add CUAD
Extract the official CUAD archive and copy `CUAD_v1.json` to `data/raw/CUAD_v1.json`. `master_clauses.xlsx` and `full_contract_txt/` are not required for this pipeline. Dataset is not bundled. Keep it local and follow CUAD CC BY 4.0 attribution/license terms and your organization's data policy.

## Train
```powershell
python -m src.train --data data/raw/CUAD_v1.json --output models/clause_classifier.joblib
```
The diagnostic split is a random span split and may overestimate generalization because spans from the same contract can occur in both sets. For rigorous evaluation, split by contract. The final model is trained on all available examples.

## Run
```powershell
streamlit run app.py
```
or:
```powershell
python -m src.predict --text-file path\to\contract.txt --model models/clause_classifier.joblib --output outputs/result.json
```

## Test
```powershell
python -m pytest -q
```
Tests use synthetic fixtures and verify functionality, not legal accuracy.

## GitHub
Do not commit CUAD ZIP, contracts, private files, virtual environments, or generated models unless approved. Review `git status` before commit.
```powershell
git init
git add .
git status
git commit -m "Add legal clause NLP baseline"
git branch -M main
git remote add origin <YOUR_REPOSITORY_URL>
git push -u origin main
```
