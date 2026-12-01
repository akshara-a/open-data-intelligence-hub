# LexExtract – Legal Clause Classification & Entity Extraction

A deterministic, extraction-only NLP prototype built around CUAD-style contract annotations. It does not generate legal text. The Flask app returns extracted spans, labels, confidence values and character offsets into the submitted text.

## Requirements

- Python 3.10 or 3.11 (64-bit recommended)
- Internet connection for the first dependency installation
- CUAD v1 dataset for model training
- CPU is sufficient; training time depends on the machine and dataset size

## Project structure

```text
lexextract/
├── backend/
│   ├── app.py
│   ├── train.py
│   ├── nlp/
│   │   ├── common.py
│   │   ├── features.py
│   │   ├── noise.py
│   │   ├── ocr.py
│   │   └── predict.py
│   └── models/                 # Created by training; not pre-trained in this source ZIP
├── data/                       # Put CUAD dataset here
├── frontend/
│   ├── templates/index.html
│   └── static/{app.js,style.css}
├── requirements.txt
├── run.bat
└── run.sh
```

## 1. Add the CUAD dataset

Download CUAD v1 from the official Atticus Project CUAD release. Extract it so this exact file exists:

```text
data/CUAD_v1/CUAD_v1.json
```

Do not rename the JSON file. The dataset is not bundled in this project ZIP.

## 2. Install and train

### Windows (PowerShell / VS Code terminal)

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
cd backend
python train.py --cuad ../data/CUAD_v1/CUAD_v1.json --ner-sents 20000
```

If PowerShell blocks activation, use `run.bat` for the web app after training, or activate from Command Prompt with `.venv\Scripts\activate.bat`.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cd backend
python train.py --cuad ../data/CUAD_v1/CUAD_v1.json --ner-sents 20000
```

Training writes the BPE tokenizer, Word2Vec model, CRF model, TF-IDF vectorizer, clause classifier and `metrics.json` into `backend/models/`.

## 3. Run the web app

From the project root:

- Windows: double-click `run.bat` (or run it in a terminal)
- macOS/Linux: `./run.sh`

Then open <http://127.0.0.1:5000>.

The run scripts install dependencies and start Flask. Train the models first; otherwise the API will return a clear `503` response explaining that models are missing.

## API

- `GET /api/health` – API and model status
- `GET /api/metrics` – training information and dataset caveats
- `GET /api/samples` – sample contract sentences
- `POST /api/analyze` – JSON body `{ "text": "...", "ner_tau": 0.85, "clause_tau": 0.70 }`
- `POST /api/analyze` – multipart upload with `file` (`.txt` or `.csv`), optional `ner_tau` and `clause_tau`

Every returned entity/clause has `start` and `end` character offsets. The backend checks that `submitted_text[start:end]` exactly equals the returned `text` span.

## Model design

1. Offset-preserving regex tokenization.
2. Byte-Pair Encoding tokenizer (6,000 target vocabulary).
3. 24-dimensional Word2Vec embeddings trained over BPE pieces, including deterministic OCR-like augmented text.
4. Linear-chain CRF for ORG, DATE and MONEY extraction.
5. BPE unigram/bigram TF-IDF features concatenated with mean BPE Word2Vec embeddings, followed by Logistic Regression for clause classification.
6. Confidence thresholds suppress low-confidence predictions.

## Dataset and evaluation limitations

- CUAD has no gold ORG, DATE or MONEY annotations. NER training labels are silver labels derived from contract titles/party-name hints and deterministic date, money and organization patterns. NER performance therefore measures agreement with silver labels, not human-annotated ground truth.
- CUAD does not directly annotate Indemnification or Force Majeure as the requested categories. These are weakly labelled using keyword triggers; their apparent performance can be optimistic.
- Limitation of Liability is mapped from CUAD's Cap on Liability / Uncapped Liability questions. Other supported clause classes are mapped from matching CUAD question categories.
- `metrics.json` records training-data counts and limitations. These are not held-out accuracy scores. For meaningful evaluation, create a manually annotated test set and report precision, recall and F1 on that set.
- The OCR option is represented in training augmentation; predictions always retain offsets into the exact input submitted to the API. This avoids returning offsets that no longer match the source document.
- This is a research/decision-support prototype, not legal advice. A qualified lawyer must review all results.

## Troubleshooting

- **Models missing:** run the training command in section 2 from the `backend` directory.
- **CUAD file not found:** verify `data/CUAD_v1/CUAD_v1.json` and run training from `backend`.
- **Import error:** activate the virtual environment and run `pip install -r requirements.txt` again.
- **Port 5000 busy:** close the other app using port 5000 before starting Flask.
