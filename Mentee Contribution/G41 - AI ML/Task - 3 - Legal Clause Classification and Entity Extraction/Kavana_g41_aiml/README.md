# Legal Clause Classification and Entity Extraction

## Objective
To build a deterministic, zero-hallucination NLP pipeline that analyzes legal contract text, categorizes risk-related clauses (e.g., Indemnification, Limitation of Liability, Force Majeure) using a BERT + BiLSTM neural network, and extracts critical entities (`ORG`, `DATE`, `MONEY`) with exact character span indices using spaCy.

## Tech Stack
* **Python** (3.12+)
* **Deep Learning Framework:** PyTorch, Hugging Face Transformers (`bert-base-uncased`)
* **Sequence Modeling:** Bidirectional LSTM (BiLSTM)
* **Natural Language Processing:** spaCy (`en_core_web_sm`)
* **Data Processing:** Scikit-Learn, Pandas, NumPy

## Project Structure
```text
Kavana_g41_aiml/
│
├── outputs/
│   └── legal_analysis.json    # Generated structured output
├── main.py                    # Main implementation script
├── requirements.txt           # Python package dependencies
└── README.md                  # Project documentation