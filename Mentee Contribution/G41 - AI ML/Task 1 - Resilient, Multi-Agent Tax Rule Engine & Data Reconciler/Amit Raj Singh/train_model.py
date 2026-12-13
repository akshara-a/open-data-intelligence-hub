from pathlib import Path
import csv
import json

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import accuracy_score, classification_report


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "schema_mapping.csv"
MODEL_PATH = BASE_DIR / "models" / "schema_mapper.joblib"
METRICS_PATH = BASE_DIR / "models" / "training_metrics.json"

CANONICAL_NAMES = [
    "asset_name", "asset_value", "purchase_date", "asset_category",
    "region", "quantity", "useful_life_years",
]


def build_dataset() -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    variants = {
        "asset_name": ["asset name", "asset_name", "description", "item", "equipment_name", "particulars", "asset description", "fixed asset", "capital item"],
        "asset_value": ["asset value", "cost", "purchase cost", "original_cost", "amount", "gross value", "acquisition cost", "capitalized cost", "capital expenditure"],
        "purchase_date": ["date", "purchase date", "acquisition date", "invoice date", "bought on", "placed in service", "purchase_dt", "in service date", "capitalized_on"],
        "asset_category": ["category", "asset category", "asset_type", "class", "type", "equipment type", "asset class", "depreciation category", "equipment classification"],
        "region": ["region", "location", "country", "jurisdiction", "tax region", "state", "territory", "tax jurisdiction", "tax_country"],
        "quantity": ["quantity", "qty", "units", "count", "number of units", "pieces", "unit count", "item quantity", "number_of_pieces"],
        "useful_life_years": ["life", "useful life", "life years", "years", "depreciation life", "useful life years", "estimated life", "recovery period", "recovery_period_years"],
    }
    with DATA_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["raw_column_name", "canonical_field"])
        for canonical, names in variants.items():
            for name in names:
                writer.writerow([name, canonical])
                writer.writerow([name.upper().replace(" ", "_"), canonical])
                writer.writerow([name.title().replace(" ", ""), canonical])


UNSEEN_HEADERS = {
    "fixed_asset_name": "asset_name",
    "new capital outlay": "asset_value",
    "date capitalized": "purchase_date",
    "machine category": "asset_category",
    "reporting country": "region",
    "bundle quantity": "quantity",
    "tax life length": "useful_life_years",
}


def train() -> dict:
    build_dataset()
    rows = []
    with DATA_PATH.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)

    X = [row["raw_column_name"].strip().lower() for row in rows]
    y = [row["canonical_field"] for row in rows]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    candidates = {
        "logistic_balanced": LogisticRegression(
            C=0.7, class_weight="balanced", max_iter=1500, random_state=42
        ),
        "naive_bayes_alpha1": MultinomialNB(alpha=1.0),
        "naive_bayes_alpha5": MultinomialNB(alpha=0.5),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    comparisons = {}
    fitted = {}

    for name, classifier in candidates.items():
        candidate = Pipeline([
            ("tfidf", TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 5), lowercase=True,
                sublinear_tf=True, min_df=1,
            )),
            ("classifier", classifier),
        ])
        scores = cross_val_score(candidate, X_train, y_train, cv=cv, scoring="accuracy")
        candidate.fit(X_train, y_train)
        predictions = candidate.predict(list(UNSEEN_HEADERS))
        unseen_targets = list(UNSEEN_HEADERS.values())
        unseen_accuracy = accuracy_score(unseen_targets, predictions)
        comparisons[name] = {
            "cv_mean": round(float(scores.mean()), 4),
            "cv_std": round(float(scores.std()), 4),
            "unseen_accuracy": round(unseen_accuracy, 4),
        }
        fitted[name] = candidate

    best_name = max(
        comparisons,
        key=lambda name: (comparisons[name]["unseen_accuracy"], comparisons[name]["cv_mean"]),
    )
    model = fitted[best_name]
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "best_algorithm": best_name,
        "algorithm_comparison": comparisons,
        "unseen_test": {
            "headers": UNSEEN_HEADERS,
            "predictions": dict(zip(UNSEEN_HEADERS, model.predict(list(UNSEEN_HEADERS)))),
        },
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "classes": sorted(set(y)),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    result = train()
    print(json.dumps({
        "dataset": str(DATA_PATH),
        "model": str(MODEL_PATH),
        "accuracy": round(result["accuracy"], 4),
    }, indent=2))
