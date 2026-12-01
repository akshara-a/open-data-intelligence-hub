"""Flask API for LexExtract."""
import csv
import io
import json
import os
from flask import Flask, jsonify, request, render_template
from werkzeug.utils import secure_filename
from nlp.predict import LexExtractEngine, models_ready

ROOT = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, template_folder="../frontend/templates", static_folder="../frontend/static")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {"txt", "csv"}
engine = None


def get_engine():
    global engine
    if engine is None:
        engine = LexExtractEngine()
    return engine


def read_uploaded_file(file):
    filename = secure_filename(file.filename or "")
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Only .txt and .csv files are supported.")
    raw = file.read()
    content = raw.decode("utf-8-sig", errors="replace")
    if extension == "csv":
        rows = csv.reader(io.StringIO(content))
        return "\n".join(" ".join(cell for cell in row if cell) for row in rows)
    return content


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "models_ready": models_ready()})


@app.get("/api/metrics")
def metrics():
    path = os.path.join(ROOT, "models", "metrics.json")
    if not os.path.exists(path):
        return jsonify({"available": False, "message": "Train the models to create metrics.json."})
    with open(path, "r", encoding="utf-8") as file:
        return jsonify({"available": True, "metrics": json.load(file)})


@app.get("/api/samples")
def samples():
    return jsonify({"samples": [
        "This Agreement shall be governed by the laws of the State of New York.",
        "The supplier shall maintain commercial general liability insurance with limits of not less than $2,000,000.",
        "Neither party may assign this Agreement without the prior written consent of the other party."
    ]})


@app.post("/api/analyze")
def analyze():
    try:
        if "file" in request.files:
            text = read_uploaded_file(request.files["file"])
        else:
            payload = request.get_json(silent=True) or {}
            text = payload.get("text", "")
        if not isinstance(text, str) or not text.strip():
            return jsonify({"error": "Please provide contract text or upload a .txt/.csv file."}), 400
        payload = request.get_json(silent=True) or {}
        ner_tau = float(payload.get("ner_tau", request.form.get("ner_tau", 0.85)))
        clause_tau = float(payload.get("clause_tau", request.form.get("clause_tau", 0.70)))
        if not 0 <= ner_tau <= 1 or not 0 <= clause_tau <= 1:
            return jsonify({"error": "Confidence thresholds must be between 0 and 1."}), 400
        if not models_ready():
            return jsonify({"error": "Trained models are not installed yet. Follow the Training section in README.md."}), 503
        result = get_engine().analyze(text, ner_tau, clause_tau)
        result["text_length"] = len(text)
        result["thresholds"] = {"ner": ner_tau, "clause": clause_tau}
        result["notice"] = "Decision support only. A qualified lawyer must review all extracted clauses and entities."
        return jsonify(result)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    except Exception as error:
        app.logger.exception("Analysis failed")
        return jsonify({"error": "Analysis failed. Check the server log for details."}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
