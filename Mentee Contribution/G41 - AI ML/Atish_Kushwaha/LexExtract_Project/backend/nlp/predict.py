"""Load trained models and return extraction-only predictions."""
import json
import os
import re
import joblib
import numpy as np
from scipy.sparse import hstack
from gensim.models import Word2Vec
from tokenizers import Tokenizer
from .common import tokenize_with_offsets
from .features import sentence_to_features

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")


def models_ready():
    required = ["bpe_tokenizer.json", "word2vec.model", "ner_crf.joblib", "clause_tfidf.joblib", "clause_classifier.joblib"]
    return all(os.path.exists(os.path.join(MODEL_DIR, name)) for name in required)


class LexExtractEngine:
    def __init__(self):
        if not models_ready():
            raise FileNotFoundError("Trained models are missing. Run: python train.py --cuad ../data/CUAD_v1/CUAD_v1.json")
        self.tokenizer = Tokenizer.from_file(os.path.join(MODEL_DIR, "bpe_tokenizer.json"))
        self.w2v = Word2Vec.load(os.path.join(MODEL_DIR, "word2vec.model"))
        self.crf = joblib.load(os.path.join(MODEL_DIR, "ner_crf.joblib"))
        self.tfidf = joblib.load(os.path.join(MODEL_DIR, "clause_tfidf.joblib"))
        self.classifier = joblib.load(os.path.join(MODEL_DIR, "clause_classifier.joblib"))

    def _embedding(self, text):
        pieces = [piece.lower() for piece in self.tokenizer.encode(text).tokens]
        vectors = [self.w2v.wv[piece] for piece in pieces if piece in self.w2v.wv]
        return np.mean(vectors, axis=0) if vectors else np.zeros(24)

    def _sentences(self, text):
        # Keep absolute offsets by locating each sentence in the original text.
        result = []
        for match in re.finditer(r"[^\n.!?]+(?:[.!?]+|$)", text):
            value = match.group(0)
            left = len(value) - len(value.lstrip())
            right_value = value.strip()
            if right_value:
                start = match.start() + left
                result.append((right_value, start, start + len(right_value)))
        return result

    def analyze(self, text, ner_tau=0.85, clause_tau=0.70):
        entities = []
        for sentence, base, _ in self._sentences(text):
            tokens = tokenize_with_offsets(sentence)
            if not tokens:
                continue
            features = sentence_to_features(sentence)
            tags = self.crf.predict_single(features)
            marginals = self.crf.predict_marginals_single(features)
            active = None
            for index, (token, tag, probs) in enumerate(zip(tokens, tags, marginals)):
                probability = float(probs.get(tag, 0.0))
                if tag.startswith("B-"):
                    if active:
                        self._append_entity(entities, active, ner_tau)
                    active = {"start": base + token["start"], "end": base + token["end"], "label": tag[2:], "confidence": probability}
                elif tag.startswith("I-") and active and active["label"] == tag[2:]:
                    active["end"] = base + token["end"]
                    active["confidence"] = min(active["confidence"], probability)
                else:
                    if active:
                        self._append_entity(entities, active, ner_tau)
                        active = None
            if active:
                self._append_entity(entities, active, ner_tau)

        for entity in entities:
            entity["text"] = text[entity["start"]:entity["end"]]

        clauses = []
        for sentence, start, end in self._sentences(text):
            if len(sentence) < 25:
                continue
            bpe_text = " ".join(self.tokenizer.encode(sentence).tokens)
            tfidf_row = self.tfidf.transform([bpe_text])
            embedding_row = self._embedding(sentence).reshape(1, -1)
            row = hstack([tfidf_row, embedding_row]).tocsr()
            probabilities = self.classifier.predict_proba(row)[0]
            best_index = int(np.argmax(probabilities))
            label = self.classifier.classes_[best_index]
            confidence = float(probabilities[best_index])
            if label != "Other" and confidence >= clause_tau:
                clause_entities = [entity for entity in entities if entity["start"] < end and entity["end"] > start]
                clauses.append({"start": start, "end": end, "label": str(label), "confidence": round(confidence, 4), "text": text[start:end], "entities": clause_entities})

        # Final integrity check: every returned span must match the submitted text.
        for item in entities + clauses:
            assert text[item["start"]:item["end"]] == item["text"]
        return {"entities": entities, "clauses": clauses}

    @staticmethod
    def _append_entity(output, item, threshold):
        if item["confidence"] >= threshold:
            output.append({"start": item["start"], "end": item["end"], "text": "", "label": item["label"], "confidence": round(float(item["confidence"]), 4)})
