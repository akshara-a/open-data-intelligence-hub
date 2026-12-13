"""Train BPE, Word2Vec, CRF NER and a clause classifier from CUAD JSON."""
import argparse
import json
import os
import random
import re
from collections import Counter

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from scipy.sparse import hstack
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, normalizers
from gensim.models import Word2Vec
import sklearn_crfsuite

from nlp.common import clean_text, split_sentences, tokenize_with_offsets
from nlp.features import sentence_to_features
from nlp.noise import add_ocr_noise

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

QUESTION_LABELS = {
    "cap on liability": "Limitation of Liability",
    "uncapped liability": "Limitation of Liability",
    "cap/uncapped liability": "Limitation of Liability",
    "liquidated damages": "Liquidated Damages",
    "insurance": "Insurance",
    " warranty": "Warranty",
    "governing law": "Governing Law",
    "anti-assignment": "Anti-Assignment",
    "change of control": "Change of Control",
    "non-compete": "Non-Compete",
    "exclusivity": "Exclusivity",
    "audit rights": "Audit Rights",
    "termination for convenience": "Termination for Convenience",
    "covenant not to sue": "Covenant Not to Sue",
}


def read_cuad(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def extract_training_data(dataset):
    texts, labels, party_names = [], [], set()
    contracts = dataset.get("data", dataset if isinstance(dataset, list) else [])
    for contract in contracts:
        for paragraph in contract.get("paragraphs", []):
            context = paragraph.get("context", "")
            if context:
                texts.append(context)
            for qa in paragraph.get("qas", []):
                question = qa.get("question", "").lower()
                label = None
                for key, value in QUESTION_LABELS.items():
                    if key.strip() in question:
                        label = value
                        break
                if "indemnification" in question:
                    label = "Indemnification"
                elif "force majeure" in question:
                    label = "Force Majeure"
                if label:
                    for answer in qa.get("answers", []):
                        answer_text = clean_text(answer.get("text", ""))
                        if len(answer_text) >= 20:
                            texts.append(answer_text)
                            labels.append((answer_text, label))
    # CUAD contract titles often include the counterparty; these are silver labels only.
    for contract in contracts:
        title = clean_text(contract.get("title", ""))
        if title:
            party_names.add(title)
    return texts, labels, party_names


def build_ner_data(texts, party_names):
    X, y = [], []
    date_pattern = re.compile(r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4})\b", re.I)
    money_pattern = re.compile(r"(?:\$|USD\s*)\s?\d[\d,]*(?:\.\d{2})?\b", re.I)
    org_pattern = re.compile(r"\b[A-Z][A-Za-z&.,'-]*(?:\s+[A-Z][A-Za-z&.,'-]*){1,4}\s+(?:Inc\.?|LLC|Ltd\.?|Corporation|Corp\.?|Company|Co\.)\b")
    for text in texts:
        for sentence in split_sentences(text)[:80]:
            tokens = tokenize_with_offsets(sentence)
            tags = ["O"] * len(tokens)
            spans = []
            for pattern, tag in [(date_pattern, "DATE"), (money_pattern, "MONEY"), (org_pattern, "ORG")]:
                spans.extend((m.start(), m.end(), tag) for m in pattern.finditer(sentence))
            for name in party_names:
                if len(name) > 4:
                    spans.extend((m.start(), m.end(), "ORG") for m in re.finditer(re.escape(name), sentence, re.I))
            for start, end, tag in spans:
                matched = [i for i, token in enumerate(tokens) if token["start"] < end and token["end"] > start]
                for position, token_index in enumerate(matched):
                    tags[token_index] = ("B-" if position == 0 else "I-") + tag
            if tokens:
                X.append(sentence_to_features(sentence))
                y.append(tags)
    return X, y


def mean_embedding(text, word_vectors, tokenizer, dimension=24):
    vectors = []
    for token in tokenizer.encode(text).tokens:
        token = token.lower()
        if token in word_vectors:
            vectors.append(word_vectors[token])
    return np.mean(vectors, axis=0) if vectors else np.zeros(dimension, dtype=float)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuad", required=True, help="Path to CUAD_v1.json")
    parser.add_argument("--ner-sents", type=int, default=20000)
    args = parser.parse_args()
    os.makedirs("models", exist_ok=True)
    dataset = read_cuad(args.cuad)
    raw_texts, clause_pairs, party_names = extract_training_data(dataset)
    if len(clause_pairs) < 10:
        raise SystemExit("Not enough CUAD answer spans were found. Check that this is the original CUAD_v1.json file.")

    # Train a BPE tokenizer on contract text and OCR-augmented copies.
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.NFKC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(vocab_size=6000, special_tokens=["[UNK]", "[PAD]", "[CLS]", "[SEP]"])
    corpus = raw_texts[:]
    corpus.extend(add_ocr_noise(text, seed=i) for i, text in enumerate(raw_texts[: min(5000, len(raw_texts))]))
    tokenizer.train_from_iterator(corpus, trainer=trainer)
    tokenizer.save("models/bpe_tokenizer.json")

    token_sentences = []
    for text in corpus:
        pieces = tokenizer.encode(text).tokens
        if pieces:
            token_sentences.append([piece.lower() for piece in pieces])
    w2v = Word2Vec(sentences=token_sentences, vector_size=24, window=5, min_count=1, workers=1, seed=SEED, epochs=8)
    w2v.save("models/word2vec.model")

    ner_X, ner_y = build_ner_data(raw_texts[: args.ner_sents], party_names)
    if not ner_X:
        raise SystemExit("No NER training sentences could be created from the CUAD text.")
    crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.1, c2=0.1, max_iterations=100, all_possible_transitions=True)
    crf.fit(ner_X, ner_y)
    joblib.dump(crf, "models/ner_crf.joblib")

    # Weak labels for the two categories that CUAD does not annotate directly.
    for text in raw_texts:
        for sentence in split_sentences(text):
            lower = sentence.lower()
            if "indemnif" in lower and len(sentence) >= 25:
                clause_pairs.append((sentence, "Indemnification"))
            if ("force majeure" in lower or "act of god" in lower) and len(sentence) >= 25:
                clause_pairs.append((sentence, "Force Majeure"))

    clause_texts = [item[0] for item in clause_pairs]
    clause_labels = [item[1] for item in clause_pairs]
    # Add deterministic negative examples from paragraph snippets.
    for text in raw_texts[: min(len(raw_texts), len(clause_texts))]:
        sentences = split_sentences(text)
        if sentences:
            clause_texts.append(" ".join(sentences[:2])[:1200])
            clause_labels.append("Other")
    bpe_texts = [" ".join(tokenizer.encode(text).tokens) for text in clause_texts]
    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True, min_df=1, token_pattern=r"(?u)\b\w+\b")
    X_tfidf = tfidf.fit_transform(bpe_texts)
    embeddings = np.vstack([mean_embedding(text, w2v.wv, tokenizer) for text in clause_texts])
    X_all = hstack([X_tfidf, embeddings]).tocsr()
    classifier = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)
    classifier.fit(X_all, clause_labels)
    joblib.dump(tfidf, "models/clause_tfidf.joblib")
    joblib.dump(classifier, "models/clause_classifier.joblib")

    metrics = {
        "training_examples": len(clause_texts),
        "clause_answer_examples": len(clause_pairs),
        "ner_training_sentences": len(ner_X),
        "clause_labels": sorted(set(clause_labels)),
        "notes": "CUAD does not provide ORG/DATE/MONEY labels. NER labels are silver labels; Indemnification and Force Majeure are weak keyword-derived labels when present. Training metrics are not a substitute for a held-out human-labelled evaluation set."
    }
    with open("models/metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    print(json.dumps(metrics, indent=2))
    print("Training complete. Models saved in backend/models/")


if __name__ == "__main__":
    main()
