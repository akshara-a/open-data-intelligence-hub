import os
import json
import torch
import torch.nn as nn
import spacy
from transformers import AutoTokenizer, AutoModel
from sklearn.preprocessing import LabelEncoder

# ---------------- CONFIGURATION & SETUP ----------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_PATH = "outputs"
os.makedirs(OUTPUT_PATH, exist_ok=True)

print(f"Using device: {DEVICE}")

# Load spaCy for deterministic NER and character span extraction
nlp = spacy.load("en_core_web_sm")

# Load lightweight BERT tokenizer & model for embeddings
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
bert_model = AutoModel.from_pretrained("bert-base-uncased").to(DEVICE)
bert_model.eval()

# ---------------- MOCK LEGAL CONTRACT DATA ----------------
# Built-in samples to avoid external dataset dependencies
contracts_data = [
    {
        "text": "The company Acme Corp shall indemnify and hold harmless the client for any losses arising from breach of contract by October 12, 2026, up to $50,000.",
        "label": "Indemnification"
    },
    {
        "text": "In no event shall either party be liable for indirect damages, and total liability is limited to $10,000 as agreed on January 15, 2025.",
        "label": "Limitation of Liability"
    },
    {
        "text": "Neither party shall be responsible for failure to fulfill obligations due to causes beyond its reasonable control, including acts of God or war.",
        "label": "Force Majeure"
    }
]

# ---------------- MODEL ARCHITECTURE ----------------
class BertBiLSTMClassifier(nn.Module):
    def __init__(self, num_classes, hidden_dim=128):
        super(BertBiLSTMClassifier, self).__init__()
        # BERT hidden size is 768 for bert-base-uncased
        self.lstm = nn.LSTM(768, hidden_dim, batch_first=True, bidirectional=True)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)
        
    def forward(self, embeddings):
        # embeddings shape: (batch_size, seq_len, 768)
        lstm_out, (hn, cn) = self.lstm(embeddings)
        # Take the final forward and backward hidden states
        hidden_cat = torch.cat((hn[-2], hn[-1]), dim=1)
        logits = self.classifier(hidden_cat)
        return logits

# Encode labels
le = LabelEncoder()
texts = [item["text"] for item in contracts_data]
labels = [item["label"] for item in contracts_data]
encoded_labels = le.fit_transform(labels)

model = BertBiLSTMClassifier(num_classes=len(le.classes_)).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ---------------- TRAINING LOOP (FAST DEMO) ----------------
print("\n--- Training BiLSTM Clause Classifier ---")
model.train()
for epoch in range(5):
    total_loss = 0
    for text, label in zip(texts, encoded_labels):
        optimizer.zero_grad()
        
        # Tokenize and get BERT embeddings
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEVICE)
        with torch.no_grad():
            outputs = bert_model(**inputs)
            embeddings = outputs.last_hidden_state # (1, seq_len, 768)
            
        label_tensor = torch.tensor([label], dtype=torch.long).to(DEVICE)
        logits = model(embeddings)
        loss = criterion(logits, label_tensor)
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/5 | Loss: {total_loss:.4f}")

# ---------------- INFERENCE & ENTITY EXTRACTION ----------------
print("\n--- Running Inference & Entity Extraction ---")
model.eval()
results = []

for item in contracts_data:
    text = item["text"]
    
    # 1. Clause Classification
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEVICE)
    with torch.no_grad():
        embeddings = bert_model(**inputs).last_hidden_state
        logits = model(embeddings)
        probs = torch.softmax(logits, dim=1)
        pred_idx = torch.argmax(probs).item()
        confidence = probs[0][pred_idx].item()
        category = le.inverse_transform([pred_idx])[0]

    # 2. Deterministic Entity Extraction using spaCy (ORG, DATE, MONEY)
    doc = nlp(text)
    entities = []
    for ent in doc.ents:
        if ent.label_ in ["ORG", "DATE", "MONEY"]:
            entities.append({
                "text": ent.text,
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char
            })

    results.append({
        "clause": text,
        "classification": {
            "category": category,
            "confidence": round(confidence, 4)
        },
        "entities": entities
    })

# Format final output structure
final_output = {
    "document": "sample_contract.txt",
    "results": results
}

# Save to JSON
output_file = os.path.join(OUTPUT_PATH, "legal_analysis.json")
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(final_output, f, indent=4)

print(f"\nSuccessfully generated analysis! Saved to {output_file}")
print(json.dumps(final_output, indent=4))