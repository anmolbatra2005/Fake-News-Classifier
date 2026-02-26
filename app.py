from flask import Flask, request, jsonify
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import os

# ---------------- CONFIG ----------------
MODEL_DIR = "model/bert-fake-news"
MAX_LEN = 256
LABEL_MAP = {0: "FAKE", 1: "REAL"}
# ----------------------------------------

app = Flask(__name__)

# --------- LOAD MODEL & TOKENIZER --------
if not os.path.exists(MODEL_DIR):
    raise FileNotFoundError(f"Model directory not found: {MODEL_DIR}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()
# ----------------------------------------

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)

    if not data or "text" not in data:
        return jsonify({"error": "text field is required"}), 400

    text = data["text"]

    encoding = tokenizer(
        text,
        max_length=MAX_LEN,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        prediction = torch.argmax(outputs.logits, dim=1).item()

    return jsonify({
        "prediction": LABEL_MAP[prediction]
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
