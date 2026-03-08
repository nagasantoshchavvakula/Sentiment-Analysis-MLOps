import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.utils import load_config

config = load_config()

MODEL_PATH = "models/trained/model"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(device)

model.eval()


def predict(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=config["model"]["max_length"]
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.softmax(outputs.logits, dim=1)

    label = torch.argmax(probs).item()
    confidence = probs[0][label].item()

    sentiment_label = "positive" if label == 1 else "negative"

    return label, confidence, sentiment_label