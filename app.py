import gradio as gr
import joblib
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from common import MODELS
from prepare_data import clean
from rules import priority_and_action

path = MODELS / "distilbert"
tk = AutoTokenizer.from_pretrained(path)
model = AutoModelForSequenceClassification.from_pretrained(path).eval()
cat_path = MODELS / "categories.joblib"
cats = joblib.load(cat_path) if cat_path.exists() else None
COLS = ["quality", "delivery", "size", "price", "service"]

def analyze(review):
    text = clean(review)
    if not text:
        return "", "", "", ""
    with torch.no_grad():
        negative = model(**tk(text, truncation=True, max_length=128, return_tensors="pt")).logits.argmax().item() == 0
    found = [c for c, v in zip(COLS, cats.predict([text])[0]) if v] if negative and cats else []
    priority, action = priority_and_action(negative, found, text)
    return "negative" if negative else "positive", ", ".join(found) or "none", priority, action

gr.Interface(analyze, gr.Textbox(lines=5, label="Review"),
             [gr.Textbox(label=n) for n in ["Sentiment", "Complaint", "Priority", "Action"]],
             title="Customer Feedback Analyzer").launch()
