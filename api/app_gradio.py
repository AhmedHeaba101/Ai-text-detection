"""Optional Gradio front end (live prediction). Run from the project root: python api/app_gradio.py"""
import os, torch, gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
KEYS = ["distilbert", "bert_base", "roberta_base", "albert_base", "electra_small", "deberta_v3_small"]
reg = {}
for k in KEYS:
    p = os.path.join(MODELS_DIR, k)
    if os.path.isdir(p):
        reg[k] = (AutoTokenizer.from_pretrained(p), AutoModelForSequenceClassification.from_pretrained(p).eval())
def predict(text, model_name):
    if not text or len(text.strip()) < 20: return {"Human": 0.0, "AI": 0.0}
    tok, mdl = reg[model_name]
    enc = tok(text, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad(): pr = torch.softmax(mdl(**enc).logits, -1)[0]
    return {"Human": float(pr[0]), "AI": float(pr[1])}
demo = gr.Interface(fn=predict, inputs=[gr.Textbox(lines=8, label="Type or paste text (live)"),
        gr.Dropdown(list(reg), value=list(reg)[0], label="Model")], outputs=gr.Label(num_top_classes=2),
        live=True, title="AI vs Human Text Detector")
if __name__ == "__main__": demo.launch()
