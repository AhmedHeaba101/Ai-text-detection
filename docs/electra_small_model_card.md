# ELECTRA-small - AI vs Human text detector (DSC 311)

Model card for the ELECTRA-small model in this project. DSC 311 NLP track, binary classification: `0 = Human`, `1 = AI`.

## Checkpoint and training setup

- Base checkpoint: `google/electra-small-discriminator` (Hugging Face)
- Notebook: `notebooks/05_electra_small.ipynb`
- Data: the shared balanced subset (20,000 texts, 10,000 per class, `VARIANT_SEED = 24`) with the 80 / 10 / 10 stratified split (`random_state = 42`) built in notebook 00. An assertion in the shared notebook checks that no text appears in two splits.
- Hyperparameters, same budget as the other five models: 3 epochs, learning rate 2e-5, batch size 16, max length 256, weight decay 0.01, seed 42. The best checkpoint is chosen on validation F1; the test set is used once, for the final evaluation.
- Hardware: Google Colab T4 GPU.

## Test-set results

From `results/electra_small.json`:

| Metric | Value |
| :---- | :---- |
| Accuracy | 0.9825 |
| Precision | 0.9680 |
| Recall | 0.9980 |
| F1 | 0.9828 |
| Parameters | 13.55 M |
| Model size | 54.2 MB |
| Training time | 249 s (about 4.2 min) |
| Inference | 1.82 ms/sample (T4 GPU) |

Where it sits in the comparison (`docs/results_table.md`): of the six fine-tuned models, ELECTRA-small has the fastest inference, the shortest training time and the smallest footprint after ALBERT-base, and the lowest F1. Recall is the highest of the six (0.9980), so it misses very few AI texts, and the cost shows up in precision (0.9680). F1 across the six spans 0.9828 to 0.9930 on a 2,000-text test set, where 0.001 in accuracy is about two texts, so the gaps between models are small.

## How to load it

The trained weights are not stored in this repository. They are in the team's shared Drive folder linked in the README (`section 9. Saved models`):

https://drive.google.com/drive/folders/1wULU4WRDul1zOyOXPDa-r6Z5Baqy30ff?usp=sharing

1. Download the `electra_small` folder from that Drive folder.
2. Place it at `models/electra_small/` in the project root. This is the path `api/app.py` and `api/app_gradio.py` look for.
3. Load it:

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

path = "models/electra_small"
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForSequenceClassification.from_pretrained(path).eval()

text = "text to classify"
enc = tok(text, truncation=True, max_length=256, return_tensors="pt")
with torch.no_grad():
    probs = torch.softmax(model(**enc).logits, -1)[0]

print("AI" if probs.argmax().item() == 1 else "Human", float(probs.max()))
```

Serving this model through the FastAPI backend and the Gradio app is described in `docs/electra_small_serving.md`.
