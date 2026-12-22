# Zeiad Mohamed — DistilBERT + Data + Baseline

This branch holds only my part of the DSC-311 AI Text Detection project:

- `notebooks/00_shared_data_baseline.ipynb` — shared data prep + baseline (TF-IDF + LinearSVC)
- `notebooks/01_distilbert.ipynb` — DistilBERT fine-tuning and evaluation
- `results/baseline.json` — baseline metrics
- `results/distilbert.json` — DistilBERT metrics

The rest of the project (BERT, RoBERTa, ALBERT, ELECTRA, DeBERTa, LoRA, quantization, the final comparison notebook, the API and the frontend) is on `main`.

Trained model files are not committed here because of their size. The saved models are in the Drive folder linked in section 9 of the README on `main`: https://drive.google.com/drive/folders/1wULU4WRDul1zOyOXPDa-r6Z5Baqy30ff?usp=sharing
