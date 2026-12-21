# AI-Generated vs Human Text Detection (DSC 311 \- Fall 2026\)

**Track:** NLP \- Detection (Idea \#5) \| **Task:** binary classification (0 \= Human, 1 \= AI) \| **Main metric:** F1

## 1\. Dataset

- **Source:** Kaggle "AI vs Human Text" (`shanegerami/ai-vs-human-text`), columns `text` and `generated` (renamed to `label`: 0 \= Human, 1 \= AI).  
- **Raw size:** 487,235 texts.  
- **Cleaning (notebook 00):** removed missing values, normalized whitespace, dropped texts shorter than 50 characters, texts that appeared with conflicting labels, and exact duplicates. Result: **464,682 texts** (284,915 Human / 179,767 AI).  
- **Our variant:** balanced subset of **20,000 texts (10,000 per class)**, sampled with `VARIANT_SEED = 24`.  
- **Split:** 80 / 10 / 10 stratified with `random_state = 42` \-\> **16,000 train / 2,000 validation / 2,000 test**. The splits are saved in `data/` and reused by every notebook; an assertion checks that no text appears in two splits (no leakage).  
- **Preprocessing:** light cleaning only for the Transformers (they work on raw text; tokenizer truncation at 256 tokens). Lowercasing, English stop-word removal and 1-2 gram TF-IDF are applied inside the baseline only.

## 2\. Models compared (same split, seed and budget)

**Baseline:** TF-IDF \+ Logistic Regression / LinearSVC (the better one on validation is kept).

| \# | Model | Hugging Face checkpoint | Notebook |
| :---- | :---- | :---- | :---- |
| 1 | DistilBERT | `distilbert-base-uncased` | `01_distilbert.ipynb` |
| 2 | BERT-base | `bert-base-uncased` | `02_bert_base.ipynb` |
| 3 | RoBERTa-base | `roberta-base` | `03_roberta_base.ipynb` |
| 4 | ALBERT-base | `albert-base-v2` | `04_albert_base.ipynb` |
| 5 | ELECTRA-small | `google/electra-small-discriminator` | `05_electra_small.ipynb` |
| 6 | DeBERTa-v3-small | `microsoft/deberta-v3-small` | `06_deberta_v3_small.ipynb` |

**Training budget (all models):** 3 epochs, learning rate 2e-5, batch size 16, max length 256, weight decay 0.01, seed 42, best checkpoint chosen on validation F1. The test set is used once, for the final evaluation. Training was done on a Google Colab T4 GPU.

**Documented exception (DeBERTa-v3-small):** it is trained in float32 (`fp16=False`) with a linear warm-up of 300 steps (`warmup_steps=300`). Our first attempt without warm-up produced NaN weights (accuracy 0.5), so warm-up was added to stabilize training. All other hyperparameters are identical to the other models.

## 3\. Results (test set)

| Model | Accuracy | Precision | Recall | F1 | Params (M) | Size (MB) | Train time (min) | Inference (ms/sample) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| ALBERT-base | 0.9930 | 0.9960 | 0.9900 | 0.9930 | 11.7 | 46.7 | 16.2 | 7.35 |
| DeBERTa-v3-small | 0.9920 | 0.9891 | 0.9950 | 0.9920 | 141.9 | 567.6 | 29.9 | 13.51 |
| Baseline (tfidf\_linearsvc) | 0.9895 | 0.9959 | 0.9830 | 0.9894 | \- | 9.1 | 0.3 | 0.49 |
| BERT-base | 0.9890 | 0.9832 | 0.9950 | 0.9891 | 109.5 | 438.0 | 12.0 | 4.05 |
| RoBERTa-base | 0.9885 | 0.9813 | 0.9960 | 0.9886 | 124.6 | 498.6 | 12.5 | 5.86 |
| DistilBERT | 0.9860 | 0.9783 | 0.9940 | 0.9861 | 67.0 | 267.8 | 6.8 | 2.96 |
| ELECTRA-small | 0.9825 | 0.9680 | 0.9980 | 0.9828 | 13.5 | 54.2 | 4.2 | 1.82 |
| DeBERTa-v3-small \+ LoRA | 0.9735 | 0.9531 | 0.9960 | 0.9741 | 0.1 | 0.6 | 21.0 | 11.46 |

![Model comparison](docs/comparison.png)

![Accuracy vs speed vs size trade-off](docs/tradeoff.png)

## 4\. Analysis

- **Best model by F1:** ALBERT-base (F1 \= 0.9930, accuracy \= 0.9930, precision \= 0.9960, recall \= 0.9900).  
- **Top 3 by F1:** ALBERT-base (0.9930), DeBERTa-v3-small (0.9920), BERT-base (0.9891).  
- **F1 range across the 6 fine-tuned models:** 0.9828 to 0.9930 (difference 0.0102). The test set has 2,000 texts, so a difference of 0.001 in accuracy is about 2 texts; small gaps between the top models are therefore not strong evidence.  
- **Baseline:** Baseline (tfidf\_linearsvc), F1 \= 0.9894. The best Transformer improves F1 by \+0.0035 over the baseline; the weakest Transformer is \-0.0067 relative to it.  
- **Smallest model:** ALBERT-base (46.7 MB, F1 \= 0.9930). **Largest:** DeBERTa-v3-small (567.6 MB).  
- **Fastest inference:** ELECTRA-small (1.82 ms/sample on a T4 GPU, F1 \= 0.9828). **Slowest:** DeBERTa-v3-small (13.51 ms/sample).  
- **Trade-off:** ALBERT-base reaches the highest F1 but needs 46.7 MB and 7.35 ms/sample, while ALBERT-base is 1.0x smaller with an F1 difference of \+0.0000.  
- **Note on timing:** the baseline inference time was measured on CPU (full TF-IDF \+ classifier pipeline), while the Transformer times were measured on a Colab T4 GPU, so they are not directly comparable.

**Error analysis and limitations**

- All models are evaluated on a 2,000-text test set drawn from a single dataset; results show performance on this dataset only and we did not test on texts from other generators or domains.  
- Scores close to 1.0 can indicate that the dataset has strong stylistic or topical differences between the two classes. The model may exploit these cues, which would not necessarily transfer to other data.  
- The LIME explanations in the notebooks show which words push a prediction towards Human or AI, including for wrongly classified texts, and are used to inspect the errors.

## 5\. Explainability

LIME examples (correct and wrong predictions) are inside every model notebook (01-06), and SHAP examples are inside the DeBERTa notebook (06).

## 6\. Bonus features

- **Real-time client:** `frontend/index.html` sends the text to the FastAPI backend while the user types.  
- **FastAPI backend:** `api/app.py` (health endpoint, prediction endpoint, model selection, input validation, Swagger UI at `/docs`).  
- **Small front end:** `frontend/index.html` (and optional `api/app_gradio.py`).  
- **LoRA vs full fine-tuning** (`notebooks/07_bonus_lora.ipynb`, DeBERTa-v3-small):

| Method | Trainable params (M) | Size (MB) | F1 | Train time (min) | Inference (ms/sample) |
| :---- | :---- | :---- | :---- | :---- | :---- |
| Full fine-tuning | 141.90 | 567.6 | 0.9920 | 29.9 | 13.51 |
| LoRA (r=8, alpha=16, lr 2e-4) | 0.149 | 0.6 | 0.9741 | 21.0 | 11.46 |

LoRA trains 0.11% of the parameters and its adapter is 946x smaller than the full model file, with an F1 change of \-0.0179. Inference time is not faster because the adapter is applied on top of the base model.

- - **Quantization** (`notebooks/08_bonus_quantization.ipynb`): dynamic INT8 quantization of the Linear layers, evaluated on CPU with 300 test texts (157 Human / 143 AI).

| Model | Version | Accuracy | F1 | CPU inference (ms/sample) | Size (MB) |
|---|---|---|---|---|---|
| DistilBERT | FP32 original | 0.9833 | 0.9828 | 299.4 | 267.9 |
| DistilBERT | INT8 quantized | 0.9767 | 0.9761 | 212.3 | 138.7 |

The INT8 model is 48.2% smaller and 1.41x faster on CPU, with an F1 change of -0.0067 (7 instead of 5 Human texts misclassified as AI; predictions agree on 99.33% of the 300 texts). Timing is a single run on a shared Colab CPU, so it is only indicative.

Our first attempt used ALBERT-base: its INT8 version collapsed (accuracy 0.4767, F1 0.6456, i.e. it predicted AI for every text), so ALBERT is not a suitable candidate for dynamic quantization and we report DistilBERT instead.

## 7\. Repository structure

```
data/        train/val/test splits (generated by notebook 00)
notebooks/   00 shared (EDA, preprocessing, baseline) | 01-06 one per model | 07 LoRA | 08 quantization | 99 final comparison
models/      saved fine-tuned models (download link below)
results/     per-model metrics (json) written by the notebooks
docs/        comparison table and graphs, LoRA / quantization tables, cover sheet
api/         FastAPI backend (app.py) and optional Gradio app
frontend/    real-time web client (index.html)
```

## 8\. How to run

**Google Colab (recommended):** upload the folder to Google Drive as `MyDrive/AI_Text_Detection_Project`, open each notebook with Colab and choose Runtime \-\> T4 GPU (CPU is enough for notebooks 08 and 99). The first cell of every notebook mounts Drive and moves into the project folder. Run in this order: `00` \-\> `01` ... `06` \-\> `07` \-\> `08` \-\> `99`.

**Locally:** `pip install -r requirements.txt`, then run the notebooks from the project root.

**API and real-time client:**

```sh
uvicorn api.app:app --reload     # Swagger UI at http://127.0.0.1:8000/docs
# then open frontend/index.html in a browser
```

Endpoints: `GET /health`, `GET /models`, `POST /predict` with a JSON body containing `text` and `model` (for example `roberta_base`). Models are loaded once at startup, the model is selected per request, and invalid input returns a clear error.

## 9\. Saved models

Download :https\://drive.google.com/drive/folders/1wULU4WRDul1zOyOXPDa-r6Z5Baqy30ff?usp=sharing

## 10\. Team roles:

\| Name \| GitHub Username \| Role \|

\| Ahmed Ebrahim \| AhmedHeaba101  \| Data acquisition, preprocessing, baselines, DistilBERT \|&nbsp;&nbsp;



\| Member 2 \| username2 \| BERT-base, hyperparameter documentation \|

\| Ahmed Reda \| ahmedreda200006 \| RoBERTa-base, error analysis \|

\| Member 4 \| username4 \| ALBERT-base, size / latency benchmarking \|

\| zeyad gomaa \| zeyaadd \| ELECTRA-small, FastAPI , Gradio  \|

\| Member 6 \| username6 \| DeBERTa-v3-small, LoRA, FastAPI, front end, GitHub \|

&nbsp;
