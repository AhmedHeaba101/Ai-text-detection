# DeBERTa-v3-small - AI vs Human text detector (DSC 311)

Model card for the DeBERTa-v3-small model in this project. DSC 311 NLP track, binary classification: `0 = Human`, `1 = AI`.

The checkpoint is `microsoft/deberta-v3-small` loaded through `AutoModelForSequenceClassification` with `num_labels = 2`, so a fresh two-label classification head sits on top of the pretrained encoder and is trained from scratch while the encoder is fine-tuned. The notebook's own framing of the architecture: DeBERTa separates a word's content from its position (disentangled attention), and it is strong for its size. In this configuration it has 141.90 M parameters, the largest of the six fine-tuned models in the project.

## Checkpoint and training setup

- Base checkpoint: `microsoft/deberta-v3-small` (Hugging Face), loaded in float32.
- Notebook: `notebooks/06_deberta_v3_small.ipynb`
- Data: the shared splits every model in the project uses, built in notebook 00 and loaded here from `data/train.csv`, `data/val.csv`, `data/test.csv` - 16,000 train, 2,000 validation, 2,000 test, balanced 50 / 50 in train. The test set is used once, for the final evaluation.
- Hyperparameters, same budget as the other five models: 3 epochs, learning rate 2e-5, batch size 16 (evaluation batch 64), max length 256, weight decay 0.01, warmup 300 steps, seed 42, fp16 off. The best checkpoint is chosen on validation F1 (`load_best_model_at_end`, `save_total_limit = 1`).
- Tokenization: the model's own `AutoTokenizer`, truncation at `MAX_LEN = 256`, dynamic padding through `DataCollatorWithPadding` rather than padding every batch to 256.
- Hardware: Google Colab with a CUDA GPU (`device: cuda`). Training ran without diverging - training loss fell from about 0.66 to under 0.02 over the 3 epochs, and the notebook checks for NaN weights afterwards (none found).
- Training time: 1,796 s (about 29.9 min), measured around `trainer.train()`.

## Test-set results

From `results/deberta_v3_small.json`:

| Metric | Value |
| :---- | :---- |
| Accuracy | 0.9920 |
| Precision | 0.9891 |
| Recall | 0.9950 |
| F1 | 0.9920 |
| Parameters | 141.90 M |
| Model size | 567.6 MB |
| Training time | 1,796 s (about 29.9 min) |
| Inference | 13.51 ms/sample (CUDA GPU) |

Precision, recall and F1 are binary with AI as the positive class. The notebook's confusion matrix shows where the 0.9920 comes from: of 1,000 human texts, 989 were called Human and 11 were called AI; of 1,000 AI texts, 995 were called AI and 5 were called Human. That is 16 errors in 2,000, and the per-class report rounds to 0.99 precision and 0.99 recall on both classes.

Validation F1 rose at every one of the three epochs (roughly 0.981 at epoch 1, 0.985 at epoch 2, 0.992 at epoch 3), so the checkpoint picked at the end of training was still improving when the budget ran out.

Where it sits in the comparison (`docs/results_table.md`): of the six fine-tuned models, DeBERTa-v3-small has the second-highest F1 (0.9920, behind ALBERT-base at 0.9930) with a high recall (0.9950), but it is also the largest and the most expensive - most parameters (141.90 M), largest weights (567.6 MB), longest training (1,796 s) and slowest inference (13.51 ms/sample). On a 2,000-text test set 0.001 of accuracy is about two texts, so the gaps between the top models are small.

## Model size and inference cost

- Size: 567.6 MB, measured as the size of the `.safetensors` weights written to `models/deberta_v3_small`. That is fp32 - `fp16` is off in this notebook, so no half-precision or quantized variant of this checkpoint is measured here.
- Inference: 13.51 ms per sample, measured on the first 256 test texts in batches of 32, after a 32-text warm-up and with `torch.cuda.synchronize()` around the timed loop, on the same GPU the model was trained on.
- The trained weights are not in this repository or on this branch; the notebook saves them to `models/deberta_v3_small/` inside the Colab project folder.

## Explainability with SHAP (section 8)

Section 8 wraps the fine-tuned model in a `transformers` `text-classification` pipeline (`top_k=None`, truncation at 256) and hands it to `shap.Explainer`, then draws `shap.plots.text` for the first three test texts. That gives token-level Shapley values: each token gets a bar showing how much it moved the model's score for Human and for AI, with the tokens coloured by which side they push toward, and the tokens are laid out in reading order so the explanation stays attached to the sentence.

What it found is not recorded. The SHAP cell in the saved notebook shows `Output hidden; open in https://colab.research.google.com to view.`, so the plots were never stored: there are no token attributions, no per-example findings and no summary from SHAP anywhere in the notebook or in `results/deberta_v3_small.json`. The card therefore cannot say which words drove the three examples. Re-running that cell needs the trained weights, which are not in the repository.

## Explainability with LIME (section 7)

Section 7 explains individual predictions with `LimeTextExplainer` (`class_names = ["Human", "AI"]`, 10 features, 300 perturbations), on two correct and two incorrect test examples, explaining the AI class each time. The notebook prints the true and predicted labels and draws the word-attribution plot for each example.

- Correct example, true Human, predicted Human: `Think`, `people`, `texting`, `test`, `phone`, `heard` and `is` all pushed the score away from AI, `Think` and `people` hardest, with only `did` and `who` pushing faintly toward AI.
- Correct example, true Human, predicted Human: `Next`, `then`, `hard`, `didn`, `occur`, `said`, `runs` and `at` pushed away from AI, `caught` pushed slightly toward it.
- Wrong example, true Human, predicted AI: `brains`, `more`, `responsibility`, `mind` and `career` pushed toward AI and outweighed `teacher`, `her`, `able` and `Students` pushing the other way. The words that carried the mistake are abstract school-and-career vocabulary (`brains`, `responsibility`, `mind`, `career`).
- Wrong example, true AI, predicted Human: `example`, `life`, `However` and `Making` pushed toward AI, but `Students`, `understanding`, `will`, `for` and `always` pulled harder toward Human.

Read together with the confusion matrix, the correct examples are carried by many small content-word signals spread across the sentence, and the mistakes are the opposite case: a few plausible words in the right direction outweigh the rest of the text. LIME explains the score, not the label - it shows which tokens moved the prediction, not whether the prediction was right.

## Limitations

- The errors are not symmetric: 11 human texts were flagged as AI against 5 AI texts missed, and precision (0.9891) sits below recall (0.9950). For a detector, that means the model's failure mode leans toward accusing human writing of being AI, which is the costlier direction in classroom or editorial use.
- One run, one seed (42), no seed averaging and no cross-validation. The test set is 2,000 texts, so a few thousandths of accuracy is a couple of texts; differences between the top models in the comparison are within that noise.
- The training budget is fixed at 3 epochs for fairness across the team's models, and validation F1 was still rising at epoch 3. No longer schedule, early stopping or learning-rate search was tried for this model, so its result is a floor rather than a tuned ceiling.
- Truncation at 256 tokens: anything after the first 256 tokens of a text never reaches the model, and the notebook does not measure how much of the corpus that cuts.
- Cost: 567.6 MB of fp32 weights and 13.51 ms per sample, the largest and slowest of the six fine-tuned models. No quantized, ONNX or half-precision version is measured in this notebook.
- The notebook loads `data/*.csv` but does not describe the corpus behind them (that is notebook 00): which sources, which languages, which generators produced the AI half. This card therefore cannot claim what the model generalises to beyond those splits, and nothing here tests it on outside text.
- Explainability is thin evidence. The SHAP plots were not saved, so there is no recorded SHAP finding at all, and the LIME section covers 4 hand-picked examples with 300 perturbations, which makes individual word attributions unstable and anecdotal. Neither method shows that the model learned a real signal rather than a dataset artefact.
- No calibration or threshold analysis: the prediction is a plain argmax at 0.5, so the reported confidence is not a calibrated probability.
- Reproducibility: the weights are not in the repository, and the notebook depends on a Colab Drive path, so the numbers can be re-read from `results/deberta_v3_small.json` but not re-derived without fetching the checkpoint from the team's shared Drive folder.
