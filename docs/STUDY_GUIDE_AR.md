# دليل المذاكرة والمناقشة (Egyptian Arabic)

**الفكرة في جملة:** Data → Split → Baseline → Fine-tune × 6 → Evaluate → Explain → Compare (+ LoRA, Quantization, API)

## كل مرحلة: ايه / ليه
- **EDA + Cleaning + dedupe:** نفهم الداتا ونمنع **Data Leakage** (نفس النص في train و test = نتيجة وهمية).
- **Split 80/10/10:** Train يتعلم، Validation يختار أحسن checkpoint، Test للتقييم النهائي مرة واحدة. نفس الـ split للكل = Fair comparison.
- **Baseline TF-IDF + LogReg:** TF-IDF = تكرار الكلمة × ندرتها. مقياس بسيط نقارن بيه.
- **Tokenizer:** نص → tokens → IDs. `max_length=256`.
- **Fine-tuning:** نكمل تدريب موديل pretrained بـ lr صغير (2e-5) + classification head (transfer learning).
- **Metrics:** Accuracy = الصح/الكل | Precision = من اللي قلت AI كام فعلا AI | Recall = من كل الـ AI كام لقيت | F1 = 2PR/(P+R) | Confusion Matrix = TP/FP/TN/FN.
- **LIME / SHAP:** LIME يشيل كلمات ويشوف التنبؤ اتغير ازاي. SHAP يحسب مساهمة كل token (Shapley values).
- **LoRA:** نجمّد الموديل ونتدرب على مصفوفات low-rank (W + (α/r)·B·A): parameters أقل وadapter صغير بخسارة دقة قليلة.
- **Quantization:** float32 → int8: حجم أصغر وسرعة أعلى على CPU بخسارة دقة صغيرة.
- **FastAPI:** يحمّل الموديلات مرة واحدة عند startup، `/health` و `/models` و `/predict`، Swagger على `/docs`.

## الموديلات في سطر
DistilBERT: BERT مقطّر | BERT-base: الأصل ~110M | RoBERTa: BERT متدرب أحسن | ALBERT: parameter sharing (~12M) | ELECTRA-small: replaced token detection | DeBERTa-v3-small: disentangled attention.

## أسئلة محتمل تتسأل
1. ليه F1 مش Accuracy بس؟ 2. يعني ايه Data Leakage ومنعناه ازاي؟ 3. ليه lr صغير؟ وليه LoRA بياخد lr أكبر؟ 4. الفرق بين Validation و Test؟ 5. ليه نفس الـ seed والـ hyperparameters؟ 6. الموديل بيغلط في ايه وليه؟ 7. ALBERT عنده parameters قليلة، ليه مش أسرع؟ 8. ايه مساهمتك في الـ commits؟

## نقط ضعف اذكرها بصراحة
الداتا من مصدر واحد وممكن الموديل يحفظ الأسلوب/الموضوع، والنتايج العالية لا تعني إنه هيكشف نصوص أحدث موديلات AI.
