# Checklist قبل التسليم (مهم)

- [ ] 00 اتشغّل بالكامل (Run all) واتحفظ بالـ outputs، و `data/train|val|test.csv` اتولّدوا
- [ ] غيّرتوا `VARIANT_SEED` و `N_PER_CLASS` وكتبتوهم في الـ README
- [ ] كل notebook من 01 لـ 06 اتشغّل على Colab (GPU) واتحفظ **بالـ outputs** (confusion matrix + LIME ظاهرين)
- [ ] 07 (LoRA) و 08 (Quantization) اتشغّلوا (لو هتاخدوا الـ bonus)
- [ ] 99 اتشغّل، ونسختوا `docs/results_table.md` والرسومات في الـ README
- [ ] كتبتوا التحليل (مين الأحسن وليه + trade-offs + error analysis) في آخر 99
- [ ] الـ API اتجرّب فعليا: `uvicorn api.app:app --reload` ثم `/docs` ثم `/predict`
- [ ] كل عضو رفع الـ notebook بتاعه بـ commits من حسابه على GitHub
- [ ] الـ README فيه الأسماء والأدوار ولينك الموديلات
- [ ] Cover Sheet: ID + اسم بالعربي بالكمبيوتر، التوقيع بخط اليد، الـ Idea مكتوبة
- [ ] مفيش notebook عبارة عن script أو من غير outputs (= صفر)
- [ ] كل عضو يقدر يشرح notebook بتاعه (راجع STUDY_GUIDE_AR.md)
