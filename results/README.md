# Результаты экспериментов

Каталог содержит полную серию из 45 обученных моделей (`1.52 МБ`): 5 конфигураций × 3 фолда × 3 сида (`42, 123, 2026`) на NVIDIA Tesla T4 (Kaggle Notebooks).

- [`summary_tables.md`](summary_tables.md) — сводная таблица основных метрик, декомпозиция `Δ` и таблица падения F1 по 10 жанрам.
- [`plots/`](plots/) — 5 графиков: `accuracy_comparison.png`, `per_class_f1_drop.png`, `confusion_matrices.png`, `learning_curves.png`, `reliability_diagrams.png`.
- `core_random_full/`, `core_random_clean/`, `core_sturm_filtered/`, `specaug_random_full/`, `specaug_sturm_filtered/` — в каждой папке лежат `summary.json` (среднее и разброс по 3 сидам) и 9 подпапок `fold*_seed*` с файлами:
  - `metrics.json` — точность, macro F1, F1 по жанрам, матрица ошибок, `ECE`, уверенность на ошибках, время и версии библиотек;
  - `history.csv` — метрики обучения и теста по эпохам;
  - `predictions.npz` — сохранённые вероятности, истинные метки и `track_id` для пересчёта любых метрик без GPU.

Пересборка таблиц и графиков без повторного обучения:

```bash
python scripts/analyze.py --results_dir results
```
