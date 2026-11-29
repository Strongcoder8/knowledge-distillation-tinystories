# Knowledge Distillation under Data Scarcity

Исследование эффективности logit-based KD при обучении маленькой языковой модели с нуля.

## Дизайн
- Teacher: `roneneldan/TinyStories-33M` (зафиксирован, без обновления параметров).
- Student: decoder-only Transformer на 3–5 млн параметров (будет согласован после проверки токенизатора).
- Training: фиксированные вложенные поднаборы TinyStories, 5 000 / 12 500 / 25 000 / 50 000 рассказов.
- Два режима: baseline (next-token CE) и KD (CE + teacher/student KL).
- Validation: независимая фиксированная выборка; проверить потенциальное пересечение с предобучением teacher.
- Контроль: same student architecture, initialization, data, token budget/epochs within baseline–KD pairs.
- Primary metrics: validation cross-entropy (lower better), perplexity.

## Дедлайны
- 22 ноября 2026 (вечер): рабочие данные, архитектура student, teacher, baseline/KD loss, smoke test.
- 29 ноября: результаты 10% и 25% и зафиксированная методология.
- 6 декабря: 8 основных конфигураций и preliminary curves.
- 13 декабря: повторные запуски, анализ, контроль воспроизводимости.
- 14–15 декабря: оформление финальных материалов.

## Участники
1. KD: `src/distillation.py`, teacher integration, tests.
2. Data: `src/data.py`, deterministic splits, tokenization, collators.
3. Student/Baseline: `src/model.py`, `src/train.py`, optimizer, checkpointing.
4. Evaluation: `src/evaluate.py`, validation metrics, plots.
5. Integration: `src/experiments.py`, configs, Colab, CI, README, release.

## Проверка KD loss
```bash
pip install -r requirements.txt
python -m pytest -q
```

## Создание удалённого репозитория
1. Создайте пустой GitHub repo `knowledge-distillation-tinystories`.
2. В папке проекта:
```bash
git init
git add .
git commit -m "Initial research scaffold"
git branch -M main
git remote add origin https://github.com/USERNAME/knowledge-distillation-tinystories.git
git push -u origin main
```

## Интеграционный контракт
- В `distillation_loss(student_logits, teacher_logits, labels, ...)` тензоры logits имеют форму `[batch, seq, vocab]`, `labels` — `[batch, seq]`; токены с `ignore_index=-100` исключены.
- Teacher logits передаются как `detach()`; gradient flows only through student.
- Teacher и student обязаны использовать один и тот же tokenizer и идентичное соответствие token ID.
- Не коммитить веса моделей и датасеты в репозиторий.
