# Нейратометрия: статистика сабреддита по публичному архиву(все сделано нейросетью и пока у меня не дойдут руки перепроверить все лучше этого не читать)

Скрипты и методика для ежемесячного анализа r/Neurath (посты и комментарии) по публичному архиву Arctic Shift.

## Что здесь
- `scripts/arctic_fetch.py` — выгрузка данных из Arctic Shift по API (только стандартная библиотека Python).
- `scripts/analyze_sub.py` — первый взгляд на сабреддит (картинка и метрики).
- `scripts/neurath_post.py` — основные расчёты поста: Джини, степенной закон, Омори, ритм, сеть. Параметры периода: `--month "ноября 2026"`, `--lag-min`, `--lag-max`.
- `scripts/month_extras.py` — глубина веток и рекорды месяца.
- `scripts/check_by_hand.py` — независимая перепроверка основных цифр.
- `scripts/compose.py` — сборка картинок в сетку.
- `METHODOLOGY.md` — формулы, идеи и ограничения.
- `CHANGELOG.md` — исправления.
- `results/` — агрегированные результаты по месяцам (без сырых данных).

## Как запустить
```
python scripts/neurath_post.py --posts posts.jsonl --comments comments.jsonl --out out --month "ноября 2026"
python scripts/check_by_hand.py --posts posts.jsonl --comments comments.jsonl --stats out/post_stats.json
```
Нужны: Python 3.9+, numpy, scipy, pandas, networkx, matplotlib.

## Данные
Сырые данные в репозитории не хранятся: их можно скачать самим из Arctic Shift. Публикуются только агрегаты.

## Примечания
Код писался с помощью нейросети; расчёты перепроверены независимой реализацией (`check_by_hand.py`). Это описание, а не объяснение: причин наблюдаемых явлений мы не знаем.
