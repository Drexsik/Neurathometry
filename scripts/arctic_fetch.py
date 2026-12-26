#!/usr/bin/env python3
"""
Загрузка постов и комментариев из Arctic Shift(только стандартная библиотека Python 3.8+)

Примеры:
python arctic_fetch.py --subs Neurath --start 2026-11-01 --end 2026-12-01 --out data_neurath
python arctic_fetch.py --subs KafkaFPS philosophyRU --start 2026-11-01 --end 2026-11-08

Даты в UTC, --end не включается.
--post-fields и --comment-fields (через запятую) скачивают только выбранные поля; id и created_utc добавляются сами.
Ctrl+C останавливает скачивание и сохраняет сводку по уже скачанному.
Если скрипт прервали или он упал, запусти ту же команду ещё раз и он продолжит с места остановки.
--end можно потом увеличить, чтобы докачать новое. Для другого --start нужна другая папка --out.
Результат: папка --out с файлами *.jsonl (сырые данные), *_summary.txt по каждому сабу и общим summary.txt.
"""
import argparse
import http.client
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone

BASE = "https://arctic-shift.photon-reddit.com/api"
LIMIT = 100
MIN_LIMIT = 25
WINDOW = 6 * 3600
MIN_WINDOW = 900
PAUSE = 2.0
MAX_PAGES = 100000
RECOVER_AFTER = 5
STOP = {"by_user": False}
STATS = {"n": 0, "t": 0.0}


class ArchiveRefused(Exception):
    """Сервер отвечает 422 даже после нескольких ожиданий (обычно таймаут или перегрузка)."""


def to_ts(date_str):
    d = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(d.timestamp())


def utc(ts):
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M")


def get_json(url, retries=5, refused_retries=3):
    """422 на этом сервере означает "Timeout. Maybe slow down a bit": ждём 10, 20, 40 с и пробуем снова.
    Если не прошло, бросаем ArchiveRefused, и вызывающий код облегчит запрос."""
    last_err = None
    refusals = 0
    attempt = 0
    while attempt < retries:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "reddit-stats/1.0"})
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            try:
                body = e.read().decode("utf-8", "replace")[:200]
            except Exception:
                body = ""
            last_err = f"HTTP {e.code} {body}"
            if e.code == 422:
                refusals += 1
                if refusals >= refused_retries:
                    raise ArchiveRefused(last_err)
                wait = 10 * 2 ** (refusals - 1)
                print(f"  ! сервер перегружен ({last_err}); жду {wait} с", file=sys.stderr)
                time.sleep(wait)
                continue
            if e.code == 429:
                print("  ! слишком частые запросы (HTTP 429); жду 60 с", file=sys.stderr)
                time.sleep(60)
            elif 400 <= e.code < 500:
                # неверный запрос: повторять бессмысленно
                raise RuntimeError(f"сервер отклонил запрос ({last_err}): {url}")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError,
                http.client.HTTPException, ConnectionError) as e:
            last_err = str(e)
        wait = 2 ** attempt * 2
        attempt += 1
        print(f"  ! ошибка запроса ({last_err}); повтор через {wait} с", file=sys.stderr)
        time.sleep(wait)
    raise RuntimeError(f"не удалось получить данные после {retries} попыток ({last_err}): {url}")


def load_existing(out_path):
    """Читает уже скачанное. Если файл оборван на полуслове или с дублями, переписывает его чистым."""
    rows, seen, broken = [], set(), False
    with open(out_path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    if text and not text.endswith("\n"):
        broken = True
    for line in text.split("\n"):
        if not line.strip():
            continue
        try:
            x = json.loads(line)
            if x["id"] in seen:
                broken = True
                continue
            seen.add(x["id"])
            rows.append(x)
        except (json.JSONDecodeError, KeyError):
            broken = True
    if broken:
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for x in rows:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        os.replace(tmp, out_path)
        print(f"  (файл был оборван или с дублями; очищен, оставлено {len(rows)} записей)")
    return rows, seen


def parse_fields(value):
    if not value:
        return None
    names = {x.strip() for x in value.split(",") if x.strip()}
    return ",".join(sorted(names | {"id", "created_utc"}))


def write_text(path, text):
    """Пишет через временный файл, чтобы обрыв не оставил половину файла."""
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def check_start(out_path, start_ts, fields):
    """Запоминает --start рядом с файлом. Докачка с другим --start оставила бы незаметную дыру."""
    meta = out_path + ".meta.json"
    if os.path.exists(out_path) and os.path.exists(meta):
        with open(meta, encoding="utf-8") as f:
            saved = json.load(f)
        old = saved["start"]
        if saved.get("fields") != fields:
            sys.exit(f"Ошибка: {out_path} начат с другим набором полей. Укажи другую папку в --out.")
        if old != start_ts:
            sys.exit(f"Ошибка: {out_path} начат с --start {utc(old)[:10]}, а сейчас указан {utc(start_ts)[:10]}. "
                     f"Укажи другую папку в --out.")
        return
    if os.path.exists(out_path):
        print(f"  (не знаю, с какой даты начат {out_path}; считаю, что с {utc(start_ts)[:10]})")
    write_text(meta, json.dumps({"start": start_ts, "fields": fields}))


def fetch_window(kind, sub, w_start, w_end, limit, seen, rows, f, pages_left, fields):
    """Качает окно [w_start, w_end). Возвращает (запросов сделано, окно закрыто целиком?)."""
    after, pages = w_start - 1, 0   # -1: чтобы не потерять запись ровно в начале периода
    while pages < pages_left:
        params = {"subreddit": sub, "after": after, "before": w_end, "limit": limit, "sort": "asc"}
        if fields:
            params["fields"] = fields
        t_req = time.time()
        data = get_json(f"{BASE}/{kind}/search?" + urllib.parse.urlencode(params)).get("data") or []
        STATS["n"] += 1
        STATS["t"] += time.time() - t_req
        pages += 1
        time.sleep(PAUSE)
        if not data:
            return pages, True
        new = [x for x in data if x.get("id") not in seen]
        for x in new:
            seen.add(x["id"])
            rows.append(x)
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
        f.flush()
        last_ts = max(int(x.get("created_utc", after)) for x in data)
        # after = last_ts - 1: страница чуть перекрывается с предыдущей, дубли отсеиваются по id.
        # Так мы не теряем записи с одной секундой на границе страниц, как бы сервер ни трактовал "after".
        after = last_ts - 1 if new else last_ts + 1
        print(f"  {kind}: {len(rows)} шт. (до {utc(last_ts)} UTC)")
        if len(data) < limit and not new:
            return pages, True
    return pages, False


def fetch(kind, sub, start_ts, end_ts, out_path, max_pages=MAX_PAGES, fields=None):
    """Возвращает (rows, note); note пустая, если период скачан полностью, иначе описание проблемы."""
    rows, seen, cur, note = [], set(), start_ts, ""
    check_start(out_path, start_ts, fields)
    if os.path.exists(out_path):
        rows, seen = load_existing(out_path)
        if rows:
            cur = max(start_ts, max(int(x.get("created_utc", start_ts)) for x in rows) - 1)
            print(f"  resume: {len(rows)} записей, продолжаем с {utc(cur)} UTC")
    win, limit, pages_left = WINDOW, LIMIT, max_pages
    streak, t0, cur0 = 0, time.time(), cur
    with open(out_path, "a", encoding="utf-8") as f:
        while cur < end_ts:
            w_end = min(cur + win, end_ts)
            try:
                used, done = fetch_window(kind, sub, cur, w_end, limit, seen, rows, f, pages_left, fields)
            except ArchiveRefused as e:
                if win > MIN_WINDOW or limit > MIN_LIMIT:
                    win, limit = max(MIN_WINDOW, win // 2), max(MIN_LIMIT, limit // 2)
                    streak = 0
                    print(f"  ! сервер отказывает; облегчаем запросы: окно {win // 60} мин, по {limit} записей", file=sys.stderr)
                    continue
                note = f"сервер упорно отказывает ({e}) на позиции {utc(cur)} UTC; данные ПОСЛЕ этой точки не получены, запусти скрипт позже"
                break
            except KeyboardInterrupt:
                STOP["by_user"] = True
                note = "остановлено пользователем; запусти ту же команду, чтобы докачать"
                break
            except RuntimeError as e:
                note = f"{e}; данные скачаны не полностью, запусти скрипт позже"
                break
            pages_left -= used
            if not done:
                note = f"остановились по лимиту запросов ({max_pages}); данные ОБРЕЗАНЫ"
                break
            if w_end >= end_ts:
                break
            streak += 1
            if streak >= RECOVER_AFTER and (win < WINDOW or limit < LIMIT):
                win, limit, streak = min(WINDOW, win * 2), min(LIMIT, limit * 2), 0   # сервер оклемался: возвращаем размер
            frac = max(1e-9, (w_end - cur0) / max(1, end_ts - cur0))
            el = time.time() - t0
            avg = STATS["t"] / max(1, STATS["n"])
            print(f"  [{kind}] дошли до {utc(w_end)} UTC: {frac:.0%} периода за {el / 60:.1f} мин, осталось примерно {el * (1 - frac) / frac / 60:.0f} мин "
                  f"(в среднем {avg:.1f} с на запрос; окно {win // 60} мин, страница {limit})")
            cur = w_end - 1   # окна перекрываются на секунду, дубли отсеются по id
    if note:
        print(f"  ВНИМАНИЕ {sub}/{kind}: {note}", file=sys.stderr)
    rows = [x for x in rows if start_ts <= int(x.get("created_utc", start_ts)) < end_ts]
    return rows, note


def summarize(sub, posts, comments, start_ts, end_ts, notes, post_fields=None, comment_fields=None):
    def has(fields, name):
        return fields is None or name in fields.split(",")

    lines = [f"=== r/{sub} ==="]
    for k, n in notes.items():
        if n:
            lines.append(f"!!! НЕПОЛНЫЕ ДАННЫЕ ({k}): {n}")
    days = (end_ts - start_ts) // 86400
    day_s = lambda t: datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d")
    lines.append(f"Постов: {len(posts)}   Комментариев: {len(comments) if comments is not None else 'не качали'}")
    if posts:
        ts = [int(p["created_utc"]) for p in posts]
        lines.append(f"Диапазон постов (UTC): {utc(min(ts))} .. {utc(max(ts))}")
        c = Counter(day_s(t) for t in ts)
        empty_days = [day_s(start_ts + i * 86400) for i in range(days) if day_s(start_ts + i * 86400) not in c]
        lines.append("Постов по дням: " + ", ".join(f"{d[5:]}:{n}" for d, n in sorted(c.items())))
        lines.append(f"Дней без постов (дыра в архиве или саб молчал): {empty_days or 'нет'}")
        scores = [p.get("score", 0) for p in posts if isinstance(p.get("score"), (int, float))]
        if scores:
            lines.append(f"Score постов: медиана {statistics.median(scores)}, макс {max(scores)}, "
                         f"доля score<=1: {sum(s <= 1 for s in scores) / len(scores):.0%}  "
                         f"(высокая доля = апвоуты сняты рано, это смещение)")
        nc = [p.get("num_comments", 0) for p in posts if isinstance(p.get("num_comments"), (int, float))]
        if nc:
            lines.append(f"num_comments постов: медиана {statistics.median(nc)}, макс {max(nc)}")
        if comments is not None and sum(nc) > 0:
            lines.append(f"Сверка: сумма num_comments по постам = {sum(nc)}, скачано комментариев = {len(comments)} "
                         f"(доля {len(comments) / sum(nc):.0%}; комментарии к старым постам сюда не входят)")
        deleted_author = sum(p.get("author") in ("[deleted]", None) for p in posts)
        removed_text = sum((p.get("selftext") or "").strip() in ("[removed]", "[deleted]") for p in posts)
        removed_cat = sum(bool(p.get("removed_by_category")) for p in posts)
        bots = sum(p.get("author") == "AutoModerator" for p in posts)
        if post_fields:
            lines.append(f"Скачаны только поля: {post_fields}. Показатели, для которых нет полей, пропущены.")
        if all(has(post_fields, k) for k in ("author", "selftext", "removed_by_category")):
            lines.append(f"Автор [deleted]: {deleted_author / len(posts):.0%}; текст [removed]/[deleted]: {removed_text / len(posts):.0%}; "
                     f"removed_by_category заполнено: {removed_cat / len(posts):.0%}; AutoModerator: {bots / len(posts):.0%}")
        has2 = sum("retrieved_2nd_on" in (p.get("_meta") or {}) for p in posts)
        if has(post_fields, "_meta"):
            lines.append(f"Постов со вторым снимком архива: {has2} из {len(posts)} "
                     f"(посты последних ~7 дней его ещё не имеют, их score не финальный)")
        if has(post_fields, "author"):
            lines.append(f"Уникальных авторов в постах: {len({p.get('author') for p in posts})}")
        hours = Counter(datetime.fromtimestamp(t, timezone.utc).hour for t in ts)
        lines.append("Посты по часам UTC: " + " ".join(f"{h:02d}:{hours.get(h, 0)}" for h in range(24)))
        keys = Counter(k for p in posts for k in p.keys())
        lines.append(f"Полей в записи поста: {len(keys)}")
    if comments and comment_fields:
        lines.append(f"Комментарии: скачаны только поля {comment_fields}")
    if comments and has(comment_fields, "author") and has(comment_fields, "body"):
        deleted_c = sum(c.get("author") in ("[deleted]", None) for c in comments)
        removed_c = sum((c.get("body") or "").strip() in ("[removed]", "[deleted]") for c in comments)
        bots_c = sum(c.get("author") == "AutoModerator" for c in comments)
        lines.append(f"Комментарии: автор [deleted] {deleted_c / len(comments):.0%}; тело [removed]/[deleted] {removed_c / len(comments):.0%}; "
                     f"AutoModerator {bots_c / len(comments):.0%}; уникальных авторов {len({c.get('author') for c in comments})}")
    if comments:
        hours_c = Counter(datetime.fromtimestamp(int(c["created_utc"]), timezone.utc).hour for c in comments)
        lines.append("Комменты по часам UTC: " + " ".join(f"{h:02d}:{hours_c.get(h, 0)}" for h in range(24)))
    return "\n".join(lines)


def main():
    global PAUSE
    ap = argparse.ArgumentParser()
    ap.add_argument("--subs", nargs="+", required=True, help="названия сабов без r/")
    ap.add_argument("--start", required=True, help="включительно, UTC, YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="не включая, UTC, YYYY-MM-DD")
    ap.add_argument("--out", default="data", help="папка для результата")
    ap.add_argument("--no-comments", action="store_true")
    ap.add_argument("--pause", type=float, default=PAUSE, help="пауза между запросами, сек")
    ap.add_argument("--post-fields", help="поля постов через запятую")
    ap.add_argument("--comment-fields", help="поля комментариев через запятую")
    ap.add_argument("--max-pages", type=int, default=MAX_PAGES, help="лимит запросов на саб и тип записей")
    args = ap.parse_args()
    for sub in args.subs:
        if not re.fullmatch(r"[A-Za-z0-9_]+", sub):
            ap.error(f"неправильное название саба: {sub}")
    if args.pause < 0 or args.max_pages < 1:
        ap.error("--pause не может быть меньше 0, а --max-pages меньше 1")
    pf, cf = parse_fields(args.post_fields), parse_fields(args.comment_fields)
    PAUSE = args.pause
    try:
        start_ts, end_ts = to_ts(args.start), to_ts(args.end)
    except ValueError:
        ap.error("даты нужны в формате YYYY-MM-DD")
    if start_ts >= end_ts:
        ap.error("--start должен быть раньше --end")
    if end_ts > time.time():
        ap.error("--end в будущем: укажи сегодняшнюю дату или раньше")
    os.makedirs(args.out, exist_ok=True)
    reports = []
    for sub in args.subs:
        print(f"\n>>> r/{sub}")
        posts, n_p = fetch("posts", sub, start_ts, end_ts, os.path.join(args.out, f"{sub}_posts.jsonl"), args.max_pages, pf)
        comments, n_c = None, ""
        if not args.no_comments and not STOP["by_user"]:
            comments, n_c = fetch("comments", sub, start_ts, end_ts, os.path.join(args.out, f"{sub}_comments.jsonl"), args.max_pages, cf)
        if STOP["by_user"] and comments is None and not args.no_comments:
            n_c = "не скачаны: остановлено пользователем"
        reports.append(summarize(sub, posts, comments, start_ts, end_ts, {"посты": n_p, "комментарии": n_c}, pf, cf))
        # сводки пишутся после каждого саба, чтобы не потерять их при обрыве на следующем
        write_text(os.path.join(args.out, f"{sub}_summary.txt"), reports[-1] + "\n")
        write_text(os.path.join(args.out, "summary.txt"), "\n\n".join(reports) + "\n")
        if STOP["by_user"]:
            break
    print("\n" + "\n\n".join(reports))
    print(f"\nГотово. Файлы лежат в папке {args.out}/ . Сводка: summary.txt.")


if __name__ == "__main__":
    main()
