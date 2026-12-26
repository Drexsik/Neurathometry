#!/usr/bin/env python3
"""
Загрузка постов и комментариев из Arctic Shift (только стандартная библиотека Python 3.8+).
Версия 4: после таймаутов размер окна и страницы возвращается обратно, печатается прогресс и оценка времени.
Версия 3: запросы по коротким окнам времени, при таймаутах сервера (HTTP 422 "Timeout. Maybe slow down a bit")
скрипт ждёт и облегчает запросы, а не останавливается. Докачка после обрыва.

Примеры:
    python test_fetch_v3.py --subs Neurath --start 2026-11-01 --end 2026-12-01 --out data_neurath
    python test_fetch_v3.py --subs KafkaFPS philosophyRU --start 2026-11-01 --end 2026-11-08
    python test_fetch_v3.py --subs Neurath --no-comments      # только посты, быстрее

Если скрипт прервали или он упал, запусти ту же команду ещё раз: он продолжит с места остановки.
Результат: папка --out с файлами *.jsonl (сырые данные) и summary.txt (сводка качества данных).
"""
import argparse
import http.client
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone

BASE = "https://arctic-shift.photon-reddit.com/api"
LIMIT = 100              # записей на страницу (при таймаутах уменьшается вдвое, до MIN_LIMIT)
MIN_LIMIT = 25
WINDOW = 6 * 3600        # длина окна времени в секундах (при таймаутах уменьшается вдвое, до MIN_WINDOW)
MIN_WINDOW = 900
PAUSE = 2.0              # пауза между запросами, не нагружаем чужой сервер
MAX_PAGES = 100000       # потолок запросов на один саб и тип записей
RECOVER_AFTER = 5        # столько окон подряд без отказов, и размер окна/страницы удваивается обратно
STATS = {"n": 0, "t": 0.0}  # число запросов и суммарное время (с ожиданиями), для оценки скорости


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
            req = urllib.request.Request(url, headers={"User-Agent": "reddit-stats-test/0.3"})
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
    with open(out_path, encoding="utf-8") as f:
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


def fetch_window(kind, sub, w_start, w_end, limit, seen, rows, f, pages_left):
    """Качает окно [w_start, w_end). Возвращает (запросов сделано, окно закрыто целиком?)."""
    after, pages = w_start, 0
    while pages < pages_left:
        params = {"subreddit": sub, "after": after, "before": w_end, "limit": limit, "sort": "asc"}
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


def fetch(kind, sub, start_ts, end_ts, out_path, max_pages=MAX_PAGES):
    """Возвращает (rows, note); note пустая, если период скачан полностью, иначе описание проблемы."""
    rows, seen, cur, note = [], set(), start_ts, ""
    if os.path.exists(out_path):
        rows, seen = load_existing(out_path)
        if rows:
            cur = max(start_ts, max(int(x.get("created_utc", start_ts)) for x in rows) - 1)
            print(f"  resume: {len(rows)} записей, продолжаем с {utc(cur)} UTC")
    win, limit, pages_left, finished = WINDOW, LIMIT, max_pages, False
    streak, t0, cur0 = 0, time.time(), cur
    with open(out_path, "a", encoding="utf-8") as f:
        while True:
            w_end = min(cur + win, end_ts)
            try:
                used, done = fetch_window(kind, sub, cur, w_end, limit, seen, rows, f, pages_left)
            except ArchiveRefused as e:
                if win > MIN_WINDOW or limit > MIN_LIMIT:
                    win, limit = max(MIN_WINDOW, win // 2), max(MIN_LIMIT, limit // 2)
                    streak = 0
                    print(f"  ! сервер отказывает; облегчаем запросы: окно {win // 60} мин, по {limit} записей", file=sys.stderr)
                    continue
                note = f"сервер упорно отказывает ({e}) на позиции {utc(cur)} UTC; данные ПОСЛЕ этой точки не получены, запусти скрипт позже"
                break
            pages_left -= used
            if not done:
                note = f"остановились по лимиту запросов ({max_pages}); данные ОБРЕЗАНЫ"
                break
            if w_end >= end_ts:
                finished = True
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
    return rows, note


def summarize(sub, posts, comments, start_ts, end_ts, notes):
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
        lines.append(f"Автор [deleted]: {deleted_author / len(posts):.0%}; текст [removed]/[deleted]: {removed_text / len(posts):.0%}; "
                     f"removed_by_category заполнено: {removed_cat / len(posts):.0%}; AutoModerator: {bots / len(posts):.0%}")
        has2 = sum("retrieved_2nd_on" in (p.get("_meta") or {}) for p in posts)
        lines.append(f"Постов со вторым снимком архива: {has2} из {len(posts)} "
                     f"(посты последних ~7 дней его ещё не имеют, их score не финальный)")
        lines.append(f"Уникальных авторов в постах: {len({p.get('author') for p in posts})}")
        hours = Counter(datetime.fromtimestamp(t, timezone.utc).hour for t in ts)
        lines.append("Посты по часам UTC: " + " ".join(f"{h:02d}:{hours.get(h, 0)}" for h in range(24)))
        keys = Counter(k for p in posts for k in p.keys())
        lines.append(f"Полей в записи поста: {len(keys)}")
    if comments:
        deleted_c = sum(c.get("author") in ("[deleted]", None) for c in comments)
        removed_c = sum((c.get("body") or "").strip() in ("[removed]", "[deleted]") for c in comments)
        bots_c = sum(c.get("author") == "AutoModerator" for c in comments)
        lines.append(f"Комментарии: автор [deleted] {deleted_c / len(comments):.0%}; тело [removed]/[deleted] {removed_c / len(comments):.0%}; "
                     f"AutoModerator {bots_c / len(comments):.0%}; уникальных авторов {len({c.get('author') for c in comments})}")
        hours_c = Counter(datetime.fromtimestamp(int(c["created_utc"]), timezone.utc).hour for c in comments)
        lines.append("Комменты по часам UTC: " + " ".join(f"{h:02d}:{hours_c.get(h, 0)}" for h in range(24)))
    return "\n".join(lines)


def main():
    global PAUSE
    ap = argparse.ArgumentParser()
    ap.add_argument("--subs", nargs="+", default=["KafkaFPS", "rusAskReddit"])
    ap.add_argument("--start", default="2026-11-01", help="включительно, UTC, YYYY-MM-DD")
    ap.add_argument("--end", default="2026-11-08", help="не включая, UTC, YYYY-MM-DD")
    ap.add_argument("--out", default="data_test")
    ap.add_argument("--no-comments", action="store_true")
    ap.add_argument("--pause", type=float, default=PAUSE, help="пауза между запросами, сек")
    args = ap.parse_args()
    PAUSE = args.pause
    os.makedirs(args.out, exist_ok=True)
    start_ts, end_ts = to_ts(args.start), to_ts(args.end)
    reports = []
    for sub in args.subs:
        print(f"\n>>> r/{sub}")
        posts, n_p = fetch("posts", sub, start_ts, end_ts, os.path.join(args.out, f"{sub}_posts.jsonl"))
        comments, n_c = None, ""
        if not args.no_comments:
            comments, n_c = fetch("comments", sub, start_ts, end_ts, os.path.join(args.out, f"{sub}_comments.jsonl"))
        reports.append(summarize(sub, posts, comments, start_ts, end_ts, {"посты": n_p, "комментарии": n_c}))
        # сводка пишется после каждого саба, чтобы не потерять её при обрыве на следующем
        with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
            f.write("\n\n".join(reports) + "\n")
    print("\n" + "\n\n".join(reports))
    print(f"\nГотово. Файлы лежат в папке {args.out}/ . Пришли мне summary.txt (и при желании *.jsonl или zip).")


if __name__ == "__main__":
    main()
