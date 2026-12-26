#!/usr/bin/env python3
"""
Независимая проверка основных цифр поста «руками» (без общих функций с neurath_post.py).

Запуск:
    python check_by_hand.py --posts posts.jsonl --comments comments.jsonl
    python check_by_hand.py --posts posts.jsonl --comments comments.jsonl --stats post_stats.json

С --stats в конце выводится таблица «вручную / в посте / совпало ли».
Нужны: numpy, scipy, pandas, networkx (всё есть в Anaconda).
Каждый блок ниже: одна идея, несколько строк кода. Читайте сверху вниз.
"""
import argparse, json, math
from collections import Counter
import numpy as np
import networkx as nx
from scipy import optimize

ap = argparse.ArgumentParser()
ap.add_argument("--posts", required=True); ap.add_argument("--comments", required=True); ap.add_argument("--stats")
args = ap.parse_args()
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
posts, comments = load(args.posts), load(args.comments)
BOTS = {"AutoModerator", "[deleted]", None}
human = [c for c in comments if c["author"] not in BOTS]           # комментарии людей
R = {}                                                              # результаты

# ---------- 1. Сколько комментариев у каждого автора ----------
counts = Counter(c["author"] for c in human)
x = np.array(list(counts.values()), float)
R["n_commenters"] = len(x)
R["hapax_share"] = (x == 1).mean()                                  # доля «одноразовых»

# ---------- 2. Коэффициент Джини ----------
# G = 2 * сумма(i * x_i) / (n * сумма(x)) - (n + 1) / n,  x по возрастанию, i = 1..n
def gini(v):
    v = np.sort(np.asarray(v, float)); n = len(v); i = np.arange(1, n + 1)
    return 2 * (i * v).sum() / (n * v.sum()) - (n + 1) / n
R["gini_comments"] = gini(x)
rng = np.random.default_rng(1)
boot = [gini(rng.choice(x, len(x))) for _ in range(500)]            # бутстрап: пересэмплируем авторов
R["gini_ci"] = tuple(np.percentile(boot, [2.5, 97.5]))

# ---------- 3. Доля топ-10% и «сколько человек пишут половину» ----------
xs = np.sort(x)[::-1]
k10 = math.ceil(0.10 * len(xs))
R["top10_share"] = xs[:k10].sum() / xs.sum()
R["k50"] = int(np.searchsorted(np.cumsum(xs) / xs.sum(), 0.5) + 1)

# ---------- 4. Степенной закон в хвосте ----------
# Для x >= xmin: alpha = 1 + n / сумма ln(x_i / (xmin - 0.5)) (дискретная поправка 0.5).
# xmin выбираем так, чтобы кривая модели ближе всего легла на данные (расстояние Колмогорова–Смирнова).
v = np.sort(x); best = None
for xm in np.unique(v[v >= 2]):
    t = v[v >= xm]
    if len(t) < 50: break                                            # хвост должен быть не короче 50 человек
    L = xm - 0.5; a = 1 + len(t) / np.log(t / L).sum()
    F = 1 - (t / L) ** (1 - a); emp = np.arange(1, len(t) + 1) / len(t)
    ks = np.abs(emp - F).max()
    if best is None or ks < best[2]: best = (xm, a, ks, len(t))
R["tail_xmin"], R["tail_alpha"], _, R["tail_n"] = best

# ---------- 5. Закон Омори: n(t) = K / (t + c)^p ----------
# Берём только комментарии людей к постам, у которых прошли полные 7 суток наблюдения (по времени последнего комментария в файле).
# Подбираем p и c максимумом правдоподобия на отрезке [0, 168] часов.
T = 168.0
ptime = {p["id"]: p["created_utc"] for p in posts}
t_end = max(c["created_utc"] for c in comments)
delays = np.array([(c["created_utc"] - ptime[c["link_id"][3:]]) / 3600 for c in human
                   if c["link_id"][3:] in ptime and ptime[c["link_id"][3:]] <= t_end - T * 3600
                   and 0 <= (c["created_utc"] - ptime[c["link_id"][3:]]) / 3600 <= T])
def nll(th):
    p, lc = th; c = math.exp(lc)
    if abs(p - 1) < 1e-6: p += 1e-6
    norm = ((T + c) ** (1 - p) - c ** (1 - p)) / (1 - p)             # интеграл от (t + c)^(-p) по [0, T]
    return -(np.sum(-p * np.log(delays + c)) - len(delays) * math.log(norm))
r = optimize.minimize(nll, [1.0, math.log(0.5)], method="L-BFGS-B", bounds=[(0.2, 4.0), (math.log(1e-3), math.log(50))])
R["omori_p"], R["omori_c_h"] = r.x[0], math.exp(r.x[1])
R["share_1h"] = (delays <= 1).mean(); R["share_24h"] = (delays <= 24).mean(); R["median_delay_h"] = float(np.median(delays))

# ---------- 6. Выходные против будней ----------
import pandas as pd
d = pd.to_datetime([c["created_utc"] for c in human], unit="s", utc=True)
daily = pd.Series(1, index=d).groupby(d.strftime("%Y-%m-%d")).sum()
weekend = np.array([pd.Timestamp(i).weekday() >= 5 for i in daily.index])
R["weekend_ratio"] = daily[weekend].mean() / daily[~weekend].mean()
R["busiest_day"] = (daily.idxmax(), int(daily.max())); R["quietest_day"] = (daily.idxmin(), int(daily.min()))

# ---------- 7. Сеть ответов среди топ-25 ----------
# Ребро A -> B: A ответил B (комментарию или посту). Вес — число ответов.
by_id = {c["id"]: c["author"] for c in comments}; post_author = {p["id"]: p["author"] for p in posts}
top = [a for a, _ in counts.most_common(25)]; topset = set(top)
W = Counter(); known = 0
for c in human:
    if c["author"] not in topset: continue
    par = c.get("parent_id") or ""
    pa = by_id.get(par[3:]) if par.startswith("t1_") else post_author.get(par[3:]) if par.startswith("t3_") else None
    if pa in BOTS: continue
    known += 1
    if pa in topset and pa != c["author"]: W[(c["author"], pa)] += 1
G = nx.DiGraph(); G.add_nodes_from(top)
for (a, b), w in W.items(): G.add_edge(a, b, weight=w)
pr = nx.pagerank(G, alpha=0.85, weight="weight")                   # PageRank: кому отвечают чаще (и «важные» люди)
Gu = nx.Graph(); Gu.add_nodes_from(top)
for (a, b), w in W.items(): Gu.add_edge(a, b, weight=Gu[a][b]["weight"] + w if Gu.has_edge(a, b) else w)
comms = nx.community.greedy_modularity_communities(Gu, weight="weight")
tot = sum(W.values())
R["net_edges"] = G.number_of_edges(); R["net_replies_within"] = tot; R["net_share_within"] = tot / known
R["net_modularity"] = nx.community.modularity(Gu, comms, weight="weight")
R["net_reciprocity"] = sum(2 * min(W.get((a, b), 0), W.get((b, a), 0)) for a, b in {tuple(sorted(k)) for k in W}) / tot
R["net_best_pair_replies"] = max(sum(w for (a, b), w in W.items() if {a, b} == {p, q}) for p, q in {tuple(sorted(k)) for k in W})
R["top25_share_comments"] = sum(counts[a] for a in top) / len(human)

# ---------- вывод ----------
print(f"\nКомментариев людей: {len(human)}; комментаторов: {len(x)}\n")
for k, val in R.items(): print(f"{k:24s} {val}")
if args.stats:
    S = json.load(open(args.stats))
    pairs = [("n_commenters", S["n_commenters"]), ("hapax_share", S["hapax_share"]), ("gini_comments", S["gini"]["comments"]["est"]),
             ("top10_share", S["top_share_comments"]["10%"][0]), ("k50", S["k50_comments"]), ("tail_xmin", S["tail_comments"]["xmin"]),
             ("tail_alpha", S["tail_comments"]["alpha"]), ("tail_n", S["tail_comments"]["n_tail"]), ("omori_p", S["omori"]["p"]),
             ("omori_c_h", S["omori"]["c_h"]), ("share_1h", S["omori"]["share_1h"]), ("share_24h", S["omori"]["share_24h"]),
             ("median_delay_h", S["omori"]["median_delay_h"]), ("weekend_ratio", S["weekend"]["ratio"]),
             ("net_edges", S["network"]["n_edges"]), ("net_replies_within", S["network"]["replies_within"]),
             ("net_share_within", S["network"]["share_within"]), ("net_modularity", S["network"]["modularity"]),
             ("net_reciprocity", S["network"]["reciprocity"]), ("net_best_pair_replies", S["network"]["best_pair_replies"]),
             ("top25_share_comments", S["network"]["top25_share_comments"])]
    print("\n=== сверка с post_stats.json ===")
    print(f"{'метрика':24s} {'вручную':>12s} {'в посте':>12s}  совпало")
    for k, ref in pairs:
        val = R[k]; ok = abs(float(val) - float(ref)) <= 1e-3 * max(1, abs(float(ref))) + 1e-9
        print(f"{k:24s} {float(val):12.4f} {float(ref):12.4f}  {'да' if ok else 'НЕТ'}")
