#!/usr/bin/env python3
"""
Расчёты и картинки для поста про r/Neurath (один месяц). Ники в выводе не используются: авторы заменяются рангом активности.
    python neurath_post.py --posts Neurath_posts.jsonl --comments Neurath_comments_all.jsonl --out neurath_post
"""
import argparse, json, math, os, re
from collections import Counter, defaultdict
from datetime import datetime, timezone
import numpy as np, pandas as pd, networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats, optimize

ap = argparse.ArgumentParser()
ap.add_argument("--posts", required=True); ap.add_argument("--comments", required=True); ap.add_argument("--out", default="neurath_post"); ap.add_argument("--month", default="ноября 2026", help="подпись периода в родительном падеже, например «июля 2026»"); ap.add_argument("--lag-min", type=float, default=144); ap.add_argument("--lag-max", type=float, default=192); ap.add_argument("--reveal", default=None, help="файл с никами (по одному в строке), которым разрешено показать ник")
args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
rng = np.random.default_rng(2026)
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
posts, com = load(args.posts), load(args.comments)
BOTS = {"AutoModerator", "[deleted]", None}
S = {}

# ---------- базовые таблицы ----------
pdf = pd.DataFrame([{"id": p["id"], "t": p["created_utc"], "author": p.get("author"), "score": p["score"], "nc": p["num_comments"],
    "flair": (p.get("link_flair_text") or "(без флейра)").strip(), "title": p.get("title", ""),
    "rem": p.get("removed_by_category"), "del_later": bool(p.get("_meta", {}).get("was_deleted_later")),
    "t2": p.get("_meta", {}).get("retrieved_2nd_on")} for p in posts])
pdf["lag_h"] = (pdf.t2 - pdf.t) / 3600; pdf["mature"] = pdf.lag_h.between(args.lag_min, args.lag_max); pdf["flagged"] = pdf.rem.notna() | pdf.del_later
cdf = pd.DataFrame([{"id": c["id"], "t": c["created_utc"], "author": c.get("author"), "parent": c.get("parent_id"), "link": c.get("link_id", "")[3:]} for c in com])
hum = cdf[~cdf.author.isin(BOTS)].copy()
S.update(n_posts=len(pdf), n_comments=len(cdf), n_comments_human=len(hum), bot_share=float(cdf.author.isin(BOTS).mean()))
t_end = int(cdf.t.max())

# ---------- неравенство ----------
def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x); i = np.arange(1, n + 1)
    return 2 * (i * x).sum() / (n * x.sum()) - (n + 1) / n
def boot_ci(fn, a, B=1000):
    a = np.asarray(a); v = [fn(a[rng.integers(0, len(a), len(a))]) for _ in range(B)]; return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
cnt_c = Counter(hum.author); arr_c = np.array(list(cnt_c.values()), float)
cnt_p = Counter(a for a in pdf.author if a not in BOTS); arr_p = np.array(list(cnt_p.values()), float)
clean = pdf[pdf.mature & ~pdf.flagged]; arr_s = clean.score.clip(lower=0).values.astype(float)
S["n_commenters"] = len(arr_c); S["n_posters"] = len(arr_p); S["n_both"] = len(set(cnt_c) & set(cnt_p))
S["hapax_share"] = float((arr_c == 1).mean()); S["median_comments_per_author"] = float(np.median(arr_c)); S["mean_comments_per_author"] = float(arr_c.mean())
S["gini"] = {k: dict(est=float(gini(a)), ci=boot_ci(gini, a)) for k, a in (("comments", arr_c), ("posts", arr_p), ("upvotes", arr_s))}
def top_share(a, q):
    a = np.sort(a)[::-1]; k = max(1, math.ceil(q * len(a))); return float(a[:k].sum() / a.sum()), k
S["top_share_comments"] = {"1%": top_share(arr_c, .01), "10%": top_share(arr_c, .10)}
S["top_share_posts"] = {"1%": top_share(arr_p, .01), "10%": top_share(arr_p, .10)}
sc = np.sort(arr_c)[::-1]; S["k50_comments"] = int(np.searchsorted(np.cumsum(sc) / sc.sum(), 0.5) + 1)
def lorenz(a):
    a = np.sort(np.asarray(a, float)); y = np.concatenate([[0], np.cumsum(a) / a.sum()]); x = np.linspace(0, 1, len(y)); return x, y

# ---------- хвост: комментарии на автора ----------
def tail_fit(vals, min_tail=50, shift=0.5):
    vals = np.sort(np.asarray(vals, float)); best = None
    for xm in np.unique(vals[vals >= 2]):
        t = vals[vals >= xm]
        if len(t) < min_tail: break
        L = xm - shift; a = 1 + len(t) / np.log(t / L).sum()
        F = 1 - (t / L) ** (1 - a); emp = (np.arange(1, len(t) + 1)) / len(t); ks = np.max(np.abs(emp - F))
        if best is None or ks < best[2]: best = (xm, a, ks, len(t))
    xm, a, ks, nt = best; t = vals[vals >= xm]; L = xm - shift; lt = np.log(t)
    def nll(th):
        mu, sg = th
        if sg <= 0.05: return 1e12
        return -(np.sum(stats.norm.logpdf(lt, mu, sg) - lt) - len(t) * stats.norm.logsf((np.log(L) - mu) / sg))
    r = optimize.minimize(nll, [lt.mean(), lt.std()], method="Nelder-Mead"); mu, sg = r.x
    l_ln = stats.norm.logpdf(lt, mu, sg) - lt - stats.norm.logsf((np.log(L) - mu) / sg); l_pl = np.log((a - 1) / L) - a * np.log(t / L)
    d = l_pl - l_ln; vz = d.sum() / (np.sqrt(len(t)) * d.std(ddof=0)); pv = 2 * stats.norm.sf(abs(vz))
    ab = [1 + len(tb) / np.log(tb / L).sum() for tb in (t[rng.integers(0, len(t), len(t))] for _ in range(1000))]
    return dict(xmin=float(xm), n_tail=int(nt), alpha=float(a), alpha_ci=[float(np.percentile(ab, 2.5)), float(np.percentile(ab, 97.5))],
                ks=float(ks), mu=float(mu), sigma=float(sg), vuong_z=float(vz), p=float(pv), L=float(L))
S["tail_comments"] = tail_fit(arr_c)

# ---------- затухание комментариев после поста (закон Омори) ----------
T = 168.0
ptime = dict(zip(pdf.id, pdf.t)); obs_posts = {i for i, t in ptime.items() if t <= t_end - T * 3600}
d = hum[hum.link.isin(obs_posts)].copy(); d["delay_h"] = (d.t - d.link.map(ptime)) / 3600
d = d[(d.delay_h >= 0) & (d.delay_h <= T)]
delays = d.delay_h.values; per_post = [g.delay_h.values for _, g in d.groupby("link")]
def omori_fit(x):
    def nll(th):
        p, lc = th; c = math.exp(lc)
        if abs(p - 1) < 1e-6: p += 1e-6
        norm = ((T + c) ** (1 - p) - c ** (1 - p)) / (1 - p)
        return -(np.sum(-p * np.log(x + c)) - len(x) * math.log(norm))
    r = optimize.minimize(nll, [1.0, math.log(0.5)], method="L-BFGS-B", bounds=[(0.2, 4.0), (math.log(1e-3), math.log(50))]); return float(r.x[0]), float(math.exp(r.x[1]))
p_hat, c_hat = omori_fit(delays); bs = []
for _ in range(150):
    idx = rng.integers(0, len(per_post), len(per_post)); bs.append(omori_fit(np.concatenate([per_post[i] for i in idx])))
bs = np.array(bs)
S["omori"] = dict(p=p_hat, c_h=c_hat, p_ci=[float(np.percentile(bs[:, 0], 2.5)), float(np.percentile(bs[:, 0], 97.5))], c_ci=[float(np.percentile(bs[:, 1], 2.5)), float(np.percentile(bs[:, 1], 97.5))],
    n_posts=len(per_post), n_comments=int(len(delays)), share_1h=float((delays <= 1).mean()), share_6h=float((delays <= 6).mean()), share_24h=float((delays <= 24).mean()),
    median_delay_h=float(np.median(delays)))

# ---------- ритм: день недели × час ----------
hd = pd.to_datetime(hum.t, unit="s", utc=True); hum["wd"] = hd.dt.weekday; hum["hr"] = hd.dt.hour; hum["date"] = hd.dt.strftime("%Y-%m-%d")
dates = sorted(hum.date.unique()); occ = Counter(pd.Timestamp(x).weekday() for x in dates)
heat = np.zeros((7, 24))
for (w, h), n in hum.groupby(["wd", "hr"]).size().items(): heat[w, h] = n / occ[w]
daily = hum.groupby("date").size(); wk = np.array([pd.Timestamp(i).weekday() < 5 for i in daily.index]); dv = daily.values.astype(float)
def ratio_boot(B=2000):
    r = []
    for _ in range(B):
        a = rng.choice(dv[wk], wk.sum()); b = rng.choice(dv[~wk], (~wk).sum()); r.append(b.mean() / a.mean())
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]
S["weekend"] = dict(weekday_mean=float(dv[wk].mean()), weekend_mean=float(dv[~wk].mean()), ratio=float(dv[~wk].mean() / dv[wk].mean()), ci=ratio_boot())
S["busiest_days"] = [(k, int(v)) for k, v in daily.sort_values(ascending=False).head(3).items()]; S["quietest_day"] = (daily.idxmin(), int(daily.min()))
S["heat_peak"] = dict(weekday=int(np.unravel_index(heat.argmax(), heat.shape)[0]), hour=int(np.unravel_index(heat.argmax(), heat.shape)[1]), value=float(heat.max()))

# ---------- сеть ответов (топ-25 по комментариям, ники заменены рангом) ----------
reveal = None
if args.reveal:
    low = {a.lower(): a for a in cnt_c}
    names = [re.sub(r"^/?u/", "", l.strip()) for l in open(args.reveal, encoding="utf-8") if l.strip()]
    miss = [n for n in names if n.lower() not in low]
    assert not miss, f"ники не найдены в данных: {miss}"
    reveal = sorted({low[n.lower()] for n in names}, key=lambda a: -cnt_c[a])
top = reveal if reveal else [a for a, _ in cnt_c.most_common(25)]; rank = {a: i + 1 for i, a in enumerate(top)}
revset = set(reveal or [])
label = {a: (f"u/{a}" if reveal else f"№{rank[a]}") for a in top}
c_author = dict(zip(cdf.id, cdf.author)); p_author = dict(zip(pdf.id, pdf.author)); W = Counter(); replies_known = 0
for c in cdf[cdf.author.isin(top)].itertuples():
    pid = c.parent or ""; pa = c_author.get(pid[3:]) if pid.startswith("t1_") else p_author.get(pid[3:]) if pid.startswith("t3_") else None
    if pa in BOTS: continue
    replies_known += 1
    if pa in rank and pa != c.author: W[(c.author, pa)] += 1
G = nx.DiGraph(); G.add_nodes_from(top)
for (a, b), w in W.items(): G.add_edge(a, b, weight=w)
pr = nx.pagerank(G, alpha=0.85, weight="weight")
Gu = nx.Graph(); Gu.add_nodes_from(top)
for (a, b), w in W.items(): Gu.add_edge(a, b, weight=Gu[a][b]["weight"] + w if Gu.has_edge(a, b) else w)
comms = nx.community.greedy_modularity_communities(Gu, weight="weight"); Q = nx.community.modularity(Gu, comms, weight="weight")
tot_w = sum(W.values()); recip = sum(2 * min(W.get((a, b), 0), W.get((b, a), 0)) for a, b in {tuple(sorted(k)) for k in W}) / tot_w
pairs = Counter()
for (a, b), w in W.items(): pairs[tuple(sorted((rank[a], rank[b])))] += w
bp, bw = pairs.most_common(1)[0]
S["network"] = dict(n_nodes=len(top), named=bool(reveal), n_edges=G.number_of_edges(), replies_within=int(tot_w), replies_by_top25_known=int(replies_known), share_within=float(tot_w / replies_known),
    modularity=float(Q), n_communities=len(comms), reciprocity=float(recip), best_pair=list(bp), best_pair_labels=[label[top[bp[0] - 1]], label[top[bp[1] - 1]]], best_pair_replies=int(bw),
    top_pagerank=[(label[a], float(v), rank[a]) for a, v in sorted(pr.items(), key=lambda x: -x[1])[:5]], top25_share_comments=float(sum(cnt_c[a] for a in top) / len(hum)),
    pagerank_vs_comments_corr=float(stats.spearmanr([cnt_c[a] for a in top], [pr[a] for a in top])[0]))

# ---------- топы без ников ----------
g10 = [a for a, _ in cnt_c.most_common(10)]
S["top_authors"] = [dict(rank=i + 1, label=(f"u/{a}" if a in revset else f"№{i + 1}"), comments=int(cnt_c[a]), share=float(cnt_c[a] / len(hum)), posts=int(cnt_p.get(a, 0))) for i, a in enumerate(g10)]
tp = pdf[pdf.mature & ~pdf.flagged].sort_values("score", ascending=False)
S["top_posts"] = [dict(score=int(r.score), comments=int(r.nc), flair=r.flair, title=r.title.strip()[:90]) for r in tp.head(5).itertuples()]
S["flair_gini_note"] = None

# ---------- рисунки ----------
for f in fm.findSystemFonts():
    if "/inter/Inter-" in f or "/inter/InterVariable" in f: fm.fontManager.addfont(f)
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#ececec"
LIGHT = {"font.family": "Inter", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c9c9c9", "axes.labelcolor": MUTED,
         "xtick.color": MUTED, "ytick.color": MUTED, "axes.facecolor": "white", "figure.facecolor": "white", "text.color": INK}
plt.rcParams.update(LIGHT)
ru = lambda s: re.sub(r"(?<=\d)\.(?=\d)", ",", s)   # десятичная запятая только между цифрами

# 1) сеть (тёмная поверхность)
DARK, TXT, TXT2 = "#191919", "#efefef", "#9c9c9c"
ramp = ["#1757ac", "#1b64be", "#2370cd", "#257de0", "#338ced", "#519ced", "#6aabf1", "#84b9f3", "#9dc8f7", "#b6d5f8", "#cce3fd"]
cmap = LinearSegmentedColormap.from_list("blue_seq", ramp)
with plt.rc_context({"figure.facecolor": DARK, "text.color": TXT, "font.family": "Inter"}):
    fig = plt.figure(figsize=(10, 8.6), dpi=200, facecolor=DARK); ax = fig.add_axes([0.02, 0.125, 0.96, 0.75]); ax.set_facecolor(DARK); ax.axis("off")
    H = nx.Graph(); H.add_nodes_from(top)
    for (a, b), w in pairs.items():
        pa_, pb_ = top[a - 1], top[b - 1]; H.add_edge(pa_, pb_, weight=math.sqrt(w))
    pos = nx.spring_layout(H, weight="weight", k=1.6 / math.sqrt(25), iterations=400, seed=11)
    cmax = max(cnt_c[a] for a in top); sizes = {a: 150 + 1700 * (cnt_c[a] / cmax) ** 0.8 for a in top}
    pmin, pmax = min(pr.values()), max(pr.values()); col = {a: cmap((pr[a] - pmin) / (pmax - pmin)) for a in top}
    edges = sorted(W.items(), key=lambda kv: kv[1])[-130:]; wmax = max(w for _, w in edges)
    for (a, b), w in edges:
        r_ = (w / wmax) ** 0.6
        nx.draw_networkx_edges(G, pos, edgelist=[(a, b)], width=0.5 + 5.5 * r_, edge_color=[(0.62, 0.64, 0.70, 0.18 + 0.5 * r_)], arrows=True, arrowstyle="-|>", arrowsize=6 + 6 * r_,
                               connectionstyle="arc3,rad=0.16", node_size=[sizes[a]] if False else 400, ax=ax)
    nodes = list(top)
    nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_size=[sizes[a] for a in nodes], node_color=[col[a] for a in nodes], edgecolors=DARK, linewidths=2.5, ax=ax)
    for a in nodes:
        x_, y_ = pos[a]
        if reveal:
            r_pt = math.sqrt(sizes[a] / math.pi)
            ax.annotate(a, (x_, y_), xytext=(0, -(r_pt + 2)), textcoords="offset points", ha="center", va="top", fontsize=7.4, fontweight="bold", color=TXT,
                        path_effects=[pe.withStroke(linewidth=2.4, foreground=DARK)], zorder=10)
        else:
            ax.text(x_, y_, str(rank[a]), ha="center", va="center", fontsize=7 + 5 * (cnt_c[a] / cmax) ** 0.5, fontweight="bold",
                    color="#0e1117" if (pr[a] - pmin) / (pmax - pmin) > 0.55 else "#ffffff")
    xs = [p_[0] for p_ in pos.values()]; ys = [p_[1] for p_ in pos.values()]; ax.set_xlim(min(xs) - .15, max(xs) + .15); ax.set_ylim(min(ys) - .15, max(ys) + .15)
    fig.text(0.04, 0.945, "Кто кому отвечает в r/Neurath", fontsize=19, fontweight="bold", color=TXT)
    fig.text(0.04, 0.905, (f"{len(top)} активных авторов {args.month}" if reveal else f"25 самых активных авторов {args.month}") + " · стрелка идёт от того, кто отвечает, к тому, кому отвечают", fontsize=9.6, color=TXT2)
    n_ = S["network"]
    foot = ("Размер — число комментариев · толщина стрелки — число ответов · цвет — PageRank (получает ответы от других активных).\n"
            + ("" if reveal else "Ники скрыты: номер — место по числу комментариев.\n")
            + f"{n_['replies_within']:,} ответов внутри группы ({n_['share_within']*100:.0f}% всех ответов этих {n_['n_nodes']}) · взаимность {n_['reciprocity']*100:.0f}% · модулярность Q = {n_['modularity']:.2f}".replace(",", " "))
    fig.text(0.04, 0.095, ru(foot), fontsize=7.8, color=TXT2, linespacing=1.6, va="top")
    gax = fig.add_axes([0.70, 0.948, 0.26, 0.010]); gax.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=cmap); gax.set_xticks([]); gax.set_yticks([]); [s.set_visible(False) for s in gax.spines.values()]
    fig.text(0.70, 0.928, "PageRank ниже", fontsize=7.5, color=TXT2); fig.text(0.96, 0.928, "выше", fontsize=7.5, color=TXT2, ha="right")
    fig.savefig(os.path.join(args.out, "1 network named.png" if reveal else "1 network.png"), dpi=200, facecolor=DARK); plt.close(fig)

# 2) неравенство и хвост
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.6), dpi=200); fig.subplots_adjust(left=.07, right=.97, top=.82, bottom=.13, wspace=.22)
fig.text(0.07, 0.945, f"Неравенство активности: {S['top_share_comments']['10%'][1]} авторов (10%) пишут {S['top_share_comments']['10%'][0]*100:.0f}% комментариев", fontsize=15, fontweight="bold")
a1.plot([0, 1], [0, 1], color="#b0b0b0", lw=1.2, ls=(0, (4, 3)))
for arr, colr, lab, key, dx, dy in ((arr_c, BLUE, "комментарии на автора", "comments", .02, .03), (arr_p, ORANGE, "посты на автора", "posts", .02, -.02), (arr_s, AQUA, "апвоуты на пост", "upvotes", .02, .10)):
    x_, y_ = lorenz(arr); a1.plot(x_, y_, color=colr, lw=2.4)
g_ = S["gini"]
a1.text(0.03, 0.92, ru(f"— комментарии на автора: G = {g_['comments']['est']:.2f}"), color=BLUE, fontsize=9.4, fontweight="bold", ha="left")
a1.text(0.03, 0.85, ru(f"— посты на автора: G = {g_['posts']['est']:.2f}"), color="#c9531c", fontsize=9.4, fontweight="bold", ha="left")
a1.text(0.03, 0.78, ru(f"— апвоуты на пост: G = {g_['upvotes']['est']:.2f}"), color="#00806a", fontsize=9.4, fontweight="bold", ha="left")
a1.text(0.62, 0.66, "равенство", color=MUTED, fontsize=8.4, rotation=33)
a1.set_xlabel("доля авторов (от наименее к наиболее активным)", fontsize=9); a1.set_ylabel("доля всех комментариев / постов / апвоутов", fontsize=9)
a1.set_xlim(0, 1); a1.set_ylim(0, 1); a1.grid(color=GRID, lw=.8); a1.set_axisbelow(True); a1.set_title("Кривые Лоренца", loc="left", fontsize=11, fontweight="bold")
tc = S["tail_comments"]; xs_ = np.sort(arr_c); ux = np.unique(xs_); cc = np.array([(len(xs_) - np.searchsorted(xs_, u, "left")) / len(xs_) for u in ux])
a2.scatter(ux, cc, s=14, color=BLUE, alpha=.8, linewidths=0, zorder=3)
gx = np.logspace(np.log10(tc["xmin"]), np.log10(xs_.max() * 1.05), 80); fr = tc["n_tail"] / len(xs_); L = tc["L"]
a2.plot(gx, fr * (gx / tc["xmin"]) ** (1 - tc["alpha"]), color=ORANGE, lw=2)
a2.plot(gx, fr * stats.norm.sf((np.log(gx) - tc["mu"]) / tc["sigma"]) / stats.norm.sf((np.log(tc["xmin"]) - tc["mu"]) / tc["sigma"]), color=INK, lw=1.6, ls=(0, (4, 3)))
a2.set_xscale("log"); a2.set_yscale("log"); a2.grid(color=GRID, lw=.8); a2.set_axisbelow(True)
a2.set_xlabel("комментариев у автора за месяц (лог.)", fontsize=9); a2.set_ylabel("доля авторов с таким числом и выше (лог.)", fontsize=9)
a2.set_title("Хвост: сколько комментариев пишут авторы", loc="left", fontsize=11, fontweight="bold")
a2.text(0.97, 0.93, ru(f"— степенной закон, α≈{tc['alpha']:.2f}"), transform=a2.transAxes, color="#c9531c", fontsize=9.2, fontweight="bold", ha="right")
a2.text(0.97, 0.85, "- - логнормальное" + (" (лучше подходит)" if tc["p"] < .05 and tc["vuong_z"] < 0 else ""), transform=a2.transAxes, color=INK, fontsize=9.2, fontweight="bold", ha="right")
fig.text(0.07, 0.885, ru(f"{S['n_commenters']:,} комментаторов; {S['hapax_share']*100:.0f}% написали ровно один комментарий; половину всех комментариев написали {S['k50_comments']} авторов. G — коэффициент Джини.".replace(",", " ")), fontsize=9, color=MUTED)
fig.savefig(os.path.join(args.out, "2 inequality.png"), dpi=200); plt.close(fig)

# 3) закон Омори
fig = plt.figure(figsize=(9, 5.8), dpi=200); ax = fig.add_axes([0.10, 0.17, 0.86, 0.63])
o = S["omori"]; edges_ = np.logspace(np.log10(0.05), np.log10(T), 32); cnt_, _ = np.histogram(delays, bins=edges_); w_ = np.diff(edges_); mid = np.sqrt(edges_[:-1] * edges_[1:])
rate = cnt_ / w_ / o["n_posts"]; m = cnt_ > 0; ax.scatter(mid[m], rate[m], s=34, color=BLUE, zorder=3, linewidths=0)
tt = np.logspace(np.log10(0.05), np.log10(T), 200); pp, cc_ = o["p"], o["c_h"]; norm = ((T + cc_) ** (1 - pp) - cc_ ** (1 - pp)) / (1 - pp)
ax.plot(tt, len(delays) / o["n_posts"] * (tt + cc_) ** (-pp) / norm, color=ORANGE, lw=2.2)
ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True)
ax.set_xlabel("время после публикации поста, часы (лог.)", fontsize=9.5); ax.set_ylabel("комментариев в час на один пост (лог.)", fontsize=9.5)
fig.text(0.10, 0.935, "Как гаснет обсуждение после публикации", fontsize=15, fontweight="bold")
fig.text(0.10, 0.88, ru(f"Закон Омори: n(t) = K / (t + c)^p. Оценка p = {pp:.2f} (95% ИС {o['p_ci'][0]:.2f}–{o['p_ci'][1]:.2f}), c = {cc_:.2f} ч. "
        f"За первый час приходит {o['share_1h']*100:.0f}% комментариев, за сутки {o['share_24h']*100:.0f}%."), fontsize=9, color=MUTED, wrap=True)
ax.text(0.97, 0.93, "— модель Омори", transform=ax.transAxes, color="#c9531c", fontsize=9.4, fontweight="bold", ha="right")
ax.text(0.97, 0.86, "● наблюдения", transform=ax.transAxes, color=BLUE, fontsize=9.4, fontweight="bold", ha="right")
mon = args.month.split()[0]
om_days = f"1–{pd.to_datetime(max(t for i, t in ptime.items() if i in obs_posts), unit='s').day} {mon}"
all_days = f"1–{pd.to_datetime(t_end, unit='s').day} {args.month}"
nc_txt = f"{o['n_comments']:,}".replace(",", " ")
fig.text(0.10, 0.045, f"Посты {om_days} ({o['n_posts']}), у каждого есть полные 7 суток наблюдения; {nc_txt} комментариев. Интервал — бутстрап по постам (150 повторов).", fontsize=7.8, color=MUTED)
fig.text(0.10, 0.015, "Модель описывает форму спада в целом; отклонения на масштабе 6–24 часов, вероятно, связаны с суточным ритмом (ночью комментариев меньше).", fontsize=7.0, color=MUTED)
fig.savefig(os.path.join(args.out, "3 decay.png"), dpi=200); plt.close(fig)

# 4) тепловая карта
fig = plt.figure(figsize=(10, 4.8), dpi=200); ax = fig.add_axes([0.07, 0.17, 0.86, 0.58])
hc = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#257de0", "#1b64be", "#0e3d7e"])
im = ax.imshow(heat, aspect="auto", cmap=hc); ax.set_yticks(range(7)); ax.set_yticklabels(["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"], fontsize=9.5, color=INK)
ax.set_xticks(range(0, 24, 3)); ax.set_xticklabels([f"{h:02d}" for h in range(0, 24, 3)], fontsize=9); ax.set_xlabel("час суток по UTC (МСК = UTC+3)", fontsize=9.5)
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=.025, pad=.015); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8, colors=MUTED); cb.set_label("комментариев в этот час (в среднем)", fontsize=8.5, color=MUTED)
fig.text(0.07, 0.915, "Когда живёт Neurath: день недели × час", fontsize=15, fontweight="bold")
wk = S["weekend"]; fig.text(0.07, 0.84, ru(f"В выходные в среднем {wk['weekend_mean']:.0f} комментариев в сутки против {wk['weekday_mean']:.0f} в будни (отношение {wk['ratio']:.2f}, 95% ИС {wk['ci'][0]:.2f}–{wk['ci'][1]:.2f}" + ("): разницу отличить от случайной нельзя." if wk['ci'][0] <= 1 <= wk['ci'][1] else ").")), fontsize=9, color=MUTED)
fig.text(0.07, 0.04, f"Только комментарии людей (без AutoModerator), {all_days}; каждая ячейка усреднена по всем таким дням недели месяца.", fontsize=7.8, color=MUTED)
fig.savefig(os.path.join(args.out, "4 heatmap.png"), dpi=200); plt.close(fig)

json.dump(S, open(os.path.join(args.out, "post_stats.json"), "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(S, ensure_ascii=False, indent=1, default=float))
