#!/usr/bin/env python3
"""
Первый взгляд на сабреддит: распределение апвоутов, суточный ритм, флейры. Одна картинка PNG + metrics.json.

    python analyze_sub.py --sub Neurath --posts Neurath_posts.jsonl --comments r_Neurath_comments.jsonl --out out_dir

Правила (выведены при проверке данных по Кафке):
  * апвоуты считаются только по постам со вторым снимком архива через 6-8 суток;
  * посты с пометками о снятии (removed_by_category, was_deleted_later) исключаются из апвоутов;
  * комментарии AutoModerator исключаются из суточного ритма;
  * флейры нормализуются (пробелы по краям).
"""
import argparse, json, os, re, textwrap
from datetime import datetime, timezone
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from scipy import stats, optimize

ap = argparse.ArgumentParser()
ap.add_argument("--sub", required=True)
ap.add_argument("--posts", required=True)
ap.add_argument("--comments", required=True)
ap.add_argument("--lag-min", type=float, default=144); ap.add_argument("--lag-max", type=float, default=192); ap.add_argument("--out", default=".")
ap.add_argument("--bots", nargs="*", default=["AutoModerator"])
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
rng = np.random.default_rng(42)
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
posts, com = load(args.posts), load(args.comments)

MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября", "ноября", "декабря"]
def period(ts):
    a, b = datetime.fromtimestamp(min(ts), timezone.utc), datetime.fromtimestamp(max(ts), timezone.utc)
    if (a.month, a.year) == (b.month, b.year): return f"{a.day}–{b.day} {MONTHS[a.month-1]}"
    return f"{a.day} {MONTHS[a.month-1]} – {b.day} {MONTHS[b.month-1]}"
ru = lambda s: re.sub(r"(?<=\d)\.(?=\d)", ",", s)   # десятичная запятая только между цифрами
thousands = lambda n: f"{n:,}".replace(",", " ")

# ---------- данные ----------
df = pd.DataFrame([{
    "id": p["id"], "t": p["created_utc"], "score": p["score"], "nc": p["num_comments"],
    "flair": (p.get("link_flair_text") or "(без флейра)").strip(),
    "rem": p.get("removed_by_category"), "del_later": bool(p.get("_meta", {}).get("was_deleted_later")),
    "t2": p.get("_meta", {}).get("retrieved_2nd_on")} for p in posts])
df["lag_h"] = (df.t2 - df.t) / 3600
df["mature"] = df.lag_h.between(args.lag_min, args.lag_max)
df["flagged"] = df.rem.notna() | df.del_later
clean = df[df.mature & ~df.flagged]
out = {"sub": args.sub, "n_posts": len(df), "n_comments": len(com), "n_mature": int(df.mature.sum()),
       "n_flagged": int(df.flagged.sum()), "n_clean_mature": len(clean), "flag_share": float(df.flagged.mean())}

def summ(s):
    s = np.asarray(s, float); return dict(n=len(s), median=float(np.median(s)), p90=float(np.percentile(s, 90)), max=float(s.max()))
out["score_clean"] = summ(clean.score)
def top_share(s, q=0.1):
    s = np.sort(np.asarray(s, float))[::-1]; k = max(1, int(round(len(s) * q))); return s[:k].sum() / s.sum()
def boot(fn, s, B=2000):
    s = np.asarray(s); v = [fn(s[rng.integers(0, len(s), len(s))]) for _ in range(B)]; return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
sv = clean.score.clip(lower=0).values
out["top10_share"] = dict(est=top_share(sv), ci=boot(top_share, sv))

# ---------- хвост: степенной закон против логнормального ----------
x = sv[sv >= 1]
def fit_pl(x, xmin):
    t = x[x >= xmin]; a = 1 + len(t) / np.log(t / xmin).sum()
    ks = np.max(np.abs(np.arange(1, len(t) + 1) / len(t) - (1 - (np.sort(t) / xmin) ** (1 - a)))); return a, ks, len(t)
best = None
for xm in np.unique(np.percentile(x, np.arange(10, 91, 5))):
    if (x >= xm).sum() < 40: continue
    a, ks, n = fit_pl(x, xm)
    if best is None or ks < best[2]: best = (xm, a, ks, n)
xmin, alpha, ks, ntail = best; t = x[x >= xmin]; lt = np.log(t)
def nll(th):
    mu, sg = th
    if sg <= 0.05: return 1e12
    return -(np.sum(stats.norm.logpdf(lt, mu, sg) - lt) - len(t) * stats.norm.logsf((np.log(xmin) - mu) / sg))
r = optimize.minimize(nll, [lt.mean(), lt.std()], method="Nelder-Mead"); mu, sg = r.x
l_ln = stats.norm.logpdf(lt, mu, sg) - lt - stats.norm.logsf((np.log(xmin) - mu) / sg)
l_pl = np.log((alpha - 1) / xmin) - alpha * np.log(t / xmin); d = l_pl - l_ln
vz = d.sum() / (np.sqrt(len(t)) * d.std(ddof=0)); pv = 2 * stats.norm.sf(abs(vz))
al_b = [1 + len(tb) / np.log(tb / xmin).sum() for tb in (t[rng.integers(0, len(t), len(t))] for _ in range(1000))]
out["fit"] = dict(n_pos=int(len(x)), xmin=float(xmin), n_tail=int(ntail), alpha=float(alpha),
                  alpha_ci=(float(np.percentile(al_b, 2.5)), float(np.percentile(al_b, 97.5))),
                  ln_mu=float(mu), ln_sigma=float(sg), vuong_z=float(vz), p=float(pv), ks=float(ks))

# ---------- ритм (комментарии без ботов) ----------
cdf = pd.DataFrame([{"t": c["created_utc"], "a": c.get("author")} for c in com])
bot_share = float(cdf.a.isin(args.bots).mean()); hum = cdf[~cdf.a.isin(args.bots)]
dt = pd.to_datetime(hum.t, unit="s", utc=True); day = dt.dt.strftime("%Y-%m-%d")
days = sorted(day.unique())
mat = np.array([np.bincount(dt[day == dd].dt.hour, minlength=24) for dd in days], float)
share = mat / mat.sum(1, keepdims=True)
if len(days) >= 14: lo, hi, band_label = np.percentile(share, 10, 0), np.percentile(share, 90, 0), f"полоса — 10–90% суток из {len(days)}"
else: lo, hi, band_label = share.min(0), share.max(0), f"полоса — разброс по {len(days)} дням"
mean = share.mean(0)
out["rhythm"] = dict(n_days=len(days), bot_share=bot_share, share_mean=mean.tolist(), peak_hour=int(mean.argmax()), trough_hour=int(mean.argmin()),
                     peak_over_trough=float(mean.max() / mean.min()), share_06_18=float(mean[6:18].sum()),
                     n_human=int(len(hum)), comments_range=period(list(cdf.t)))

# ---------- флейры ----------
cnt = df[df.flair != "(без флейра)"].flair.value_counts()
top = list(cnt.index[:4]); rows = []
for f in top:
    s = clean[clean.flair == f].score; rows.append((f, (df.flair == f).mean() * 100, float(s.median()), len(s)))
oth = df[~df.flair.isin(top)]; so = clean[~clean.flair.isin(top)].score
rows.append(("Прочие флейры", len(oth) / len(df) * 100, float(so.median()), len(so)))
out["flairs"] = [dict(flair=a, share=b, median_clean=c, n_clean=n) for a, b, c, n in rows]
json.dump(out, open(os.path.join(args.out, f"{args.sub}_metrics.json"), "w"), ensure_ascii=False, indent=1, default=float)

# ---------- рисунок ----------
for f in fm.findSystemFonts():
    if "/inter/Inter-" in f or "/inter/InterVariable" in f: fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Inter", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c9c9c9",
  "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666", "axes.facecolor": "white", "figure.facecolor": "white", "text.color": "#191919"})
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#ececec"
W = lambda s, w=104: "\n".join(textwrap.wrap(s, w))
fig = plt.figure(figsize=(8, 12.4), dpi=200)
fig.text(0.06, 0.968, f"r/{args.sub}, {period(list(df.t))} {datetime.fromtimestamp(df.t.max(), timezone.utc).year}: первый взгляд на данные", fontsize=15, fontweight="bold")
fig.text(0.06, 0.951, f"{thousands(len(df))} постов ({period(list(df.t))}), {thousands(len(com))} комментариев ({out['rhythm']['comments_range']}) · Arctic Shift · предварительно", fontsize=8.6, color=MUTED, va="top")

ax = fig.add_axes([0.11, 0.685, 0.84, 0.215])
xs = np.sort(x); n = len(xs); cc = (n - np.arange(n)) / n
ax.scatter(xs, cc, s=11, color=BLUE, alpha=.75, linewidths=0, zorder=3)
F = out["fit"]; frac = F["n_tail"] / F["n_pos"]; g = np.logspace(np.log10(xmin), np.log10(xs.max() * 1.05), 80)
ax.plot(g, frac * (g / xmin) ** (1 - alpha), color=ORANGE, lw=2, zorder=4)
ax.plot(g, frac * stats.norm.sf((np.log(g) - mu) / sg) / stats.norm.sf((np.log(xmin) - mu) / sg), color=INK, lw=1.6, ls=(0, (4, 3)), zorder=4)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(top=1.4)
ax.set_xlabel(f"апвоутов у поста через ~{(args.lag_min+args.lag_max)/48:.1f} сут. после публикации (лог. шкала)", fontsize=8.8); ax.set_ylabel("доля постов с таким счётом и выше", fontsize=8.8)
ax.grid(color=GRID, lw=.8, zorder=0); ax.set_axisbelow(True)
ax.text(0.97, 0.93, ru(f"— степенной закон, α≈{alpha:.2f}"), transform=ax.transAxes, color=ORANGE, fontsize=9, fontweight="bold", ha="right")
ax.text(0.97, 0.85, "- - логнормальное распределение" + (" (лучше подходит)" if F["p"] < 0.05 and F["vuong_z"] < 0 else ""), transform=ax.transAxes, color=INK, fontsize=9, fontweight="bold", ha="right")
fig.text(0.06, 0.922, "Популярность постов: как распределены апвоуты", fontsize=11.5, fontweight="bold")
ts = out["top10_share"]
fig.text(0.06, 0.907, W(f"Топ-10% постов собирают {ts['est']*100:.0f}% всех апвоутов (95% ИС {ts['ci'][0]*100:.0f}–{ts['ci'][1]*100:.0f}%). Медиана поста — {out['score_clean']['median']:.0f}, максимум — {out['score_clean']['max']:.0f}."), fontsize=8.6, color=MUTED, va="top")
verdict = "отличить степенной закон от логнормального нельзя" if F["p"] > 0.05 else ("лучше подходит степенной закон" if F["vuong_z"] > 0 else "лучше подходит логнормальное распределение")
pstr = "p < 0.001" if F["p"] < 0.001 else f"p = {F['p']:.2f}"
fig.text(0.06, 0.628, W(ru(f"α = {alpha:.2f} (95% ИС {F['alpha_ci'][0]:.2f}–{F['alpha_ci'][1]:.2f}); в хвосте (≥{xmin:.0f}) {F['n_tail']} постов. Тест Вуонга: {pstr}, {verdict}." + (" Данных мало." if F["p"] > 0.05 else ""))), fontsize=7.9, color=MUTED, va="top")

ax = fig.add_axes([0.11, 0.355, 0.84, 0.165]); h = np.arange(24)
ax.fill_between(h, lo * 100, hi * 100, color=BLUE, alpha=.16, lw=0); ax.plot(h, mean * 100, color=BLUE, lw=2.2, marker="o", ms=4)
ax.set_xticks(range(0, 24, 3)); ax.set_xlim(0, 23); ax.set_ylim(0, hi.max() * 100 * 1.1)
ax.set_xlabel("час суток по UTC (МСК = UTC+3)", fontsize=8.8); ax.set_ylabel("% комментариев суток", fontsize=8.8)
ax.grid(color=GRID, lw=.8, axis="y"); ax.set_axisbelow(True)
ax.text(12, hi.max() * 100 * 1.02, band_label, fontsize=7.8, color=MUTED, ha="center")
R = out["rhythm"]
fig.text(0.06, 0.580, "Суточный ритм комментариев", fontsize=11.5, fontweight="bold")
pk = int(mean.argmax()); okh = mean >= 0.85 * mean.max(); a_, b_ = pk, pk
while a_ - 1 >= 0 and okh[a_ - 1]: a_ -= 1
while b_ + 1 <= 23 and okh[b_ + 1]: b_ += 1
R["plateau"] = [a_, b_]
fig.text(0.06, 0.565, W(f"Днём активность почти ровная: с {a_:02d} до {b_:02d} UTC она не ниже 85% от максимума. Самый тихий час — {R['trough_hour']:02d} UTC, там комментариев примерно в {R['peak_over_trough']:.0f} раз меньше, чем в максимуме. На 06–18 UTC приходится {R['share_06_18']*100:.0f}% комментариев."), fontsize=8.6, color=MUTED, va="top")

ax = fig.add_axes([0.30, 0.105, 0.60, 0.135]); y = np.arange(len(rows))[::-1]
ax.barh(y, [r_[1] for r_ in rows], color=BLUE, height=.62)
ax.set_yticks(y); ax.set_yticklabels([r_[0] for r_ in rows], fontsize=9, color=INK)
for yi, r_ in zip(y, rows): ax.text(r_[1] + 1, yi, f"{r_[1]:.0f}% · медиана {r_[2]:.0f} (n={r_[3]})", va="center", fontsize=8.6, color=INK)
ax.set_xlim(0, max(r_[1] for r_ in rows) * 1.75); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
fig.text(0.06, 0.287, f"Темы: чаще всего встречается флейр «{rows[0][0]}» — {rows[0][1]:.0f}% постов", fontsize=11.5, fontweight="bold")
fig.text(0.06, 0.272, "Длина полосы — доля постов периода с этим флейром; справа — медианный счёт и размер выборки.", fontsize=8.6, color=MUTED)
fig.text(0.06, 0.062, W(f"Как считали: апвоуты — только посты со вторым снимком архива через {args.lag_min/24:.1f}–{args.lag_max/24:.1f} суток (n={out['n_mature']}) и без пометок о снятии (n={out['n_clean_mature']}); "
    f"в архиве пометки о снятии у {out['flag_share']*100:.0f}% постов. Из ритма исключены комментарии AutoModerator ({bot_share*100:.0f}%). "
    f"Интервалы — бутстрап (2000 повторов), хвост — метод Клаузета (xmin по KS). Ники и тексты в расчёт не выводятся.", 118), fontsize=7.4, color=MUTED, va="top", linespacing=1.5)
png = os.path.join(args.out, f"{args.sub} first look.png"); fig.savefig(png, dpi=200)
print(json.dumps(out, ensure_ascii=False, indent=1, default=float)); print("PNG:", png)
