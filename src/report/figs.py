"""All report figures except Figure 8 (that one is src/report/fig8.py).

Style: Inter font, muted palette, red = work/careers, navy = AI communities.
Input : outputs/report/stats.json and *.pkl / placebo.npy (made by src/report/analysis.py)
Output: figures/report/f01.svg ... f11.svg (without f08)
Run from the repository root:  python src/report/figs.py
"""
import os, json, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use('svg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
for f in glob.glob('/usr/share/fonts/opentype/inter/Inter-*.otf'): fm.fontManager.addfont(f)
TXT = '#3A3631'; GRID = '#E4DED3'; MUTE = '#8C857A'; RED = '#B8292F'; NAVY = '#2E4A6B'; GREY = '#A8A196'
plt.rcParams.update({'font.family': 'Inter', 'font.size': 8, 'svg.fonttype': 'path', 'figure.facecolor': 'none', 'axes.facecolor': 'none',
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False, 'axes.edgecolor': '#B9B2A6',
                     'xtick.color': TXT, 'ytick.color': TXT, 'axes.labelcolor': TXT, 'ytick.major.size': 0, 'xtick.major.size': 3, 'xtick.major.width': .6,
                     'axes.titlesize': 8.5, 'axes.titlecolor': TXT, 'axes.titleweight': 'semibold', 'axes.titlelocation': 'left'})
COL = {'Work & labor': RED, 'General tech & society': '#7F9472', 'Creative & language': '#A07F9B', 'Tech careers': '#C9A35B', 'AI core': NAVY}
NAME = {'AI core': 'AI communities'}
R = json.load(open('outputs/report/stats.json'))
m = pd.read_pickle('outputs/report/m.pkl')
MONTHS = pd.period_range('2022-01', '2024-12', freq='M').astype(str)
X = pd.PeriodIndex(MONTHS, freq='M').to_timestamp() + pd.Timedelta(days=14)
CHATGPT = pd.Timestamp('2022-11-30'); GPT4 = pd.Timestamp('2023-03-14')

def ygrid(ax):
    ax.yaxis.grid(True, color=GRID, lw=.7); ax.set_axisbelow(True)

def xyears(ax, right='2025-01-05'):
    ax.set_xlim(pd.Timestamp('2022-01-01'), pd.Timestamp(right))
    ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

def events(ax, ytop, gpt4=True, gpt4_y=None):
    for d, lab in [(CHATGPT, 'ChatGPT')] + ([(GPT4, 'GPT-4')] if gpt4 else []):
        ax.axvline(d, color=MUTE, lw=.7, ls=(0, (3, 2)), zorder=1)
        y = ytop if lab == 'ChatGPT' else (gpt4_y if gpt4_y is not None else ytop * .9)
        ax.text(d + pd.Timedelta(days=7), y, lab, fontsize=7.2, color=TXT, va='top')

def gap(ax, y0, y1):
    pass

def smooth(s):
    return s.reindex(MONTHS).rolling(3, center=True, min_periods=2).mean()

def save(fig, name):
    os.makedirs('figures/report', exist_ok=True)
    fig.savefig('figures/report/' + name + '.svg')
    plt.close(fig)

# F1 volume, two panels
v = m.groupby(['month', 'core']).size().unstack().reindex(MONTHS)
fig, axs = plt.subplots(1, 2, figsize=(6.0, 2.4))
for ax, col, c, t in [(axs[0], True, NAVY, 'AI communities (7 subreddits)'), (axs[1], False, RED, 'Other communities (21 subreddits)')]:
    ygrid(ax); ax.bar(X, v[col] / 1000, width=24, color=c, lw=0); ax.set_title(t)
    xyears(ax, '2024-12-31'); gap(ax, 0, 1)
    ax.axvline(CHATGPT, color=MUTE, lw=.7, ls=(0, (3, 2)))
axs[0].set_yticks([0, 10, 20, 30]); axs[0].set_yticklabels(['0', '10', '20', '30k'])
axs[1].set_yticks([0, 1, 2, 3, 4]); axs[1].set_yticklabels(['0', '1', '2', '3', '4k'])
axs[0].text(CHATGPT - pd.Timedelta(days=12), axs[0].get_ylim()[1] * .97, 'ChatGPT', ha='right', va='top', fontsize=7.2, color=TXT)
fig.subplots_adjust(left=.06, right=.99, top=.88, bottom=.11, wspace=.18); save(fig, 'f01')

# F2 pooled vs AI vs other
fig, ax = plt.subplots(figsize=(6.0, 2.9)); ygrid(ax)
series = {'All 28 subreddits': (m.groupby('month').fear.mean() * 100, GREY, 1.2, (0, (4, 2))),
          'AI communities': (m[m.core].groupby('month').fear.mean() * 100, NAVY, 2.2, '-'),
          'Other communities': (m[~m.core].groupby('month').fear.mean() * 100, RED, 2.2, '-')}
ends = {}
from statsmodels.stats.proportion import proportion_confint
for sub, c in [(m[m.core], NAVY), (m[~m.core], RED)]:
    g = sub.groupby('month').fear.agg(['sum', 'size']).reindex(MONTHS)
    k3 = g['sum'].rolling(3, center=True, min_periods=2).sum(); n3 = g['size'].rolling(3, center=True, min_periods=2).sum()
    lo, hi = proportion_confint(k3, n3, method='wilson')
    ax.fill_between(X, lo * 100, hi * 100, color=c, alpha=.15, lw=0, zorder=2)
for k, (s, c, lw, ls) in series.items():
    y = smooth(s); ax.plot(X, y, color=c, lw=lw, ls=ls, zorder=3); ends[k] = y.dropna().iloc[-1]
oth = smooth(series['Other communities'][0]); pk = oth.loc['2024-01':'2024-04'].idxmax() if hasattr(oth, 'loc') else None
pos = dict(ends); order = sorted(pos, key=pos.get)
for a, b in zip(order, order[1:]):
    if pos[b] - pos[a] < 1.6: pos[b] = pos[a] + 1.6
for k, (s, c, lw, ls) in series.items():
    ax.text(pd.Timestamp('2025-01-12'), pos[k], k, color=c if c != GREY else MUTE, fontsize=7.8, va='center', fontweight='semibold' if lw > 2 else 'normal')
ax.set_ylim(0, 24); ax.set_yticks([0, 5, 10, 15, 20]); ax.set_yticklabels(['0', '5', '10', '15', '20%'])
xyears(ax); events(ax, 23.5); gap(ax, 0, 1)
yy = pd.Series(oth.values, index=MONTHS); pm = yy.loc['2023-11':'2024-05'].idxmax(); px = pd.Period(pm, 'M').to_timestamp() + pd.Timedelta(days=14)
ax.annotate(f"peak {yy[pm]:.0f}%, early 2024", (px, yy[pm]), (px - pd.Timedelta(days=200), yy[pm] + 2.2), fontsize=7, color=TXT, arrowprops=dict(arrowstyle='-', color=MUTE, lw=.6))
fig.subplots_adjust(left=.06, right=.77, top=.97, bottom=.09); save(fig, 'f02')

# F3 five groups
p = m.groupby(['month', 'community']).fear.mean().unstack() * 100
fig, ax = plt.subplots(figsize=(6.0, 3.2)); ygrid(ax); ends = {}
for c in ['General tech & society', 'Creative & language', 'Tech careers', 'AI core', 'Work & labor']:
    main = c in ('Work & labor', 'AI core'); y = smooth(p[c])
    ax.plot(X, y, color=COL[c], lw=2.4 if main else 1.1, alpha=1 if main else .8, zorder=3 if main else 2); ends[c] = y.dropna().iloc[-1]
pos = dict(ends); order = sorted(pos, key=pos.get)
for a, b in zip(order, order[1:]):
    if pos[b] - pos[a] < 1.7: pos[b] = pos[a] + 1.7
for c in ends:
    main = c in ('Work & labor', 'AI core')
    ax.text(pd.Timestamp('2025-01-12'), pos[c], NAME.get(c, c), color=COL[c], fontsize=7.8, va='center', fontweight='semibold' if main else 'normal')
ax.set_ylim(0, 35); ax.set_yticks([0, 10, 20, 30]); ax.set_yticklabels(['0', '10', '20', '30%'])
xyears(ax); events(ax, 34.5, gpt4_y=3.2); gap(ax, 0, 1)
fig.subplots_adjust(left=.06, right=.76, top=.97, bottom=.09); save(fig, 'f03')

# F4 dumbbell per subreddit
sb = pd.read_pickle('outputs/report/subs.pkl'); sb = sb[sb.p_test.notna()].sort_values('diff')
fig, ax = plt.subplots(figsize=(6.0, 4.6))
ax.xaxis.grid(True, color=GRID, lw=.7); ax.set_axisbelow(True)
for i, r in enumerate(sb.itertuples()):
    c = COL[r.community]; sig = r.p_holm < .05
    ax.plot([r.p2022, r.p2024], [i, i], color=c, lw=1.4, alpha=.9 if sig else .45)
    ax.scatter([r.p2022], [i], s=16, facecolor='#F6F1E7', edgecolor=c, lw=1, zorder=3)
    ax.scatter([r.p2024], [i], s=22, color=c if sig else '#F6F1E7', edgecolor=c, lw=1, zorder=3)
    ax.text(max(r.p2022, r.p2024) + 1.2, i, f"{r.diff:+.1f}".replace("-0.0", "0.0").replace("-", "−"), va='center', fontsize=6.8, color=TXT if sig else MUTE)
ax.set_yticks(range(len(sb))); ax.set_yticklabels([('r/' + s + (f' (n = {int(n)} in 2022)' if s == 'ArtistLounge' else '')) for s, n in zip(sb['sub'], sb['n2022'])], fontsize=7.4)
ax.set_xlim(0, 52); ax.set_xticks([0, 10, 20, 30, 40, 50]); ax.set_xticklabels(['0', '10', '20', '30', '40', '50%'])
ax.tick_params(axis='y', length=0); ax.set_ylim(-.8, len(sb) - .2)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker='o', ls='', mfc='#F6F1E7', mec=TXT, ms=4.5, label='2022'),
     Line2D([], [], marker='o', ls='', mfc=TXT, mec=TXT, ms=5, label='2024, change significant'),
     Line2D([], [], marker='o', ls='', mfc='#F6F1E7', mec=TXT, ms=5, label='2024, not significant')]
h += [Line2D([], [], color=COL[c], lw=2, label=NAME.get(c, c)) for c in ['Work & labor', 'Tech careers', 'General tech & society', 'Creative & language', 'AI core']]
ax.legend(handles=h, loc='lower right', bbox_to_anchor=(1, .07), frameon=False, fontsize=6.8, ncol=1, handlelength=1.4)
fig.subplots_adjust(left=.2, right=.98, top=.99, bottom=.06); save(fig, 'f04')

# F5 heatmap
m['q'] = pd.PeriodIndex(m.month, freq='M').asfreq('Q')
g = m.groupby(['subreddit', 'q']).fear.agg(['mean', 'size']).reset_index()
hv = g.pivot(index='subreddit', columns='q', values='mean') * 100; hn = g.pivot(index='subreddit', columns='q', values='size'); hv = hv.where(hn >= 30)
comm = m.drop_duplicates('subreddit').set_index('subreddit').community
rows = ['Layoffs', 'antiwork', 'careerguidance', 'jobs', 'cscareerquestions', 'ITCareerQuestions', 'Futurology', 'technology', 'singularity', 'ChatGPT']
hv = hv.loc[rows]
cmap = LinearSegmentedColormap.from_list('warm', ['#F6F1E7', '#EBD3AE', '#DDA174', '#C25A3E', '#8E1E26', '#4E1016'])
fig, ax = plt.subplots(figsize=(6.0, 2.9))
im = ax.imshow(hv.values, aspect='auto', cmap=cmap, vmin=0, vmax=55, interpolation='nearest'); ax.set_facecolor('#E9E4DA')
ax.set_yticks(range(len(rows))); ax.set_yticklabels(['r/' + r for r in rows], fontsize=7.8); ax.tick_params(axis='y', pad=12)
for i, r in enumerate(rows): ax.add_patch(plt.Rectangle((-0.88, i - .3), .22, .6, color=COL[comm[r]], clip_on=False, lw=0))
qs = [str(q) for q in hv.columns]
ax.set_xticks(range(len(qs))); ax.set_xticklabels([q.replace('Q', ' Q') if q.endswith('Q1') else q[-2:] for q in qs], fontsize=7.2)
ax.tick_params(axis='x', length=0); ax.spines['bottom'].set_visible(False)
ax.set_xticks(np.arange(-.5, len(qs)), minor=True); ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
ax.grid(which='minor', color='#F6F1E7', lw=1.5); ax.tick_params(which='minor', length=0)
ci = qs.index('2022Q4'); ax.annotate('ChatGPT', (ci, -.5), (ci, -1.1), ha='center', fontsize=7, color=TXT, annotation_clip=False)
cax = fig.add_axes([.45, .07, .5, .03]); cb = fig.colorbar(im, cax=cax, orientation='horizontal')
cb.ax.set_title('Fearful posts, %', fontsize=7.5, loc='left', color=TXT); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7, length=0)
fig.subplots_adjust(left=.22, right=.98, top=.93, bottom=.3); save(fig, 'f05')

# F6 domains, small multiples
D = R['domains']; groups = ['Work & labor', 'Tech careers', 'Creative & language', 'General tech & society', 'AI core']
fig, axs = plt.subplots(1, 4, figsize=(6.0, 2.2), sharey=True)
for ax, k, t in zip(axs, ['economic', 'social', 'everyday', 'existential'], ['Jobs and income', 'Society', 'Everyday life', 'Humanity\'s future']):
    vals = [D[g][k] for g in groups]
    ax.barh(range(len(groups)), vals, color=[COL[g] for g in groups], height=.62)
    for i, val in enumerate(vals): ax.text(val + 3, i, f"{val:.0f}", va='center', fontsize=7, color=TXT)
    ax.set_xlim(0, 115); ax.set_xticks([]); ax.spines['bottom'].set_visible(False); ax.set_title(t)
    ax.invert_yaxis() if k == 'economic' else None
axs[0].set_yticks(range(len(groups))); axs[0].set_yticklabels([NAME.get(g, g) for g in groups], fontsize=7.4); axs[0].tick_params(axis='y', length=0)
fig.subplots_adjust(left=.22, right=.99, top=.86, bottom=.03, wspace=.08); save(fig, 'f06')

# F7 personal locus by year
L = R['locus_personal']
fig, ax = plt.subplots(figsize=(6.0, 2.7)); ygrid(ax)
yrs = [0, 1, 2]; labs = {}
for g in ['General tech & society', 'Creative & language', 'Tech careers', 'AI core', 'Work & labor']:
    vals = [L[g][y] for y in ['2022', '2023', '2024']]; main = g in ('Work & labor', 'AI core')
    ax.plot(yrs, vals, color=COL[g], lw=2.2 if main else 1.1, marker='o', ms=3.5 if main else 2.5, alpha=1 if main else .85)
    labs[g] = (vals, COL[g], main)
ln = R['locus_nonAI']
vals = [ln[y]['pct'] for y in ['2022', '2023', '2024']]
err = [[vals[k] - ln[y]['ci'][0] for k, y in enumerate(['2022', '2023', '2024'])], [ln[y]['ci'][1] - vals[k] for k, y in enumerate(['2022', '2023', '2024'])]]
ax.errorbar(yrs, vals, yerr=err, color=TXT, lw=1, ls=(0, (2, 2)), marker='o', ms=2.5, capsize=2.5, elinewidth=.8)
lt = R['locus_trend']; ax.text(0, 88, f"Within subreddits: odds ratio {lt['or']:.2f} per year, p = {lt['p']:.3f}", fontsize=7.2, color=TXT, va='top')
labs['All other communities'] = (vals, TXT, False)
pos = {k: v[0][-1] for k, v in labs.items()}; order = sorted(pos, key=pos.get)
for a, b in zip(order, order[1:]):
    if pos[b] - pos[a] < 5: pos[b] = pos[a] + 5
for k, (vals, c, main) in labs.items():
    ax.text(2.08, pos[k], f"{NAME.get(k, k)}  {vals[0]:.0f} → {vals[-1]:.0f}", va='center', fontsize=7.4, color=c, fontweight='semibold' if main else 'normal')
ax.set_xticks(yrs); ax.set_xticklabels(['2022', '2023', '2024']); ax.set_xlim(-.1, 2.05)
ax.set_ylim(0, 95); ax.set_yticks([0, 20, 40, 60, 80]); ax.set_yticklabels(['0', '20', '40', '60', '80%'])
fig.subplots_adjust(left=.06, right=.66, top=.97, bottom=.09); save(fig, 'f07')

# F9 events vs placebo
er = pd.read_pickle('outputs/report/events.pkl'); er = er[er.delta.notna()].sort_values('date', ascending=False).reset_index(drop=True); pl = np.load('outputs/report/placebo.npy')
lo, hi = np.percentile(pl, [2.5, 97.5])
fig, ax = plt.subplots(figsize=(6.0, 3.3))
ax.axvspan(lo, hi, color='#ECE7DE', lw=0); ax.axvline(0, color='#B9B2A6', lw=.7)
for i, r in er.iterrows():
    c = RED if r.delta > 0 else NAVY
    ax.plot([0, r.delta], [i, i], color=c, lw=1.2, alpha=.7); ax.scatter([r.delta], [i], color=c, s=18, zorder=3)
ax.set_yticks(range(len(er))); ax.set_yticklabels([f"{l}  ({d[:7]})" for l, d in zip(er.label, er.date)], fontsize=7.4)
for i, r in er.iterrows():
    if r.label in ('Stable Diffusion', 'ChatGPT Launch'):
        ax.text(r.delta + .35, i, f"{r.delta:+.1f} pp (p = {r.p:.3f})", va='center', fontsize=6.8, color=TXT); ax.tick_params(axis='y', length=0)
ax.set_xlim(-8, 12.5); ax.set_xticks([-6, -4, -2, 0, 2, 4, 6]); ax.set_xticklabels(['−6', '−4', '−2', '0', '+2', '+4', '+6 pp'])
ax.text(hi - .1, len(er) - .3, '95% of 1,000\nrandom dates', fontsize=6.8, color=MUTE, ha='right', va='top')
fig.subplots_adjust(left=.28, right=.98, top=.99, bottom=.08); save(fig, 'f09')

# F10 jobs: two panels sharing x
j = pd.read_pickle('outputs/report/jobs.pkl').reindex(MONTHS)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.0, 3.6), sharex=True)
for ax in (a1, a2): ygrid(ax); xyears(ax, '2024-12-31'); gap(ax, 0, 1)
a1.plot(X, j.ind, color=TXT, lw=1.8); a1.set_title('Indeed job postings for software developers (Feb 2020 = 100)')
a1.set_ylim(0, 250); a1.set_yticks([0, 100, 200])
a2.plot(X, j.fear.rolling(3, center=True, min_periods=2).mean(), color=RED, lw=2.2)
a2.set_title('Fearful AI posts in Work & labor and Tech careers subreddits, %')
a2.set_ylim(0, 22); a2.set_yticks([0, 10, 20])
for ax, yt in ((a1, 245), (a2, 21.5)):
    ax.axvline(CHATGPT, color=MUTE, lw=.7, ls=(0, (3, 2)))
a1.text(CHATGPT + pd.Timedelta(days=7), 245, 'ChatGPT', fontsize=7.2, color=TXT, va='top')
fig.subplots_adjust(left=.06, right=.98, top=.93, bottom=.07, hspace=.35); save(fig, 'f10')

# F11 validation F1 by label
val = pd.DataFrame(R['val']); val = val[val.subset.str.startswith('independent')].set_index('dimension')
order = ['ai_related', 'fear', 'locus_personal', 'economic', 'everyday', 'existential', 'social']
lab = {'ai_related': 'About AI', 'fear': 'Fear (main label)', 'locus_personal': 'Personal fear', 'economic': 'Fear: jobs and income',
       'everyday': 'Fear: everyday life', 'existential': "Fear: humanity's future", 'social': 'Fear: society'}
fig, ax = plt.subplots(figsize=(6.0, 2.6)); ax.xaxis.grid(True, color=GRID, lw=.7); ax.set_axisbelow(True)
for i, k in enumerate(order):
    r = val.loc[k]; c = RED if k == 'fear' else NAVY
    ax.plot([r.f1_ci_low, r.f1_ci_high], [i, i], color=c, lw=1.4, alpha=.5); ax.scatter([r.f1], [i], color=c, s=26, zorder=3)
    ax.text(1.02, i, f"{r.f1:.2f}   n+ = {int(r.human_pos)}", va='center', fontsize=7, color=TXT)
kw = R['kw']; i = order.index('fear') + .32
ax.plot(kw['ci'], [i, i], color=MUTE, lw=1.2, alpha=.6); ax.scatter([kw['f1']], [i], facecolor='#F6F1E7', edgecolor=MUTE, s=22, zorder=3)
ax.text(kw['ci'][0] - .02, i, 'keyword baseline', ha='right', va='center', fontsize=6.8, color=MUTE)
ax.set_yticks(range(len(order))); ax.set_yticklabels([lab[k] for k in order], fontsize=7.6); ax.tick_params(axis='y', length=0)
ax.invert_yaxis(); ax.set_xlim(0, 1.0); ax.set_xticks([0, .2, .4, .6, .8, 1]); ax.axvline(.7, color=MUTE, lw=.7, ls=(0, (3, 2)))
fig.subplots_adjust(left=.22, right=.85, top=.98, bottom=.1); save(fig, 'f11')
print('ok')
