"""All numbers used in the report (4_14.pdf).

Input : data/final/reddit_ai_fear_final_657213.parquet, data/external/, data/validation/
Output: outputs/report/stats.json (every number in the report) and intermediate tables (*.pkl, placebo.npy)
Run from the repository root:  python src/report/analysis.py
"""
import os; os.makedirs('outputs/report', exist_ok=True)
import json, numpy as np, pandas as pd, statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.multitest import multipletests
from scipy import stats

R = {}
SRC = 'data/final/reddit_ai_fear_final_657213.parquet'
m = pd.read_parquet(SRC); m['fear'] = m.fear.astype(int)
m['core'] = m.is_ai_core; m['ts'] = m.created_utc; m['year'] = m.month.str[:4]
for k in ['economic', 'social', 'everyday', 'existential']: m[k] = m[k].astype(int)
m['date'] = pd.to_datetime(m.ts, unit='s')
m['t'] = (m.date - pd.Timestamp('2022-01-01')).dt.days / 365.25
m['grp'] = np.where(m.core, 'AI', 'nonAI')
m.drop(columns=['title', 'selftext']).to_pickle('outputs/report/m.pkl')

R['n_posts'] = len(m); R['n_subs'] = m.subreddit.nunique()
R['n_core'] = int(m.core.sum()); R['n_noncore'] = int((~m.core).sum())
R['n_fear'] = int(m.fear.sum())
R['n_by_group'] = m.groupby('community').size().to_dict()
R['subs_by_group'] = m.groupby('community').subreddit.nunique().to_dict()
R['ai_rel0_share'] = float((m.ai_related == 0).mean()); R['ai_rel0_fear'] = int(m[m.ai_related == 0].fear.sum())

def ci(k, n):
    lo, hi = proportion_confint(k, n, method='wilson'); return [round(lo * 100, 1), round(hi * 100, 1)]

def yr(d):
    g = d.groupby('year').fear.agg(['sum', 'size'])
    return {y: {'pct': round(r['sum'] / r['size'] * 100, 2), 'n': int(r['size']), 'ci': ci(r['sum'], r['size'])} for y, r in g.iterrows()}

R['year_all'] = yr(m); R['year_nonAI'] = yr(m[~m.core]); R['year_AI'] = yr(m[m.core])
R['year_group'] = {c: yr(d) for c, d in m.groupby('community')}
R['year_ai_rel1_nonAI'] = yr(m[(~m.core) & (m.ai_related == 1)])

# volume
v = m.groupby(['month', 'core']).size().unstack()
R['vol_2022_nonAI_m'] = float(v.loc[v.index < '2022-12', False].mean())
R['vol_core_share'] = {y: round(float(m[m.year == y].core.mean() * 100), 1) for y in ['2022', '2023', '2024']}
R['vol_nov22'] = int(v.loc['2022-11'].sum()); R['vol_dec22'] = int(v.loc['2022-12'].sum())
R['vol_year'] = m.groupby('year').size().to_dict()

# logistic: trend with subreddit FE, cluster by subreddit
def trend(d, label):
    f = smf.glm('fear ~ t + C(subreddit)', d, family=__import__('statsmodels.api').api.families.Binomial()).fit(
        cov_type='cluster', cov_kwds={'groups': pd.factorize(d.subreddit)[0]})
    b, se = f.params['t'], f.bse['t']
    R['trend_' + label] = {'or': round(np.exp(b), 3), 'lo': round(np.exp(b - 1.96 * se), 3), 'hi': round(np.exp(b + 1.96 * se), 3), 'p': float(f.pvalues['t'])}
trend(m[~m.core], 'nonAI'); trend(m[m.core], 'AI')
# post-ChatGPT step for non-AI, with subreddit FE
d = m[~m.core].copy(); d['post'] = (d.date >= '2022-11-30').astype(int)
import statsmodels.api as sm
f = smf.glm('fear ~ post + C(subreddit)', d, family=sm.families.Binomial()).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(d.subreddit)[0]})
b, se = f.params['post'], f.bse['post']
R['step_nonAI'] = {'or': round(np.exp(b), 2), 'lo': round(np.exp(b - 1.96 * se), 2), 'hi': round(np.exp(b + 1.96 * se), 2), 'p': float(f.pvalues['post'])}

# shift-share 2022 -> 2024 pooled: within vs composition across the 28 subreddits
for y0, y1 in [('2022', '2024'), ('2023', '2024')]:
  a = m[m.year == y0].groupby('subreddit').fear.agg(['mean', 'size']); b2 = m[m.year == y1].groupby('subreddit').fear.agg(['mean', 'size'])
  s = a.join(b2, lsuffix='0', rsuffix='1').dropna(); s['w0'] = s.size0 / s.size0.sum(); s['w1'] = s.size1 / s.size1.sum()
  within = ((s.mean1 - s.mean0) * (s.w0 + s.w1) / 2).sum() * 100; comp = ((s.w1 - s.w0) * (s.mean0 + s.mean1) / 2).sum() * 100
  R['shift_share_' + y0] = {'total': round(within + comp, 2), 'within': round(within, 2), 'composition': round(comp, 2), 'cf_y1_with_y0_weights': round(float((s.mean1 * s.w0).sum() * 100), 2)}

# per-subreddit 2022 vs 2024
rows = []
for sub, d in m.groupby('subreddit'):
    r = {'sub': sub, 'community': d.community.iloc[0]}
    for y in ['2022', '2024']:
        x = d[d.year == y]; r['n' + y] = len(x); r['p' + y] = x.fear.mean() * 100 if len(x) else np.nan; r['ci' + y] = ci(x.fear.sum(), len(x)) if len(x) else None
    if r['n2022'] >= 30 and r['n2024'] >= 30:
        t = [[d[d.year == '2022'].fear.sum(), r['n2022'] - d[d.year == '2022'].fear.sum()], [d[d.year == '2024'].fear.sum(), r['n2024'] - d[d.year == '2024'].fear.sum()]]
        r['p_test'] = stats.chi2_contingency(t)[1]
    rows.append(r)
sb = pd.DataFrame(rows); ok = sb.p_test.notna()
sb.loc[ok, 'p_holm'] = multipletests(sb.loc[ok, 'p_test'], method='holm')[1]
sb['diff'] = sb.p2024 - sb.p2022
sb.to_pickle('outputs/report/subs.pkl')
R['subs_tested'] = int(ok.sum()); R['subs_sig_up'] = int(((sb.p_holm < .05) & (sb['diff'] > 0)).sum()); R['subs_sig_down'] = int(((sb.p_holm < .05) & (sb['diff'] < 0)).sum())
R['subs_table'] = sb[['sub', 'community', 'n2022', 'n2024', 'p2022', 'p2024', 'diff', 'p_holm']].round(3).to_dict('records')

# quarter peaks
m['q'] = pd.PeriodIndex(m.month, freq='M').asfreq('Q').astype(str)
qq = m.groupby(['subreddit', 'q']).fear.agg(['mean', 'size']).reset_index(); qq = qq[qq['size'] >= 30]
R['top_cells'] = qq.sort_values('mean', ascending=False).head(6).round(3).to_dict('records')
wl = m[m.community == 'Work & labor'].groupby('month').fear.mean().reindex(pd.period_range('2022-01', '2024-12', freq='M').astype(str)) * 100
wl3 = wl.rolling(3, center=True, min_periods=2).mean()
R['wl3'] = {k: round(float(wl3[k]), 1) for k in ['2022-11', '2023-05', '2023-06', '2024-12']}

# domains among fearful
fe = m[m.fear == 1]
R['domains'] = {c: {k: round(float(d[k].astype(int).mean() * 100), 1) for k in ['economic', 'social', 'everyday', 'existential']} | {'n': len(d)} for c, d in fe.groupby('community')}
# locus
R['locus_personal'] = {c: {y: round(float((d[d.year == y].locus == 'personal').mean() * 100), 1) for y in ['2022', '2023', '2024']} for c, d in fe.groupby('community')}
fn = fe[~fe.core]
R['locus_nonAI'] = {y: {'pct': round(float((fn[fn.year == y].locus == 'personal').mean() * 100), 1), 'n': int((fn.year == y).sum()), 'ci': ci((fn[fn.year == y].locus == 'personal').sum(), (fn.year == y).sum())} for y in ['2022', '2023', '2024']}
fa = fe[fe.core]
R['locus_AI'] = {y: round(float((fa[fa.year == y].locus == 'personal').mean() * 100), 1) for y in ['2022', '2023', '2024']}
fn2 = fn.copy(); fn2['pers'] = (fn2.locus == 'personal').astype(int)
f = smf.glm('pers ~ t + C(subreddit)', fn2, family=sm.families.Binomial()).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(fn2.subreddit)[0]})
R['locus_trend'] = {'or': round(np.exp(f.params['t']), 3), 'lo': round(np.exp(f.params['t'] - 1.96 * f.bse['t']), 3), 'hi': round(np.exp(f.params['t'] + 1.96 * f.bse['t']), 3), 'p': float(f.pvalues['t'])}

# event study on non-AI daily series: 14 days after minus 14 days before
ev = pd.read_csv('data/external/ai_events_timeline.csv', parse_dates=['date'])
dn = m[~m.core].copy(); dn['day'] = dn.date.dt.floor('D')
daily = dn.groupby('day').fear.agg(['sum', 'size']).reindex(pd.date_range('2022-01-01', '2024-12-31'), fill_value=0)
W = 14
def delta(t0):
    pre = daily.loc[t0 - pd.Timedelta(days=W):t0 - pd.Timedelta(days=1)]; post = daily.loc[t0:t0 + pd.Timedelta(days=W - 1)]
    if pre['size'].sum() < 50 or post['size'].sum() < 50: return np.nan
    return (post['sum'].sum() / post['size'].sum() - pre['sum'].sum() / pre['size'].sum()) * 100
rng = np.random.default_rng(42)
cand = pd.date_range('2022-01-20', '2024-12-15')
evd = ev.date.tolist()
cand = [c for c in cand if min(abs((c - e).days) for e in evd) > W]
pl = np.array([delta(c) for c in rng.choice(cand, 1000, replace=True)]); pl = pl[~np.isnan(pl)]
er = []
for _, e in ev.iterrows():
    dlt = delta(e.date); p = (np.sum(np.abs(pl) >= abs(dlt)) + 1) / (len(pl) + 1) if not np.isnan(dlt) else np.nan
    er.append({'id': e.event_id, 'label': e.short_label, 'date': str(e.date.date()), 'delta': dlt, 'p': p})
er = pd.DataFrame(er); ok_ = er.p.notna(); er.loc[ok_, 'p_holm'] = multipletests(er.loc[ok_, 'p'], method='holm')[1]
er.to_pickle('outputs/report/events.pkl'); np.save('outputs/report/placebo.npy', pl)
R['events'] = er.round(4).to_dict('records'); R['placebo_n'] = len(pl); R['placebo_q'] = [round(float(np.percentile(pl, 2.5)), 2), round(float(np.percentile(pl, 97.5)), 2)]
R['events_raw_sig'] = int((er.p < .05).sum()); R['events_holm_sig'] = int((er.p_holm < .05).sum())

# job market
ind = pd.read_csv('data/external/raw/IHLIDXUSTPSOFTDEVE.csv', parse_dates=['observation_date'])
ind['month'] = ind.observation_date.dt.to_period('M').astype(str); ind = ind.groupby('month').IHLIDXUSTPSOFTDEVE.mean()
car = m[m.community.isin(['Work & labor', 'Tech careers'])].groupby('month').fear.mean() * 100
j = pd.concat([car.rename('fear'), ind.rename('ind')], axis=1).loc['2022-01':'2024-12'].dropna()
j.to_pickle('outputs/report/jobs.pkl')
rho = stats.spearmanr(j.fear, j.ind); rd = stats.spearmanr(j.fear.diff().dropna(), j.ind.diff().dropna())
R['jobs'] = {'rho_level': round(rho.statistic, 2), 'p_level': float(rho.pvalue), 'rho_diff': round(rd.statistic, 2), 'p_diff': float(rd.pvalue), 'n': len(j),
             'ind_start': round(float(ind['2022-01']), 1), 'ind_end': round(float(ind['2024-12']), 1), 'ind_peak': round(float(ind.loc['2022-01':'2022-12'].max()), 1),
             'ind_peak_month': ind.loc['2022-01':'2022-12'].idxmax()}

# engagement on candidate subset
e = m.copy(); e['len'] = np.log1p((e.title.fillna('') + ' ' + e.selftext.fillna('')).str.len()); e['lc'] = np.log1p(e.num_comments)
f = smf.ols('lc ~ fear + len + C(subreddit) + C(month)', e).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(e.subreddit)[0]})
bb, se = f.params['fear'], f.bse['fear']
R['eng'] = {'n': len(e), 'n_fear': int(e.fear.sum()), 'pct': round((np.exp(bb) - 1) * 100, 1), 'lo': round((np.exp(bb - 1.96 * se) - 1) * 100, 1), 'hi': round((np.exp(bb + 1.96 * se) - 1) * 100, 1), 'p': float(f.pvalues['fear']),
            'median_fear': float(e[e.fear == 1].num_comments.median()), 'median_nofear': float(e[e.fear == 0].num_comments.median()),
            'by_core': {str(k): {'fear': float(d[d.fear == 1].num_comments.median()), 'nofear': float(d[d.fear == 0].num_comments.median())} for k, d in e.groupby('core')}}
e.drop(columns=['title', 'selftext']).to_pickle('outputs/report/eng.pkl')

# validation
v = pd.read_csv('data/validation/production_llm_vs_human_independent100.csv'); R['val'] = v.to_dict('records')
h = pd.read_csv('data/validation/human_labels_270.csv'); h = h[h.label_mode == 'human_independent']
l = pd.read_parquet('data/final/reddit_ai_fear_final_657213.parquet')[['id', 'fear']].rename(columns={'fear': 'llm'})
p = pd.read_csv('data/validation/keyword_labels_validation.csv', usecols=['id', 'fear_kw'])
z = h.merge(l, on='id').merge(p, on='id').dropna(subset=['llm'])
y = z.fear.astype(int).values; L = z.llm.astype(int).values; K = (z.fear_kw > 0).astype(int).values
def f1(y, x):
    tp = ((y == 1) & (x == 1)).sum(); fp = ((y == 0) & (x == 1)).sum(); fn_ = ((y == 1) & (x == 0)).sum()
    return 2 * tp / (2 * tp + fp + fn_) if tp else 0.0
bs = []
for _ in range(5000):
    i = rng.integers(0, len(y), len(y)); bs.append((f1(y[i], L[i]), f1(y[i], K[i])))
bs = np.array(bs); dlt = bs[:, 0] - bs[:, 1]
tpk = int(((y == 1) & (K == 1)).sum()); fpk = int(((y == 0) & (K == 1)).sum()); fnk = int(((y == 1) & (K == 0)).sum())
R['kw'] = {'n': len(y), 'f1': round(f1(y, K), 3), 'ci': [round(np.percentile(bs[:, 1], 2.5), 2), round(np.percentile(bs[:, 1], 97.5), 2)],
           'prec': round(tpk / (tpk + fpk), 2), 'rec': round(tpk / (tpk + fnk), 2), 'tp': tpk, 'fp': fpk, 'fn': fnk,
           'diff': round(float(f1(y, L) - f1(y, K)), 3), 'diff_ci': [round(np.percentile(dlt, 2.5), 2), round(np.percentile(dlt, 97.5), 2)]}
json.dump(R, open('outputs/report/stats.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print(json.dumps({k: R[k] for k in R if k not in ('subs_table', 'events', 'val')}, indent=1, default=str))

# authors: newcomers vs pre-ChatGPT authors, author-weighted share, top posters, same authors (non-AI communities)
d = m[~m.core].copy(); d = d[d.author.notna() & ~d.author.isin(['[deleted]', 'AutoModerator'])]
first = d.groupby('author').date.min(); d['newcomer'] = d.author.map(first) >= pd.Timestamp('2022-11-30')
A = {'n_posts': len(d)}
for y in ['2022', '2024']:
    x = d[d.year == y]
    A[y] = {'newcomer_share': round(x.newcomer.mean() * 100, 1), 'fear_newcomer': round(x[x.newcomer].fear.mean() * 100, 1) if x.newcomer.any() else None,
            'fear_preChatGPT': round(x[~x.newcomer].fear.mean() * 100, 1), 'n_preChatGPT': int((~x.newcomer).sum())}
A['author_weighted'] = (d.groupby(['year', 'author']).fear.mean().groupby('year').mean() * 100).round(1).to_dict()
top = d[(d.year == '2024') & (d.fear == 1)].groupby('author').size().sort_values(ascending=False)
A['top10_share_fear2024'] = round(top.head(10).sum() / top.sum() * 100, 1)
A['without_top10'] = (d[~d.author.isin(top.head(10).index)].groupby('year').fear.mean() * 100).round(1).to_dict()
g = d[d.year.isin(['2022', '2024'])].groupby(['author', 'year']).fear.mean().unstack().dropna()
A['same_authors'] = {'n': len(g), '2022': round(g['2022'].mean() * 100, 1), '2024': round(g['2024'].mean() * 100, 1), 'p_wilcoxon': float(stats.wilcoxon(g['2022'], g['2024']).pvalue)}
R['authors'] = A
# seasonality: same calendar month, year over year (non-AI communities)
dm = m[~m.core].copy(); dm['mo'] = dm.month.str[5:]
t = dm.groupby(['mo', 'year']).fear.mean().unstack() * 100
R['same_month'] = {f'{a}_{b}': {'up': int((t[b] > t[a]).sum()), 'n': int(t[[a, b]].dropna().shape[0]), 'mean_diff': round(float((t[b] - t[a]).mean()), 1)} for a, b in [('2022', '2024'), ('2023', '2024')]}
json.dump(R, open('outputs/report/stats.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print(R['authors'], R['same_month'])
