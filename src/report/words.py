"""Typical words of fearful posts: AI communities vs all other communities.

Method: weighted log-odds with an informative Dirichlet prior (Monroe et al., 2008,
"Fightin' Words"), computed on all fearful posts (fear = 1).
Input : data/final/reddit_ai_fear_final_657213.parquet
Output: outputs/report/fightin_words.csv (one row per word/bigram with its z-score), used by src/report/fig8.py
Run from the repository root:  python src/report/words.py
"""
import os, pandas as pd, numpy as np, re, collections
os.makedirs('outputs/report', exist_ok=True)
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as SW
c=pd.read_parquet('data/final/reddit_ai_fear_final_657213.parquet',columns=['id','community','title','selftext'])
L=pd.read_parquet('data/final/reddit_ai_fear_final_657213.parquet',columns=['id','fear'])
m=c.merge(L,on='id'); f=m[m.fear==1].copy()
f['grp']=np.where(f.community=='AI core','ai','non')
extra={'png','webp','jpg','preview','redd','width','format','auto','removed','deleted','https','http','www','com','amp','x200b','just','like','im','dont','ive','don','ve','ll','gt','really','think','know','going','want','get','got','people'}
stop=set(SW)|extra
def toks(t):
    t=re.sub(r'https?://\S+|\S+\.(png|jpg|jpeg|gif|webp)\S*|&\w+;','',t)
    w=[x for x in re.findall(r"[a-z][a-z']+",t.lower().replace("’","'")) ]
    w=[x.replace("'","") for x in w]
    w=[x for x in w if x not in stop and len(x)>2]
    return w+[a+' '+b for a,b in zip(w,w[1:])]
cnt={g:collections.Counter() for g in ['ai','non']}
for g,t,s in zip(f.grp,f.title.fillna(''),f.selftext.fillna('')):
    cnt[g].update(set(toks(t+' '+s)))   # document frequency
ndoc=f.grp.value_counts().to_dict(); print(ndoc)
allc=cnt['ai']+cnt['non']
vocab=[w for w,n in allc.items() if n>=40]
y_i=np.array([cnt['ai'][w] for w in vocab],float); y_j=np.array([cnt['non'][w] for w in vocab],float)
a=np.array([allc[w] for w in vocab],float); a0=a.sum()*0.01/ a.sum()  # scale prior
alpha=a*0.01; A0=alpha.sum(); ni,nj=y_i.sum(),y_j.sum()
d=np.log((y_i+alpha)/(ni+A0-y_i-alpha))-np.log((y_j+alpha)/(nj+A0-y_j-alpha))
var=1/(y_i+alpha)+1/(y_j+alpha); z=d/np.sqrt(var)
r=pd.DataFrame({'w':vocab,'z':z,'ai':y_i,'non':y_j}).sort_values('z')
r['ai_pct']=r.ai/ndoc['ai']*100; r['non_pct']=r.non/ndoc['non']*100
print(r.head(25).to_string()); print(r.tail(25).to_string())
r.to_csv('outputs/report/fightin_words.csv',index=False)
