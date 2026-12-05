"""Figure 8 of the report: words most typical of fearful posts in each group.

Reads the z-scores from outputs/report/fightin_words.csv (made by src/report/words.py), drops brand and
product names (ChatGPT, OpenAI, ...) and plots the top 12 words for AI communities and
for all other communities side by side.
Input : outputs/report/fightin_words.csv
Output: figures/report/f08.svg
Run from the repository root:  python src/report/fig8.py
"""
import pandas as pd, matplotlib, glob
matplotlib.use('svg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob('/usr/share/fonts/opentype/inter/Inter-*.otf'): fm.fontManager.addfont(f)
plt.rcParams.update({'font.family':'Inter','font.size':8,'svg.fonttype':'path','figure.facecolor':'none','axes.facecolor':'none'})
RED='#B8292F'; BLUE='#2E4A6B'; TXT='#3A3631'
r=pd.read_csv('outputs/report/fightin_words.csv')
brands={'chat','chat gpt','asked','prompt','prompts','access','chatgpt','openai','gpt','claude','model','asked chatgpt','gpt4','bard','gemini','google','microsoft'}
r=r[~r.w.isin(brands)]
non=r.nsmallest(12,'z').iloc[::-1]; ai=r.nlargest(12,'z').iloc[::-1]
fig,(a1,a2)=plt.subplots(1,2,figsize=(6.0,2.7),sharey=False)
for ax,d,col,side in [(a1,non,RED,'left'),(a2,ai,BLUE,'right')]:
    v=d.z.abs().values; y=range(len(d))
    ax.barh(y,-v if side=='left' else v,color=col,height=.62)
    for i,(w,val) in enumerate(zip(d.w,v)):
        w={'agi':'AGI','asi':'ASI'}.get(w,w)
        if side=='left': ax.text(-val-1,i,w,ha='right',va='center',fontsize=8,color=TXT)
        else: ax.text(val+1,i,w,ha='left',va='center',fontsize=8,color=TXT)
    ax.set_yticks([]); 
    for s in ['top','right','left']: ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color('#B9B2A6'); ax.tick_params(axis='x',colors=TXT,length=0)
a1.set_xlim(-55,0); a2.set_xlim(0,55)
a1.set_xticks([-40,-20,0]); a1.set_xticklabels(['40','20','0'])
a2.set_xticks([20,40]); 
a1.set_title('Non-AI communities',color=RED,fontsize=9,fontweight='semibold',loc='right')
a2.set_title('AI communities',color=BLUE,fontsize=9,fontweight='semibold',loc='left')
fig.text(.5,.01,'How distinctive the word is for the group (z-score)',ha='center',fontsize=7.5,color=TXT)
fig.subplots_adjust(left=.02,right=.98,wspace=.02,top=.9,bottom=.12); import os; os.makedirs('figures/report', exist_ok=True); fig.savefig('figures/report/f08.svg')
print(non.w.tolist()[::-1]); print(ai.w.tolist()[::-1])
print(non[['w','ai_pct','non_pct']].round(1).to_string()); print(ai[['w','ai_pct','non_pct']].round(1).to_string())
