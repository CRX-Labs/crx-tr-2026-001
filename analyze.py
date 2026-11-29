"""Rebuild vector figures and exact finite-support analysis from archived CSVs.
No model training is performed; analytical values are independent enumeration.
"""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
D=R/'data'; F=R/'figures'; F.mkdir(exist_ok=True)
S=pd.read_csv(D/'summary.csv'); runs=pd.read_csv(D/'runs.csv')
pat=list(itertools.product([0,1],repeat=3))
def g(x):
 a,b,c=x; return 1 if a and b else 2 if not a and c else 0
def exact(p,rho,q):
 joint=np.zeros((8,3))
 for x in pat:
  independent=np.prod([pj if bit else 1-pj for bit,pj in zip(x,p)])
  shared=max(0,min([pj for bit,pj in zip(x,p) if bit]+[1])-max([pj for bit,pj in zip(x,p) if not bit]+[0]))
  for i,z in enumerate(pat):
   h=sum(a!=b for a,b in zip(x,z)); joint[i,g(x)]+=((1-rho)*independent+rho*shared)*q**h*(1-q)**(3-h)
 assert np.isclose(joint.sum(),1)
 return sum(joint[i,g(z)] for i,z in enumerate(pat)),joint.max(axis=1).sum()
scenarios=[('Clean',(.35,.4,.45),0,0),('Flip 5%',(.35,.4,.45),0,.05),('Flip 15%',(.35,.4,.45),0,.15),('Flip 30%',(.35,.4,.45),0,.30),('Combined',(.65,.25,.70),.7,.15)]
rows=[]
for name,p,rho,q in scenarios:
 a,b=exact(p,rho,q); rows.append((name,a,b,1-b,b-a))
ex=pd.DataFrame(rows,columns=['scenario','rule_accuracy','bayes_accuracy','irreducible_error','rule_excess_error']); ex.to_csv(D/'exact_risk.csv',index=False,float_format='%.10f'); print(ex.to_string(index=False))
z=runs[runs.scenario=='Combined'].pivot(index='seed',columns='model',values='brier'); delta=z.GaussianNB-z.BernoulliNB
print('Paired Brier difference mean, SD, min, max, positive:',delta.mean(),delta.std(),delta.min(),delta.max(),(delta>0).sum())
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.labelsize':9,'legend.fontsize':8,'axes.linewidth':.7,'savefig.bbox':'tight'})
fig,ax=plt.subplots(figsize=(6.3,2.8)); qgrid=np.linspace(0,.5,201); a,b=np.array([exact((.35,.4,.45),0,q) for q in qgrid]).T
ax.plot(qgrid*100,b*100,label='Exact Bayes optimum',color='#124d66',lw=2); ax.plot(qgrid*100,a*100,label='Exact fixed rule',color='#a35225',ls='--',lw=1.6)
for model,marker,color in [('GaussianNB','o','#a35225'),('Oracle','s','#124d66'),('Dummy','^','#606a74')]:
 t=S[S.model==model].set_index('scenario').loc[[x[0] for x in scenarios[:4]]]; ax.errorbar([0,5,15,30],t.accuracy_mean*100,yerr=t.accuracy_std*100,fmt=marker,color=color,ms=4,capsize=2,label={'GaussianNB':'Learned / fixed rule','Oracle':'Simulated oracle','Dummy':'Dummy'}[model])
ax.set(xlabel='Independent bit-flip probability (%)',ylabel='Accuracy (%)',xlim=(-1,51),ylim=(40,103)); ax.grid(alpha=.18); ax.legend(ncol=2,loc='upper right',frameon=False,columnspacing=2.0,handletextpad=.65,labelspacing=.5,borderaxespad=.6); fig.savefig(F/'noise.pdf'); plt.close(fig)
loo=pd.read_csv(D/'leave_pattern_out.csv',dtype={'pattern':str}); order=['Dummy','GaussianNB','BernoulliNB','Logistic','Decision tree']; t=loo.groupby(['model','pattern']).correct.mean().unstack().loc[order]; fig,ax=plt.subplots(figsize=(5.9,2.35)); im=ax.imshow(t,vmin=0,vmax=1,cmap='cividis',aspect='auto'); ax.set_xticks(range(8),t.columns); ax.set_yticks(range(5),t.index); ax.set_xlabel('Excluded binary pattern');
for i in range(5):
 for j in range(8): ax.text(j,i,f'{t.iloc[i,j]:.2f}',ha='center',va='center',color='white' if t.iloc[i,j]<.45 else 'black',fontsize=8)
fig.colorbar(im,ax=ax,label='Correct fraction',fraction=.03,pad=.025); fig.savefig(F/'support.pdf'); plt.close(fig)
fig,ax=plt.subplots(figsize=(3.2,2.7)); order=['Dummy','GaussianNB','BernoulliNB','Logistic','Decision tree','Fixed rule','Oracle']; t=S[S.scenario=='Combined'].set_index('model').loc[order]; ax.barh(range(7),t.brier_mean,xerr=t.brier_std,color=['#9aa6ad','#507889','#2e807f','#507889','#507889','#9aa6ad','#124d66'],capsize=2); ax.set_yticks(range(7),order); ax.invert_yaxis(); ax.set_xlabel('Multiclass Brier score'); ax.grid(axis='x',alpha=.18); fig.savefig(F/'brier.pdf'); plt.close(fig)
fig,ax=plt.subplots(figsize=(3.2,2.7)); ax.plot([0,1],[0,1],ls='--',color='0.5',label='Ideal'); P=pd.read_csv(D/'seed42_predictions.csv');
for k,c,m in [('GaussianNB','#a35225','o'),('BernoulliNB','#2e807f','s'),('Logistic','#606a74','^'),('Oracle','#124d66','D')]:
 t=P[(P.scenario=='Combined')&(P.model==k)]; p=t[['p_baseline','p_elevated','p_attention']].to_numpy(); conf=p.max(1); ok=p.argmax(1)==t.target.to_numpy(); bins=np.minimum((conf*10).astype(int),9); occupied=np.unique(bins); ax.plot([conf[bins==i].mean() for i in occupied],[ok[bins==i].mean() for i in occupied],marker=m,ms=3,lw=1,color=c,label=k)
ax.set(xlabel='Mean confidence',ylabel='Observed accuracy',xlim=(0,1.02),ylim=(0,1.02)); ax.grid(alpha=.18); ax.legend(loc='upper left',frameon=False,fontsize=7); fig.savefig(F/'calibration.pdf'); plt.close(fig)
