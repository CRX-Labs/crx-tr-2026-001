"""CRX-TR-2026-001: synthetic classification benchmark; no human data."""
import itertools, json, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
P=np.array([.35,.40,.45]); SHIFT=np.array([.65,.25,.70]); PAT=np.array(list(itertools.product([0,1],repeat=3)))
CLASSES=np.arange(3); NAMES=['Baseline proxy','Elevated proxy','Attention proxy']
SEEDS=list(range(42,72)); N=600; TEST_N=2000
SCENARIOS={'Clean':(P,0,0),'Flip 5%':(P,0,.05),'Flip 15%':(P,0,.15),'Flip 30%':(P,0,.30),'Marginal shift':(SHIFT,0,0),'Correlated':(P,.7,0),'Combined':(SHIFT,.7,.15)}
MODELS=['Dummy','GaussianNB','BernoulliNB','Logistic','Decision tree','Fixed rule','Oracle']
def labels(x):
    a,b,c=x.T
    return np.where((a==1)&(b==1),1,np.where((c==1)&(a==0),2,0))
def generate(rng,n,p=P,rho=0):
    x=(rng.random((n,3))<p).astype(int)
    if rho:
        ix=rng.random(n)<rho
        x[ix]=(rng.random((ix.sum(),1))<p).astype(int)
    return x
def article_data(seed):
    r=np.random.default_rng(seed)
    x=np.column_stack([r.choice([0,1],size=N,p=[1-p,p]) for p in P])
    return x,labels(x)
def observe(rng,x,flip):
    return x ^ (rng.random(x.shape)<flip).astype(int)
def prior(p,rho):
    independent=np.prod(np.where(PAT,p,1-p),axis=1)
    lo=np.max(np.where(PAT==0,p,0),axis=1); hi=np.min(np.where(PAT==1,p,1),axis=1)
    shared=np.maximum(hi-lo,0)
    return (1-rho)*independent+rho*shared
def oracle(x,p,rho,flip):
    h=(PAT[:,None,:]!=PAT[None,:,:]).sum(axis=2)
    joint=prior(p,rho)[:,None]*flip**h*(1-flip)**(3-h)
    probs=joint.T@np.eye(3)[labels(PAT)]
    den=probs.sum(axis=1,keepdims=True)
    probs=np.divide(probs,den,out=np.eye(3)[labels(PAT)].astype(float),where=den>0)
    return probs[x@np.array([4,2,1])]
def models(seed):
    return {'Dummy':DummyClassifier(strategy='prior'),'GaussianNB':GaussianNB(),'BernoulliNB':BernoulliNB(),'Logistic':LogisticRegression(max_iter=1000,random_state=seed),'Decision tree':DecisionTreeClassifier(random_state=seed)}
def scores(y,probs):
    pred=probs.argmax(1); conf=probs.max(1); ok=pred==y
    bins=np.minimum((conf*10).astype(int),9)
    ece=sum((bins==i).mean()*abs(conf[bins==i].mean()-ok[bins==i].mean()) for i in range(10) if (bins==i).any())
    return dict(accuracy=accuracy_score(y,pred),balanced_accuracy=balanced_accuracy_score(y,pred),macro_f1=f1_score(y,pred,labels=CLASSES,average='macro',zero_division=0),brier=np.mean(np.sum((probs-np.eye(3)[y])**2,axis=1)),nll=log_loss(y,probs,labels=CLASSES),ece=ece)
def aligned(m,x):
    result=np.zeros((len(x),3)); result[:,m.classes_.astype(int)]=m.predict_proba(x); return result
def run():
    rows=[]; audit=[]; loo=[]; neg=[]; pred_rows=[]
    for seed in SEEDS:
        x,y=article_data(seed); tr,te=train_test_split(np.arange(N),test_size=.2,random_state=seed,stratify=y)
        fitted={k:m.fit(x[tr],y[tr]) for k,m in models(seed).items()}
        a={tuple(v) for v in x[tr]}; b={tuple(v) for v in x[te]}
        audit.append(dict(seed=seed,train_patterns=len(a),test_patterns=len(b),shared_patterns=len(a&b),test_rows_seen=sum(tuple(v) in a for v in x[te]),baseline_count=int((y==0).sum()),elevated_count=int((y==1).sum()),attention_count=int((y==2).sum())))
        def evaluate(s,obs,target,params):
            ps={k:aligned(m,obs) for k,m in fitted.items()}; ps['Fixed rule']=np.eye(3)[labels(obs)]; ps['Oracle']=oracle(obs,*params)
            for k,pr in ps.items():
                rows.append(dict(seed=seed,scenario=s,model=k,n=len(target),**scores(target,pr)))
                if seed==42 and s in ['Clean','Flip 15%','Combined']:
                    for yy,pp in zip(target,pr): pred_rows.append([seed,s,k,int(yy),*pp])
        evaluate('Article holdout',x[te],y[te],(P,0,0))
        for j,(s,params) in enumerate(SCENARIOS.items()):
            p,rho,flip=params; rng=np.random.default_rng(np.random.SeedSequence([seed,j,100])); latent=generate(rng,TEST_N,p,rho); obs=observe(rng,latent,flip)
            evaluate(s,obs,labels(latent),params)
        # Negative control: independently permute the training labels; clean test labels unchanged.
        shuffled=np.random.default_rng(seed+1000).permutation(y[tr])
        for k,m in models(seed).items():
            m.fit(x[tr],shuffled); neg.append(dict(seed=seed,model=k,**scores(y[te],aligned(m,x[te]))))
        # Leave one of the eight possible combinations out; test that single pattern.
        for pat in PAT:
            keep=(x!=pat).any(axis=1); yy=int(labels(pat[None,:])[0]); assert keep.any()
            for k,m in models(seed).items():
                m.fit(x[keep],y[keep]); pr=aligned(m,pat[None,:])[0]
                loo.append(dict(seed=seed,pattern=''.join(map(str,pat)),model=k,target=yy,predicted=int(pr.argmax()),correct=int(pr.argmax()==yy)))
    r=pd.DataFrame(rows); metrics=['accuracy','balanced_accuracy','macro_f1','brier','nll','ece']
    summary=r.groupby(['scenario','model'],sort=False)[metrics].agg(['mean','std']); summary.columns=['_'.join(i) for i in summary.columns]; summary=summary.reset_index()
    out=ROOT/'results'; out.mkdir(exist_ok=True); (ROOT/'figures').mkdir(exist_ok=True)
    for name,df in [('runs',r),('summary',summary),('pattern_audit',pd.DataFrame(audit)),('leave_pattern_out',pd.DataFrame(loo)),('negative_control',pd.DataFrame(neg)),('seed42_predictions',pd.DataFrame(pred_rows,columns=['seed','scenario','model','target','p_baseline','p_elevated','p_attention']))]: df.to_csv(out/f'{name}.csv',index=False,float_format='%.12g')
    x,y=article_data(42); pd.DataFrame(dict(eda_flag=x[:,0],ecg_flag=x[:,1],eeg_flag=x[:,2],synthetic_class=y)).to_csv(out/'article_seed42.csv',index=False)
    meta=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scikit_learn=sklearn.__version__,matplotlib=matplotlib.__version__,seeds=SEEDS,training_source_n=N,train_n=480,holdout_n=120,test_n=TEST_N,scenarios={s:[p.tolist(),rho,f] for s,(p,rho,f) in SCENARIOS.items()},class_mapping=dict(enumerate(NAMES)),platform=platform.platform())
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    plot(summary,pd.DataFrame(loo),pd.DataFrame(pred_rows,columns=['seed','scenario','model','target','p_baseline','p_elevated','p_attention']))
    print(summary[['scenario','model','accuracy_mean','brier_mean','ece_mean']].to_string(index=False)); print('LOPO',pd.DataFrame(loo).groupby('model').correct.mean()); print('negative',pd.DataFrame(neg).groupby('model').accuracy.mean()); print('runs',len(r))
def plot(s,loo,pred):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
    fig,ax=plt.subplots(figsize=(7.2,3.8)); order=['Clean','Flip 5%','Flip 15%','Flip 30%'];
    for k in MODELS:
        z=s[s.model==k].set_index('scenario').loc[order]; ax.plot([0,5,15,30],z.accuracy_mean*100,marker='o',label=k,linestyle='--' if k in ['Oracle','Fixed rule'] else '-')
    ax.set(xlabel='Independent bit-flip probability (%)',ylabel='Mean accuracy (%)',ylim=(25,103),xticks=[0,5,15,30]); ax.grid(alpha=.2); ax.legend(ncol=2,fontsize=8,loc='lower left'); fig.tight_layout(); fig.savefig(ROOT/'figures'/'noise_accuracy.png'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.2,3.5)); z=s[s.scenario=='Combined'].set_index('model').loc[MODELS]; ax.bar(np.arange(len(z)),z.brier_mean,yerr=z.brier_std,capsize=3); ax.set_xticks(range(len(z)),z.index,rotation=24,ha='right'); ax.set_ylabel('Multiclass Brier score (lower is better)'); ax.grid(axis='y',alpha=.2); fig.tight_layout(); fig.savefig(ROOT/'figures'/'combined_brier.png'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.2,3.2)); z=loo.groupby(['model','pattern']).correct.mean().unstack().loc[MODELS[:5]]; im=ax.imshow(z,vmin=0,vmax=1,cmap='viridis',aspect='auto'); ax.set_xticks(range(8),z.columns); ax.set_yticks(range(len(z)),z.index); ax.set_xlabel('Held-out binary combination');
    for i in range(len(z)):
        for j in range(8): ax.text(j,i,f'{z.iloc[i,j]:.2f}',ha='center',va='center',color='white' if z.iloc[i,j]<.6 else 'black',fontsize=8)
    fig.colorbar(im,ax=ax,label='Correct fraction across seeds'); fig.tight_layout(); fig.savefig(ROOT/'figures'/'pattern_holdout.png'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(5.8,3.8)); ax.plot([0,1],[0,1],'k--',label='Perfect calibration');
    for k in ['GaussianNB','BernoulliNB','Logistic','Oracle']:
        z=pred[(pred.scenario=='Combined')&(pred.model==k)]; p=z[['p_baseline','p_elevated','p_attention']].to_numpy(); c=p.max(1); ok=p.argmax(1)==z.target.to_numpy(); b=np.minimum((c*10).astype(int),9); xx=[]; yy=[]
        for i in range(10):
            if (b==i).any(): xx.append(c[b==i].mean()); yy.append(ok[b==i].mean())
        ax.plot(xx,yy,marker='o',label=k)
    ax.set(xlabel='Mean confidence in bin',ylabel='Observed accuracy in bin',xlim=(0,1.02),ylim=(0,1.02)); ax.legend(fontsize=8); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(ROOT/'figures'/'reliability_seed42.png'); plt.close(fig)
if __name__=='__main__': run()
