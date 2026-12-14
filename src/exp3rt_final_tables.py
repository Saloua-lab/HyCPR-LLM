"""Final EXP3RT tables: EXP3RT (all runs) vs CPR-LLM and HyCPR-LLM (Mistral) on Yelp-H, MovieLens-1M, Amazon-Books,
with paired bootstrap tests (MAE on the median read-out, RMSE/AUC on the expected rating). Run from the scripts folder."""
import json,os,sys,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); os.chdir(HERE)
from holm import test
from hybrid_mae import median
from sklearn.metrics import roc_auc_score
rm=lambda p,t: np.sqrt(np.mean((p-t)**2)); ma=lambda p,t: np.mean(abs(p-t))
for ds,runs in [('YELP-H',['']),('MovieLens-H',['','_S2','_MS24']),('AmazonBooks-H',[''])]:
    base=ds.split('-')[0]
    H=json.load(open(f'probs/hybrid/mistral_hycpr_{ds}.json')); Hm=json.load(open(f'probs/hybrid_mae/mistral_hycpr_{ds}.json'))
    L=json.load(open(f'probs/mistral_{"full_" if base!="YELP" else ""}{ds}.json'))
    t=np.array(H['truth'],float); hy=np.array(H['expected']); hym=np.array(Hm['expected'])
    le=np.array(L['expected']); lm=median(L['probs'])
    auc=lambda p: roc_auc_score(t>=3,p) if base!='YELP' else float('nan')
    print(f'== {ds}  HyCPR {rm(hy,t):.4f} {ma(hym,t):.4f} {auc(hy):.4f} | CPR-LLM {rm(le,t):.4f} {ma(lm,t):.4f} {auc(le):.4f}')
    for r in runs:
        name=ds.replace('-H','')+r+'-H' if r else ds
        E=json.load(open(f'probs/exp3rt_{name}.json')); P=E['predictions']
        tt=np.array([p['truth'] for p in P],float); assert np.array_equal(tt,t)
        e=np.array([p['expected'] for p in P],float); md=median([p['probs'] for p in P]); am=np.array([p['argmax'] for p in P],float)
        print(f'  EXP3RT{r or ""} ep{E["epoch"]}: RMSE exp {rm(e,t):.4f} arg {rm(am,t):.4f} | MAE med {ma(md,t):.4f} arg {ma(am,t):.4f} exp {ma(e,t):.4f} | AUC exp {auc(e):.4f} arg {auc(am):.4f}')
        for m,a,b in [('rmse',hy,e),('mae',hym,md)]+([('auc',hy,e)] if base!='YELP' else []):
            x=test(a,b,t,m); print(f'     HyCPR-EXP3RT {m}: {x["diff"]:+.4f} [{x["ci"][0]:+.3f},{x["ci"][1]:+.3f}] p={x["p"]:.4f}')
