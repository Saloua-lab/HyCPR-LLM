"""Holm family HyCPR-LLM (Mistral) vs EXP3RT, 8 tests (Yelp-H MAE/RMSE; MovieLens-1M, Amazon-Books MAE/RMSE/AUC),
with the MAE of both methods read on the median (HyCPR: probs/hybrid_mae, EXP3RT: median of its rating distribution);
RMSE and AUC on the expected rating. Also tests HyCPR (median MAE) against EXP3RT's argmax and expected read-outs.
Usage: python exp3rt_holm_median.py -> results/exp3rt_holm_median.json"""
import json
import numpy as np
from holm import holm, test
from hybrid_mae import median

fam, extra = [], []
for col, name in (("YELP", "YELP-H"), ("MovieLens", "MovieLens-H"), ("AmazonBooks", "AmazonBooks-H")):
    E = json.load(open(f"probs/exp3rt_{name}.json"))["predictions"]
    t = np.array([p["truth"] for p in E], float)
    H = json.load(open(f"probs/hybrid/mistral_hycpr_{name}.json"))
    Hm = json.load(open(f"probs/hybrid_mae/mistral_hycpr_{name}.json"))
    assert np.array_equal(np.array(H["truth"], float), t) and np.array_equal(np.array(Hm["truth"], float), t)
    hy, hym = np.array(H["expected"], float), np.array(Hm["expected"], float)
    e_exp, e_med = np.array([p["expected"] for p in E], float), median([p["probs"] for p in E])
    e_arg = np.array([p["argmax"] for p in E], float)
    for metric in ("mae", "rmse") + (("auc",) if col != "YELP" else ()):
        a, b = (hym, e_med) if metric == "mae" else (hy, e_exp)
        fam.append({"col": col, "metric": metric, **test(a, b, t, metric)})
    for r, b in (("expected", e_exp), ("argmax", e_arg), ("median", e_med)):
        extra.append({"col": col, "metric": "mae", "vs": f"EXP3RT {r}", **test(hym, b, t, "mae")})
holm(fam); holm(extra)
json.dump({"family": fam, "mae_all_readouts": extra}, open("results/exp3rt_holm_median.json", "w"), indent=1)
for x in fam + extra:
    print(x["col"], x["metric"], x.get("vs", ""), f"{x['diff']:+.4f} [{x['ci'][0]:+.3f},{x['ci'][1]:+.3f}] p={x['p']:.4f} holm={x['p_holm']:.4f}", x["sig_holm"])
