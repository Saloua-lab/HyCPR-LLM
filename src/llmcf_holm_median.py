"""LLaRA and A-LLMRec (Mistral-7B, -H) vs HyCPR-LLM and CPR-LLM on MovieLens-1M and Amazon-Books, with the MAE of all
methods read on the median of the rating distribution (HyCPR-LLM: probs/hybrid_mae); RMSE and AUC on the expected
rating. Holm over the 12 comparisons with HyCPR-LLM. Usage: python llmcf_holm_median.py
-> results/llmcf_holm_median.json"""
import json
import numpy as np
from holm import holm, test
from hybrid_mae import median

fam, cpr = [], []
for name in ("MovieLens", "AmazonBooks"):
    L = json.load(open(f"probs/mistral_full_{name}-H.json"))
    t = np.array(L["truth"], float)
    H = np.array(json.load(open(f"probs/hybrid/mistral_hycpr_{name}-H.json"))["expected"], float)
    Hm = np.array(json.load(open(f"probs/hybrid_mae/mistral_hycpr_{name}-H.json"))["expected"], float)
    ref = {"HyCPR-LLM": {"mae": Hm, "rmse": H, "auc": H},
           "CPR-LLM": {"mae": median(L["probs"]), "rmse": np.array(L["expected"], float), "auc": np.array(L["expected"], float)}}
    for meth, tag in (("LLaRA", "llara_lr0.0002"), ("A-LLMRec", "allmrec")):
        X = json.load(open(f"probs/{tag}_mistral_{name}-H.json"))
        assert np.array_equal(t, np.array(X["truth"], float))
        own = {"mae": median(X["probs"]), "rmse": np.array(X["expected"], float), "auc": np.array(X["expected"], float)}
        for m in ("rmse", "mae", "auc"):
            fam.append({"col": name, "method": meth, "metric": m, "vs": "HyCPR-LLM", **test(own[m], ref["HyCPR-LLM"][m], t, m)})
            cpr.append({"col": name, "method": meth, "metric": m, "vs": "CPR-LLM", **test(own[m], ref["CPR-LLM"][m], t, m)})
holm(fam)
json.dump({"vs_hycpr_holm": fam, "vs_cpr": cpr}, open("results/llmcf_holm_median.json", "w"), indent=1)
for x in fam + cpr:
    print(x["col"], x["method"], x["metric"], "vs", x["vs"], f"{x['diff']:+.4f} [{x['ci'][0]:+.3f},{x['ci'][1]:+.3f}] p={x['p']:.4f}",
          f"holm={x['p_holm']:.4f} {x['sig_holm']}" if "p_holm" in x else "")
