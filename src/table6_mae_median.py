"""MAE columns of the MovieLens / Amazon-Books "our split" block (Table 8) with the median read-out (option A).
Methods with a predictive distribution over 1..5 (CPR-LLM, LLaRA, A-LLMRec, EXP3RT) are scored on its median;
HyCPR-LLM on probs/hybrid_mae (read-out, CF model and w chosen on validation MAE); point predictors unchanged.
Bold = best of the block, underlined = not significantly different from it (paired bootstrap 95%, 10,000 reps).
Usage: python table6_mae_median.py  -> prints "label & ML-MAE & AB-MAE" lines and writes results/table6_mae_median.json"""
import json
import numpy as np
from hybrid_mae import median

LLMS = [("mistral", "Mistral-7B"), ("eurollm", "EuroLLM-9B"), ("llama", "Llama-2-7B"), ("deepseek", "DeepSeek-7B")]
BASE = ["GAR", "IAR", "UAR", "UAR-hist", "BiasedMF-50k", "BiasedMF", "MLP", "NFM", "DeepFM", "AutoInt"]
out, cells = {}, {}
for name in ("MovieLens", "AmazonBooks"):
    b = json.load(open(f"results/large_baselines_{name}.json"))
    t = np.array(b["truth"], float)
    P = {m: np.array(b["models"][m], float) for m in BASE}
    for m, _ in LLMS:
        L = json.load(open(f"probs/{m}_full_{name}-H.json"))
        H = json.load(open(f"probs/hybrid_mae/{m}_hycpr_{name}-H.json"))
        assert np.array_equal(np.array(L["truth"], float), t) and np.array_equal(np.array(H["truth"], float), t)
        P[f"LLM_{m}"], P[f"HY_{m}"] = median(L["probs"]), np.array(H["expected"], float)
    for k, f in (("LLaRA", "llara_lr0.0002_mistral"), ("A-LLMRec", "allmrec_mistral")):
        d = json.load(open(f"probs/{f}_{name}-H.json"))
        assert np.array_equal(np.array(d["truth"], float), t)
        P[k] = median(d["probs"])
    E = json.load(open(f"probs/exp3rt_{name}-H.json"))["predictions"]
    assert np.array_equal(np.array([p["truth"] for p in E], float), t)
    P["EXP3RT"] = median([p["probs"] for p in E])
    mae = {m: float(np.abs(p - t).mean()) for m, p in P.items()}
    best = min(mae, key=mae.get)
    idx = np.random.default_rng(0).integers(0, len(t), (10000, len(t)))
    eb = np.abs(P[best] - t)[idx].mean(1)
    out[name] = {"best": best, "mae": mae, "same_as_best": []}
    for m in P:
        if m == best:
            cells[(name, m)] = "\\best{%.4f}" % mae[m]; continue
        lo, hi = np.percentile(np.abs(P[m] - t)[idx].mean(1) - eb, [2.5, 97.5])
        same = lo <= 0 <= hi
        if same: out[name]["same_as_best"].append(m)
        cells[(name, m)] = ("\\underline{%.4f}" if same else "%.4f") % mae[m]
json.dump(out, open("results/table6_mae_median.json", "w"), indent=1)
for m in list(P):
    print(f"{m:14s} & {cells[('MovieLens', m)]} & {cells[('AmazonBooks', m)]}")
