"""Second training run (seed 1) of all four LLMs on MovieLens-1M and Amazon-Books (2026-12-14).

For each LLM and run (first run: probs/<llm>_full_<Name>-H; second run: probs/<llm>_seed1_full_<Name>-H), computes
CPR-LLM (RMSE/AUC on the expected rating, MAE on the median) and HyCPR-LLM with exactly the procedures of the paper:
RMSE/AUC fusion chosen on validation RMSE (large_baselines.hybrid), MAE fusion with read-out chosen on validation MAE
(hybrid_mae.choose). Paired bootstrap (holm.test) against the best baseline of our split per metric, against the
LLM alone, and second run minus first run. Standalone so that results/table6_hybrid.json is not touched.
Writes results/seeds_large_all.json. Usage: python seeds_large_all.py
"""
import json, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(HERE)
from large_baselines import llm_path
from hybrid_mae import median, choose, mae
from holm import test

W = np.round(np.arange(0, 1.0001, 0.05), 2)
LLMS = ["mistral", "eurollm", "llama", "deepseek"]
BEST = {"MovieLens": {"rmse": "BiasedMF", "mae": "BiasedMF", "auc": "BiasedMF"},
        "AmazonBooks": {"rmse": "MLP", "mae": "MLP", "auc": "DeepFM"}}
rm = lambda p, y: float(np.sqrt(np.mean((p - y) ** 2)))

def run(name, lm, b):
    t, tv = np.array(b["truth"], float), np.array(b["val_truth"], float)
    L, Lv = json.load(open(llm_path(name, "H", m=lm))), json.load(open(llm_path(name, "H", True, lm)))
    assert np.array_equal(np.array(L["truth"], float), t) and np.array_equal(np.array(Lv["truth"], float), tv)
    e, ev = np.array(L["expected"], float), np.array(Lv["expected"], float)
    best = None
    for m in b["models"]:
        bv, bt = np.array(b["val_models"][m], float), np.array(b["models"][m], float)
        w = min(W, key=lambda w: rm(w * ev + (1 - w) * bv, tv))
        v = rm(w * ev + (1 - w) * bv, tv)
        if best is None or v < best[0]:
            best = (v, m, float(w), w * e + (1 - w) * bt)
    pool_v = {m: np.array(x, float) for m, x in b["val_models"].items()}
    rec = {}
    for r, (lt, lv) in {"median": (median(L["probs"]), median(Lv["probs"])), "expected": (e, ev)}.items():
        vm, m, w = choose(lv, pool_v, tv)
        rec[r] = (vm, m, w, w * lt + (1 - w) * np.array(b["models"][m], float))
    r = "median" if rec["median"][0] < rec["expected"][0] - 1e-12 else "expected"
    return t, {"llm": {"rmse": e, "auc": e, "mae": median(L["probs"])},
               "hycpr": {"rmse": best[3], "auc": best[3], "mae": rec[r][3]},
               "choice": {"rmse": [best[1], best[2]], "mae": [r, rec[r][1], rec[r][2]]}}

def score(p, t, k):
    return rm(p, t) if k == "rmse" else mae(p, t) if k == "mae" else float(roc_auc_score(t >= 3, p))

out = {}
for name in ("MovieLens", "AmazonBooks"):
    b = json.load(open(f"results/large_baselines_{name}.json"))
    for lm in LLMS:
        runs = {}
        for tag, m in (("run1", lm), ("run2", f"{lm}_seed1")):
            t, runs[tag] = run(name, m, b)
        res = {}
        for tag, R in runs.items():
            res[tag] = {"llm": {k: score(R["llm"][k], t, k) for k in ("rmse", "mae", "auc")},
                        "hycpr": {k: score(R["hycpr"][k], t, k) for k in ("rmse", "mae", "auc")},
                        "choice": R["choice"],
                        "vs_best": {k: test(R["hycpr"][k], np.array(b["models"][BEST[name][k]], float), t, k) for k in ("rmse", "mae", "auc")},
                        "vs_llm": {k: test(R["hycpr"][k], R["llm"][k], t, k) for k in ("rmse", "auc")}}
        res["run2_minus_run1"] = {w: {k: test(runs["run2"][w][k], runs["run1"][w][k], t, k) for k in ("rmse", "mae", "auc")} for w in ("llm", "hycpr")}
        out[f"{name}/{lm}"] = res
        f = lambda d: " / ".join(f"{d[k]:.4f}" for k in ("rmse", "mae", "auc"))
        s = lambda d: "".join("*" if d[k]["ci"][0] > 0 or d[k]["ci"][1] < 0 else "." for k in ("rmse", "mae", "auc"))
        for tag in ("run1", "run2"):
            x = res[tag]
            print(f"{name:11s} {lm:8s} {tag}  LLM {f(x['llm'])}  HyCPR {f(x['hycpr'])}  vsBest[{s(x['vs_best'])}] "
                  f"vsLLM rmse {x['vs_llm']['rmse']['diff']:+.4f} auc {x['vs_llm']['auc']['diff']:+.4f}  {x['choice']}")
        d = res["run2_minus_run1"]["hycpr"]
        print(f"{'':20s} run2-run1 HyCPR: " + ", ".join(f"{k} {d[k]['diff']:+.4f} [{d[k]['ci'][0]:+.3f},{d[k]['ci'][1]:+.3f}]" for k in d))
json.dump(out, open("results/seeds_large_all.json", "w"), indent=1)
