"""HyCPR-LLM for MAE (2026-12-13): median read-out of the LLM, fusion chosen on validation MAE.

The expected rating minimizes the expected squared error and the median of the predictive distribution the
expected absolute error, so the paper reports RMSE (and AUC) on the expected rating and MAE on the median.
For MAE, HyCPR-LLM is w * LLM + (1 - w) * CF, with the read-out of the LLM (median or expected rating), the CF
model of the pool and w in {0, 0.05, ..., 1} chosen on validation MAE (a pure-median protocol overfits the small
validation sets of the context-aware datasets, 2026-12-13); everything else is the procedure that built probs/hybrid/<llm>_hycpr_<setting>.json:
  - context-aware settings: hybrid.py <llm> --only v0 --tag hycpr --neural --refit (LLM of the fusion fine-tuned on
    90% of the training data, probs/variants/<llm>_v0_<s>_{validation,test}.json; CF models fitted on the same
    90% for validation, and the chosen one refitted on the whole training split for the test predictions);
  - Yelp, MovieLens-1M, Amazon-Books: large_baselines.hybrid() (pool and validation predictions of
    results/large_baselines_<Name>.json, LLM probs/<llm>[_full]_<Name>-<v>{,_val}.json).
Nothing is chosen on the test set. Writes probs/hybrid_mae/<llm>_hycpr_<setting>.json (field "expected" holds the
MAE-oriented prediction, so the table scripts can read it like probs/hybrid) and results/hybrid_mae.json.

Usage: python hybrid_mae.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
import hybrid as hb  # noqa: E402
from large_baselines import llm_path  # noqa: E402

LLMS = ["mistral", "eurollm", "llama", "deepseek"]
LARGE = [("YELP", "WH"), ("YELP", "H"), ("MovieLens", "H"), ("AmazonBooks", "H")]
OUT = "probs/hybrid_mae"
R = np.arange(1, 6)


def median(probs):
    """Smallest rating whose cumulative probability reaches 0.5 (probabilities renormalized over 1..5)."""
    p = np.asarray(probs, float)
    p = p / p.sum(1, keepdims=True)
    return R[(np.cumsum(p, 1) >= 0.5).argmax(1)].astype(float)


def mae(p, t):
    return float(np.mean(np.abs(p - t)))


def choose(lv, pool_val, tv):
    best = None
    for b, bv in pool_val.items():
        for w in hb.WEIGHTS:
            m = mae(w * lv + (1 - w) * bv, tv)
            if best is None or m < best[0] - 1e-12:
                best = (m, b, float(w))
    return best


def save(llm, s, t, rec, report):
    """Read-out (median or expected) chosen on validation MAE; ties go to the expected rating (the published one)."""
    r = "median" if rec["median"]["val_mae"] < rec["expected"]["val_mae"] - 1e-12 else "expected"
    pub = json.load(open(f"probs/hybrid/{llm}_hycpr_{s}.json"))
    assert np.array_equal(np.array(pub["truth"], float), t)
    report[f"{llm}/{s}"] = {"readout": r, "published_mae": mae(np.array(pub["expected"], float), t),
                            **{k: {kk: vv for kk, vv in v.items() if kk != "pred"} for k, v in rec.items()}}
    c = rec[r]
    json.dump({"truth": t.tolist(), "expected": c["pred"].tolist(), "readout": r, "baseline": c["baseline"], "w": c["w"]},
              open(f"{OUT}/{llm}_hycpr_{s}.json", "w"))


def main():
    os.makedirs(OUT, exist_ok=True)
    report = {}
    table = hb.collect()
    cache = {}
    for llm in LLMS:
        for s in hb.SETTINGS:  # context-aware settings
            ipath = f"data/variants/{llm}_{s}_interactions.parquet"
            if not os.path.exists(ipath):
                continue
            df = pd.read_parquet(ipath)
            key = s.replace("-WH", "").replace("-H", "").replace("Restaurant", "Tijuana")
            if key not in cache:
                cache[key] = hb.fit_baselines(df, key, neural=True)
            base = cache[key]
            tv = df[df.split == "validation"]["r"].to_numpy(float)
            tt = df[df.split == "test"]["r"].to_numpy(float)
            pv, pt = (json.load(open(f"probs/variants/{llm}_v0_{s}_{sp}.json")) for sp in ("validation", "test"))
            assert np.array_equal(np.array(pv["truth"], float), tv) and np.array_equal(np.array(pt["truth"], float), tt)
            col = table[s]
            assert np.array_equal(col["truth"], tt)
            reads = {"median": (median(pv["probs"]), median(pt["probs"])),
                     "expected": (np.array(pv["expected"], float), np.array(pt["expected"], float))}
            rec = {}
            for r, (lv, lt) in reads.items():
                vm, b, w = choose(lv, base["validation"], tv)
                test = w * lt + (1 - w) * col["models"][b]  # refit: CF model fitted on the whole training split
                rec[r] = {"baseline": b, "w": w, "val_mae": vm, "test_mae": mae(test, tt), "pred": test}
            save(llm, s, tt, rec, report)
        for name, v in LARGE:
            b_ = json.load(open(f"results/large_baselines_{name}.json"))
            t, tv = np.array(b_["truth"], float), np.array(b_["val_truth"], float)
            L, Lv = json.load(open(llm_path(name, v, m=llm))), json.load(open(llm_path(name, v, True, llm)))
            assert np.array_equal(np.array(L["truth"], float), t) and np.array_equal(np.array(Lv["truth"], float), tv)
            pool_v = {m: np.array(x, float) for m, x in b_["val_models"].items()}
            reads = {"median": (median(L["probs"]), median(Lv["probs"])),
                     "expected": (np.array(L["expected"], float), np.array(Lv["expected"], float))}
            rec = {}
            for r, (lt, lv) in reads.items():
                vm, b, w = choose(lv, pool_v, tv)
                test = w * lt + (1 - w) * np.array(b_["models"][b], float)
                rec[r] = {"baseline": b, "w": w, "val_mae": vm, "test_mae": mae(test, t), "pred": test}
            save(llm, f"{name}-{v}", t, rec, report)
    json.dump(report, open("results/hybrid_mae.json", "w"), indent=1)
    print(f"{'setting':26s} {'published':>9s} {'expected':>9s} {'median':>9s} {'chosen':>9s}  read-out (CF, w)")
    for k, r in report.items():
        print(f"{k:26s} {r['published_mae']:9.4f} {r['expected']['test_mae']:9.4f} {r['median']['test_mae']:9.4f} "
              f"{r[r['readout']]['test_mae']:9.4f}  {r['readout']} ({r[r['readout']]['baseline']}, {r[r['readout']]['w']:.2f})")


if __name__ == "__main__":
    main()
