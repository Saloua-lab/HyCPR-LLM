"""EXP3RT (exp3rt_*.py) against HyCPR-LLM / CPR-LLM on Yelp-H, MovieLens-1M and Amazon-Books (2026-12-12).

For every dataset whose probs/exp3rt_<Name>-H{,_val}.json exist (same 2,000 test and 2,000 validation targets, same
order as the Mistral, HyCPR and large_baselines files; checked below):
  1. read-outs of EXP3RT: rating parsed from the generated text, most probable digit (argmax, EXP3RT's
     max_prob_rating) and expected rating (EXP3RT's expected_rating; the read-out of every LLM of our tables);
     external/EXP3RT/test_result_inspect.py reports both max_prob_rating and expected_rating;
  2. paired bootstrap (holm.test; 10,000 replicates, 2,000 for AUC) of HyCPR-LLM and CPR-LLM (Mistral) minus EXP3RT;
  3. EXP3RT + classical model, w * EXP3RT + (1 - w) * baseline, with the baseline of the pool of
     results/large_baselines_<Name>.json and w in {0, 0.05, ..., 1} chosen on validation RMSE, exactly as
     large_baselines.hybrid() chooses the fusion of HyCPR-LLM; compared with EXP3RT alone and with HyCPR-LLM;
  4. conformal intervals (cp_hybrid.intervals: split CP 30% calibration x 1,000 splits, sliding window 100) for
     EXP3RT, EXP3RT + CF and HyCPR-LLM;
  5. cost per prediction: generated tokens of the reasoning (Mistral tokenizer) and wall-clock time of the steps
     from the logs (teacher, training, inference).
AUC: ratings >= 3 positive, prediction as score (Table 8). Nothing is chosen on the test set.

Usage: python exp3rt_compare.py → results/exp3rt_compare.{json,md}
"""
import json
import os
import re
import sys
from datetime import datetime

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
from holm import test  # noqa: E402
from cp_hybrid import intervals  # noqa: E402

LLM = {"YELP": "mistral_YELP-H", "MovieLens": "mistral_full_MovieLens-H", "AmazonBooks": "mistral_full_AmazonBooks-H"}
W = np.round(np.arange(0, 1.0001, 0.05), 2)


def metrics(p, t):
    return {"rmse": float(np.sqrt(np.mean((p - t) ** 2))), "mae": float(np.mean(np.abs(p - t))),
            "auc": float(roc_auc_score(t >= 3, p))}


def fuse(e, ev, b, t, tv):
    """large_baselines.hybrid() with EXP3RT in place of CPR-LLM."""
    rm = lambda p, y: float(np.sqrt(np.mean((p - y) ** 2)))
    cands = {}
    for m in b["models"]:
        bv, bt = np.array(b["val_models"][m], float), np.array(b["models"][m], float)
        w = min(W, key=lambda w: rm(w * ev + (1 - w) * bv, tv))
        cands[m] = dict(w=float(w), val_rmse=rm(w * ev + (1 - w) * bv, tv), test=w * e + (1 - w) * bt)
    m = min(cands, key=lambda m: cands[m]["val_rmse"])
    return m, cands[m]["w"], cands[m]["test"]


def log_times(name):
    """Wall-clock hours of the EXP3RT steps from the run logs ('[date] <Name>: step' lines)."""
    ev = []
    for f in sorted(os.listdir("logs")):
        if f.startswith("exp3rt_run"):
            for line in open(os.path.join("logs", f), errors="ignore"):
                m = re.match(r"\[(\S+ \S+)\] (\S+): (\w+)", line)
                if m and m.group(2) == name:
                    ev.append((datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"), m.group(3)))
    ev.sort()
    out = {}
    for (t0, s), (t1, _) in zip(ev, ev[1:]):
        out.setdefault(s, []).append(round((t1 - t0).total_seconds() / 3600, 2))
    return out  # several entries per step when a step was restarted (job cuts, the space-token fix)


def main():
    from tokenization import load_tokenizer
    tok = load_tokenizer("mistralai/Mistral-7B-Instruct-v0.2")
    out, md = {}, ["# EXP3RT vs HyCPR-LLM (Mistral)", ""]
    for name, llm in LLM.items():
        fe, fv = f"probs/exp3rt_{name}-H.json", f"probs/exp3rt_{name}-H_val.json"
        if not (os.path.exists(fe) and os.path.exists(fv)):
            md += [f"## {name}: no EXP3RT predictions yet", ""]
            continue
        E, Ev = json.load(open(fe)), json.load(open(fv))
        L, H = json.load(open(f"probs/{llm}.json")), json.load(open(f"probs/hybrid/mistral_hycpr_{name}-H.json"))
        b = json.load(open(f"results/large_baselines_{name}.json"))
        t, tv = np.array(b["truth"], float), np.array(b["val_truth"], float)
        P, Pv = E["predictions"], Ev["predictions"]
        assert [p["truth"] for p in P] == list(L["truth"]) == list(H["truth"]) == b["truth"]
        assert [p["truth"] for p in Pv] == b["val_truth"]
        e, ev = np.array([p["expected"] for p in P]), np.array([p["expected"] for p in Pv])
        parsed = [p["parsed"] for p in P]
        n_parsed = sum(x is not None for x in parsed)
        # generated digit; for the few texts without a digit, the expected rating
        gen = np.array([x if x is not None else p["expected"] for x, p in zip(parsed, P)], float)
        hy, ll = np.array(H["expected"], float), np.array(L["expected"], float)
        am = np.array([p["argmax"] for p in P], float)  # max_prob_rating of external/EXP3RT/test_result_inspect.py
        la = np.array(L["argmax"], float)  # same read-out for CPR-LLM: like-for-like comparison with EXP3RT argmax
        fb, fw, fz = fuse(e, ev, b, t, tv)
        rec = {"epoch": E["epoch"], "n_parsed": n_parsed,
               "readout": {"generated text": metrics(gen, t), "argmax (max_prob_rating)": metrics(am, t),
                           "expected (ours)": metrics(e, t)},
               "models": {f"EXP3RT + {fb} (w={fw:.2f})": metrics(fz, t),
                          "CPR-LLM (Mistral)": metrics(ll, t), "CPR-LLM (Mistral), argmax": metrics(la, t),
                          "constant 5 (reference for MAE)": {"rmse": float(np.sqrt(np.mean((5 - t) ** 2))), "mae": float(np.mean(np.abs(5 - t))), "auc": 0.5}, f"HyCPR-LLM (Mistral, {H['baseline']}, w={H['w']:.2f})": metrics(hy, t)},
               "fusion": {"baseline": fb, "w": fw}, "tests": {}, "cp": {}}
        for ref_name, ref in (("HyCPR-LLM - EXP3RT", hy), ("CPR-LLM - EXP3RT", ll), ("EXP3RT+CF - EXP3RT", fz),
                              ("HyCPR-LLM - EXP3RT+CF", (hy, fz)), ("HyCPR-LLM - EXP3RT argmax", (hy, am)),
                              ("CPR-LLM - EXP3RT argmax", (ll, am)), ("CPR-LLM argmax - EXP3RT argmax", (la, am))):
            a, c = (ref if isinstance(ref, tuple) else (ref, e))
            rec["tests"][ref_name] = {m: test(a, c, t, m) for m in ("rmse", "mae", "auc")}
        for k, p in (("EXP3RT", e), ("EXP3RT + CF", fz), ("HyCPR-LLM", hy)):
            rec["cp"][k] = intervals(list(t), list(p))
        ntok = [len(tok(p["text"], add_special_tokens=False)["input_ids"]) for p in P]
        rec["cost"] = {"generated_tokens_mean": float(np.mean(ntok)), "generated_tokens_median": float(np.median(ntok)),
                       "hours_per_step": log_times(name)}
        out[name] = rec

        md += [f"## {name} (EXP3RT epoch {E['epoch']}, digit parsed from {n_parsed}/2000 generated texts)", "",
               "| Model | RMSE | MAE | AUC |", "|---|---|---|---|"]
        for k, v in {**{f"EXP3RT, {r}": m for r, m in rec["readout"].items()}, **rec["models"]}.items():
            md.append(f"| {k} | {v['rmse']:.4f} | {v['mae']:.4f} | {v['auc']:.4f} |")
        md += ["", "| Paired difference | RMSE [95%] | MAE [95%] | AUC [95%] |", "|---|---|---|---|"]
        for k, v in rec["tests"].items():
            md.append(f"| {k} | " + " | ".join(f"{v[m]['diff']:+.4f} [{v[m]['ci'][0]:+.3f}, {v[m]['ci'][1]:+.3f}] p={v[m]['p']:.3g}"
                                               for m in ("rmse", "mae", "auc")) + " |")
        md += ["", "| Conformal (split CP) | width / coverage at 90% | 95% | 99% |", "|---|---|---|---|"]
        for k, v in rec["cp"].items():
            md.append(f"| {k} | " + " | ".join(f"{v[s]['split_width']:.2f} / {v[s]['split_cov']:.1f}" for s in ("0.1", "0.05", "0.01")) + " |")
        c = rec["cost"]
        md += ["", f"Cost: {c['generated_tokens_mean']:.0f} generated tokens per prediction on average (median "
               f"{c['generated_tokens_median']:.0f}); hours per step from the logs: {c['hours_per_step']}", ""]
    json.dump(out, open("results/exp3rt_compare.json", "w"), indent=1)
    open("results/exp3rt_compare.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
