"""EXP3RT on our splits, step 3: inference, epoch selection on validation, test predictions.

Usage: python exp3rt_infer.py <Name> [--base mistralai/Mistral-7B-Instruct-v0.2] [--epochs 1 2 3]

Inference of external/EXP3RT/test.py: greedy generation (512 new tokens) of "Reasoning: ... Predicted User
Rating: r"; then the prompt, the extracted reasoning and "Predicted User Rating:" are scored once more, the
top-20 log-probabilities of the next token are restricted to the digits 1-5 and renormalized, and the
prediction is the expected rating (EXP3RT also reports the most probable digit). As in EXP3RT the adapter of
the epoch with the lowest validation RMSE is kept; here the validation set is our fusion validation set
(2,000 targets of the last 5% of the training period). Every target receives a prediction: if no digit is among
the top-20 tokens, the rating parsed from the generated text is used, otherwise the user's mean pool rating
(counted in `fallback`).

Writes probs/exp3rt_<Name>-H{,_val}.json in the format of evaluate_probs.py (truth, probs, expected, argmax)
plus the generated texts, and exp3rt/<Name>/select.json.
"""
import argparse
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp3rt_common as ec


def predict(llm, lora, recs, name, tok):
    from vllm import SamplingParams
    prompts = [tok.apply_chat_template(ec.messages(name, r), tokenize=False, add_generation_prompt=True) for r in recs]
    gen = llm.generate(prompts, SamplingParams(max_tokens=512, temperature=0.0, seed=42), lora_request=lora)
    texts = [g.outputs[0].text for g in gen]
    reason = []
    for t in texts:
        try:
            reason.append(t.split("Predicted User Rating: ")[0].strip().split("Reasoning: ")[1].strip())
        except IndexError:
            reason.append("No reasoning provided.")
    # trailing space: Mistral tokenizes " 5" as "▁"+"5", so the prompt must end with "▁" for the next token to be the digit
    second = [p + f" Reasoning: {r}\nPredicted User Rating: " for p, r in zip(prompts, reason)]
    lp = llm.generate(second, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20, seed=42), lora_request=lora)
    out = []
    for r, t, g in zip(recs, texts, lp):
        digits = {}
        for tid, l in g.outputs[0].logprobs[0].items():
            s = (l.decoded_token or "").strip()
            if s in {"1", "2", "3", "4", "5"} and s not in digits:
                digits[s] = l.logprob
        parsed = re.search(r"Predicted User Rating:\s*([1-5])", t)
        if digits:
            m = max(digits.values())
            z = sum(math.exp(v - m) for v in digits.values())
            probs = [math.exp(digits[k] - m) / z if k in digits else 0.0 for k in "12345"]
            exp = sum((k + 1) * p for k, p in enumerate(probs))
            fb = None
        else:
            probs, exp = None, float(parsed.group(1)) if parsed else None
            fb = "parsed" if parsed else "user_mean"
        out.append(dict(idx=r["idx"], truth=r["score"], probs=probs, expected=exp,
                        argmax=(1 + max(range(5), key=lambda k: probs[k])) if probs else None,
                        parsed=int(parsed.group(1)) if parsed else None, fallback=fb, text=t))
    return out


def fill(out, recs):
    for o, r in zip(out, recs):
        if o["expected"] is None:
            m = re.search(r"\[User Average Rating\]\n([0-9.]+)", r["user_persona"])
            o["expected"] = float(m.group(1)) if m else 4.0
    return out


def metrics(out):
    e = [o["expected"] - o["truth"] for o in out]
    return dict(n=len(e), mae=sum(map(abs, e)) / len(e), rmse=math.sqrt(sum(x * x for x in e) / len(e)),
                fallback=sum(o["fallback"] is not None for o in out),
                parsed_ok=sum(o["parsed"] is not None for o in out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--base", default="mistralai/Mistral-7B-Instruct-v0.2")
    ap.add_argument("--epochs", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    from vllm import LLM
    from vllm.lora.request import LoRARequest
    d = os.path.join(HERE, "exp3rt", args.name)
    recs = ec.load(args.name)
    val = [r for r in recs if r["split"] == "val"][:args.limit]
    test = [r for r in recs if r["split"] == "test"][:args.limit]
    llm = LLM(model=args.base, enable_lora=True, max_lora_rank=128, max_model_len=4096, seed=42,
              gpu_memory_utilization=0.9)
    tok = llm.get_tokenizer()
    sel, vals = {}, {}
    for ep in args.epochs:
        path = os.path.join(d, "student", f"epoch{ep}")
        if not os.path.exists(path):
            print(f"missing {path}", flush=True)
            continue
        vals[ep] = fill(predict(llm, LoRARequest(f"e{ep}", ep, path), val, args.name, tok), val)
        sel[ep] = metrics(vals[ep])
        print(f"epoch {ep} validation: {sel[ep]}", flush=True)
    best = min(sel, key=lambda k: sel[k]["rmse"])
    lora = LoRARequest(f"e{best}", best, os.path.join(d, "student", f"epoch{best}"))
    res_val = vals[best]
    res_test = fill(predict(llm, lora, test, args.name, tok), test)
    print(f"selected epoch {best}; test: {metrics(res_test)}", flush=True)
    suffix = "_smoke" if args.limit else ""
    for split, res in (("_val", res_val), ("", res_test)):
        json.dump({"method": "EXP3RT (adapted)", "base": args.base, "epoch": best, "metrics": metrics(res),
                   "predictions": res},
                  open(os.path.join(HERE, "probs", f"exp3rt_{args.name}-H{split}{suffix}.json"), "w"))
    json.dump({"validation": sel, "selected": best, "test": metrics(res_test)},
              open(os.path.join(d, f"select{suffix}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
