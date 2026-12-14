"""EXP3RT on our splits, step 1: teacher annotations with an open LLM served by vLLM.

Usage: python exp3rt_teacher.py <Name> {preference,profile,rationale,all} [--model Qwen/Qwen2.5-32B-Instruct]

EXP3RT distils a teacher LLM (gpt-3.5-turbo-1106 in the paper, temperature 0.1) that (1) extracts [Like] /
[Dislike] preferences from each review, (2) summarizes them into user and item profiles and (3) writes, for each
training example, a step-by-step rationale given the true rating. OpenAI models cannot be used here, so the
teacher is an open instruction model run locally; the prompts are EXP3RT's own (external/EXP3RT/data_gen/prompt).
Outputs (resumable, one JSON line per record) in exp3rt/<Name>/: prefs.jsonl, profiles_text.jsonl,
rationales.jsonl.
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = os.path.join(HERE, "..", "external", "EXP3RT", "data_gen", "prompt")
NONE = "[Like]\n- None.\n\n[Dislike]\n- None."


def prompt(name):
    text = open(os.path.join(PROMPTS, name)).read()
    return text.replace(' # "6" in case of imdb', "")  # comment for the IMDB rating scale


def done(path, key):
    if not os.path.exists(path):
        return {}
    return {str(json.loads(l)[key]): json.loads(l) for l in open(path)}


def run(llm, sp, jobs, path, key, chunk=20000):
    """jobs: list of (key, record, prompt text); skips keys already in path; appends results."""
    have = done(path, key)
    jobs = [j for j in jobs if str(j[0]) not in have]
    print(f"{os.path.basename(path)}: {len(have)} done, {len(jobs)} to generate", flush=True)
    for s in range(0, len(jobs), chunk):
        part = jobs[s:s + chunk]
        outs = llm.chat([[{"role": "user", "content": p}] for _, _, p in part], sp, use_tqdm=True)
        with open(path, "a") as f:
            for (_, rec, _), o in zip(part, outs):
                rec["output"] = o.outputs[0].text.strip()
                f.write(json.dumps(rec) + "\n")
        print(f"  {min(s + chunk, len(jobs))}/{len(jobs)}", flush=True)
    return done(path, key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("task", choices=["preference", "profile", "rationale", "all"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N records of each task")
    args = ap.parse_args()
    from vllm import LLM, SamplingParams
    import pandas as pd
    d = os.path.join(HERE, "exp3rt", args.name)
    llm = LLM(model=args.model, max_model_len=8192, gpu_memory_utilization=0.92, seed=0)
    lim = (lambda x: x[:args.limit]) if args.limit else (lambda x: x)
    tasks = ["preference", "profile", "rationale"] if args.task == "all" else [args.task]

    if "preference" in tasks:
        p = prompt("preference_extraction.txt")
        recs = lim([json.loads(l) for l in open(os.path.join(d, "reviews.jsonl"))])
        jobs = [(r["idx"], {"idx": r["idx"]}, p.format(review=r["review"])) for r in recs if r["review"]]
        run(llm, SamplingParams(temperature=0.1, max_tokens=200, seed=0), jobs, os.path.join(d, "prefs.jsonl"), "idx")

    if "profile" in tasks:
        prefs = {int(k): v["output"] for k, v in done(os.path.join(d, "prefs.jsonl"), "idx").items()}
        # MovieLens (no reviews): exp3rt_prep.py writes rating-derived preferences, with a separate item-side file
        item_path = os.path.join(d, "prefs_item.jsonl")
        side = {"user": prefs, "item": ({int(k): v["output"] for k, v in done(item_path, "idx").items()}
                                        if os.path.exists(item_path) else prefs)}
        prof = json.load(open(os.path.join(d, "profiles.json")))
        jobs = []
        for kind, fname in (("user", "user_profile.txt"), ("item", "item_profile.txt")):
            p = prompt(fname)
            for key, v in lim(sorted(prof[kind].items())):
                ps = [side[kind][i] for i in v["idx"] if i in side[kind]]
                if ps:
                    jobs.append((f"{kind}:{key}", {"key": f"{kind}:{key}"}, p.format(preferences="\n---\n".join(ps) + "\n---")))
        run(llm, SamplingParams(temperature=0.1, max_tokens=300, seed=0), jobs, os.path.join(d, "profiles_text.jsonl"), "key")

    if "rationale" in tasks:
        p = prompt("rationale.txt")
        t = pd.read_parquet(os.path.join(d, "targets.parquet"))
        t = t[t["split"].isin(["train", "val"])]
        prof = json.load(open(os.path.join(d, "profiles.json")))
        ptext = {k: v["output"] for k, v in done(os.path.join(d, "profiles_text.jsonl"), "key").items()}
        items = json.load(open(os.path.join(d, "items.json")))
        persona = lambda kind, key: (ptext.get(f"{kind}:{key}", NONE) + "\n\n[Average Rating]\n"
                                     + (f"{prof[kind][str(key)]['mean']:.1f}" if prof[kind][str(key)]["mean"] is not None else "unknown"))
        jobs = [(int(r.idx), {"idx": int(r.idx)},
                 p.replace("{user rating}", str(int(r.label))).replace("{user profile}", persona("user", r.user))
                  .replace("{item description}", items[str(r.item)]).replace("{item profile}", persona("item", r.item)))
                for r in lim(list(t.itertuples()))]
        run(llm, SamplingParams(temperature=0.1, max_tokens=300, seed=0), jobs, os.path.join(d, "rationales.jsonl"), "idx")


if __name__ == "__main__":
    main()
