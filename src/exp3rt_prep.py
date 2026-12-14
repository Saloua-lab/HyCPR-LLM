"""EXP3RT (Kim et al., SIGIR 2025) on our Yelp and Amazon-Books splits, step 0: data.

Usage: python exp3rt_prep.py {yelp,amazon,movielens} [--k 20]

Rebuilds exactly the interactions of the CPR-LLM / HyCPR-LLM prompts (prepare_large.py through
large_baselines.rebuild, same seeds): the 50,000 training targets, the 2,000 validation targets of the fusion
(large_baselines.validation_set) and the 2,000 test targets. EXP3RT needs review text, from which its teacher
extracts preferences and builds user and item profiles. To avoid any leakage, profiles are built only from the
*profile pool*: interactions of the training period (before the global 90% cut) that are not among the training
or validation targets (test targets are after the cut). For every user and item of a target, the k most recent
pool interactions are kept (EXP3RT uses all training reviews: median 6-7, 90th percentile 19 per profile on its
Amazon-Book data, hence k = 20). The [Average Rating] of a profile is the mean rating of all pool interactions
of the user (item), as in EXP3RT's data.

Writes exp3rt/<Name>/: targets.parquet (idx, user, item, label, ts, split), reviews.jsonl (pool reviews to
extract: idx, user, item, label, review), profiles.json (user/item -> list of pool idx, mean rating, count),
items.json (item -> description).

MovieLens-1M (adapted EXP3RT, added 2026-12-12) has no review text, so EXP3RT's first teacher step (preference
extraction from each review) cannot run. It is replaced by deterministic, rating-derived preferences for every
pool interaction, written directly in the format of that step's output ([Like] / [Dislike] bullets):
prefs.jsonl (user side: the movie's title and genres with the rating, under [Like] for ratings >= 4, [Dislike]
for <= 2, both as "mixed" for 3) and prefs_item.jsonl (item side: the rater's age group, gender and occupation
with the rating, same rule). The teacher then summarizes them into user / item profiles with EXP3RT's own
profile prompts, and every later step (rationales, student, inference) is unchanged. reviews.jsonl is written with
empty review texts, so the teacher's preference step has nothing to generate.
"""
import argparse
import gzip
import html
import json
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
NAME = {"yelp": "YELP", "amazon": "AmazonBooks", "movielens": "MovieLens"}
MAX_WORDS = 300  # review text truncation (teacher prompt length)


def words(text, n):
    w = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text or ""))).strip().split(" ")
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=list(NAME))
    ap.add_argument("--k", type=int, default=20)
    args = ap.parse_args()
    import large_baselines as lb
    name = NAME[args.dataset]
    out = os.path.join(HERE, "exp3rt", name)
    os.makedirs(out, exist_ok=True)

    cap = lb.rebuild(args.dataset)
    df, tr, te = cap["df"], cap["tr"], cap["te"]
    lb.check(name, df, te)  # same users and ratings as the 2,000 test prompts of the paper
    val, _ = lb.validation_set(name, cap)
    val = [int(i) for i in val]
    cut = int(len(df) * 0.9)
    split = {**{i: "train" for i in tr}, **{i: "val" for i in val}, **{i: "test" for i in te}}
    assert len(split) == len(tr) + len(val) + len(te), "overlapping target sets"
    assert max(tr + val) < cut <= min(te)

    t = df.loc[sorted(split)].copy()
    t["idx"], t["split"] = t.index, [split[i] for i in t.index]
    t.reset_index(drop=True).to_parquet(os.path.join(out, "targets.parquet"))
    print({s: int((t["split"] == s).sum()) for s in ("train", "val", "test")}, flush=True)

    # profile pool: training period minus the training / validation targets
    pool = df.iloc[:cut].drop(index=[i for i in tr + val])
    users, items = set(t["user"]), set(t["item"])
    pu, pi = pool[pool["user"].isin(users)], pool[pool["item"].isin(items)]
    prof = {"user": {}, "item": {}}
    for kind, p in (("user", pu), ("item", pi)):
        stats = p.groupby(kind)["label"].agg(["mean", "size"])
        recent = p.groupby(kind, sort=False).tail(args.k)  # pool is time-sorted: the k most recent
        lists = recent.groupby(kind).apply(lambda g: [int(i) for i in g.index], include_groups=False)
        for key in (users if kind == "user" else items):
            prof[kind][str(key)] = {"idx": lists.get(key, []),
                                    "mean": round(float(stats.at[key, "mean"]), 1) if key in stats.index else None,
                                    "n": int(stats.at[key, "size"]) if key in stats.index else 0}
    need = sorted({i for d in prof.values() for v in d.values() for i in v["idx"]})
    print(f"users {len(users)} (no pool review: {sum(1 for v in prof['user'].values() if not v['n'])}), "
          f"items {len(items)} (no pool review: {sum(1 for v in prof['item'].values() if not v['n'])}), "
          f"pool reviews to extract {len(need)}", flush=True)
    json.dump(prof, open(os.path.join(out, "profiles.json"), "w"))

    # review texts and item descriptions from the raw files
    sub = df.loc[need]
    texts, desc = {}, {}
    if args.dataset == "yelp":
        src = os.path.join(HERE, "..", "raw_data", "yelp")
        want = {(u, i, str(ts)) for u, i, ts in zip(sub["user"], sub["item"], sub["ts"])}
        with open(os.path.join(src, "yelp_academic_dataset_review.json")) as f:
            for line in f:
                r = json.loads(line)
                key = (r["user_id"], r["business_id"], str(pd.Timestamp(r["date"])))
                if key in want and key not in texts:
                    texts[key] = r["text"]
        keys = [(u, i, str(ts)) for u, i, ts in zip(sub["user"], sub["item"], sub["ts"])]
        with open(os.path.join(src, "yelp_academic_dataset_business.json")) as f:
            for line in f:
                b = json.loads(line)
                if b["business_id"] in items:
                    price = (b.get("attributes") or {}).get("RestaurantsPriceRange2")
                    desc[b["business_id"]] = (f"Name: {b['name']}\nCategories: {b.get('categories') or 'unknown'}\n"
                                              f"Location: {b['city']}, {b['state']}\n"
                                              f"Price range: {price if price not in (None, 'None') else 'unknown'}")
    elif args.dataset == "movielens":
        movielens_prefs(out, sub, items)
        return
    else:
        src = os.path.join(HERE, "..", "raw_data", "amazon")
        want = set(zip(sub["user"], sub["item"]))
        with gzip.open(os.path.join(src, "Books_5.json.gz"), "rt") as f:
            for line in f:
                r = json.loads(line)
                key = (r["reviewerID"], r["asin"])
                if key in want and key not in texts:  # prepare_large keeps the first (user, item) occurrence
                    texts[key] = " ".join(x for x in (r.get("summary"), r.get("reviewText")) if x)
        keys = list(zip(sub["user"], sub["item"]))
        with gzip.open(os.path.join(src, "meta_Books.json.gz"), "rt") as f:
            for line in f:
                m = json.loads(line)
                if m["asin"] in items:
                    brand = re.sub(r"^Visit Amazon's (.*) Page$", r"\1", html.unescape(m.get("brand") or "").strip())
                    cats = ", ".join(c for c in m.get("category") or [] if "<" not in c) or "unknown"
                    d = words(" ".join(m.get("description") or []), 80)
                    desc[m["asin"]] = (f"Title: {html.unescape(m['title']).strip()}\nCategories: {cats}\n"
                                       f"Author: {brand or 'unknown'}" + (f"\nDescription: {d}" if d else ""))
    missing = sum(1 for k in keys if k not in texts)
    print(f"review texts found {len(keys) - missing}/{len(keys)}; item descriptions {len(desc)}/{len(items)}")
    with open(os.path.join(out, "reviews.jsonl"), "w") as f:
        for i, k, u, it, lab in zip(sub.index, keys, sub["user"], sub["item"], sub["label"]):
            f.write(json.dumps({"idx": int(i), "user": str(u), "item": str(it), "label": int(lab),
                                "review": words(texts.get(k, ""), MAX_WORDS)}) + "\n")
    json.dump(desc, open(os.path.join(out, "items.json"), "w"))


def movielens_prefs(out, sub, items):
    """Rating-derived [Like]/[Dislike] preferences (no review text in MovieLens-1M), see the module docstring."""
    src = os.path.join(HERE, "..", "raw_data", "movielens", "ml-1m")
    read = lambda f, cols: pd.read_csv(os.path.join(src, f), sep="::", engine="python", names=cols, encoding="latin-1")
    movies = read("movies.dat", ["item", "title", "genres"]).set_index("item")
    users = read("users.dat", ["user", "gender", "age", "occupation", "zip"]).set_index("user")
    ages = {1: "under 18", 18: "18-24", 25: "25-34", 35: "35-44", 45: "45-49", 50: "50-55", 56: "56+"}
    occ = ["other", "academic/educator", "artist", "clerical/admin", "college/grad student", "customer service",
           "doctor/health care", "executive/managerial", "farmer", "homemaker", "K-12 student", "lawyer",
           "programmer", "retired", "sales/marketing", "scientist", "self-employed", "technician/engineer",
           "tradesman/craftsman", "unemployed", "writer"]

    def pref(thing, r):
        if r >= 4:
            return f"[Like]\n- {thing}, rated {r}/5\n\n[Dislike]\n- None."
        if r <= 2:
            return f"[Like]\n- None.\n\n[Dislike]\n- {thing}, rated {r}/5"
        return f"[Like]\n- {thing}, rated {r}/5 (mixed)\n\n[Dislike]\n- {thing}, rated {r}/5 (mixed)"

    movie = lambda i: f"{movies.at[i, 'title']} ({movies.at[i, 'genres'].replace('|', ', ')})"
    person = lambda u: (f"a {ages[users.at[u, 'age']]} {'male' if users.at[u, 'gender'] == 'M' else 'female'} "
                        f"{occ[users.at[u, 'occupation']]}")
    with open(os.path.join(out, "reviews.jsonl"), "w") as fr, open(os.path.join(out, "prefs.jsonl"), "w") as fu, \
            open(os.path.join(out, "prefs_item.jsonl"), "w") as fi:
        for i, u, it, lab in zip(sub.index, sub["user"], sub["item"], sub["label"]):
            fr.write(json.dumps({"idx": int(i), "user": str(u), "item": str(it), "label": int(lab), "review": ""}) + "\n")
            fu.write(json.dumps({"idx": int(i), "output": pref(movie(it), int(lab))}) + "\n")
            fi.write(json.dumps({"idx": int(i), "output": pref(person(u), int(lab))}) + "\n")
    desc = {str(i): f"Title: {movies.at[i, 'title']}\nGenres: {movies.at[i, 'genres'].replace('|', ', ')}"
            for i in items}
    json.dump(desc, open(os.path.join(out, "items.json"), "w"))
    print(f"rating-derived preferences for {len(sub)} pool interactions; item descriptions {len(desc)}/{len(items)}")


if __name__ == "__main__":
    main()
