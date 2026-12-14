"""EXP3RT on our splits: shared data and prompt construction (plain Python + pandas; used by the training script
in ../.venv and by the vLLM inference script in ../.venv-vllm).

The prompt is EXP3RT's rating-prediction prompt (external/EXP3RT/train.py and test.py, Amazon-Book branch),
word for word, with "book" replaced by "business" for Yelp. EXP3RT's backbone is Llama-3-8B-Instruct, whose
chat format has a system turn; our backbone (Mistral-7B-Instruct-v0.2) has none, so the system text opens the
user turn, the usual convention for this model.
"""
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NONE = "[Like]\n- None.\n\n[Dislike]\n- None."
ITEM = {"AmazonBooks": ("book", "Book"), "YELP": ("business", "Business"), "MovieLens": ("movie", "Movie")}


def _done(path, key):
    return {str(json.loads(l)[key]): json.loads(l)["output"] for l in open(path)} if os.path.exists(path) else {}


def load(name):
    """Records (one per target) with user_persona, item_description, item_synopsis, score, rationale, split."""
    d = os.path.join(HERE, "exp3rt", name)
    t = pd.read_parquet(os.path.join(d, "targets.parquet"))
    prof = json.load(open(os.path.join(d, "profiles.json")))
    ptext = _done(os.path.join(d, "profiles_text.jsonl"), "key")
    rat = _done(os.path.join(d, "rationales.jsonl"), "idx")
    items = json.load(open(os.path.join(d, "items.json")))

    def persona(kind, key, label):  # EXP3RT's process_user_rating / process_item_rating
        m = prof[kind][str(key)]["mean"]
        return (ptext.get(f"{kind}:{key}", NONE) + f"\n\n[{label} Average Rating]\n"
                + (f"{m:.1f}" if m is not None else "unknown"))
    return [dict(idx=int(r.idx), split=r.split, score=int(r.label), user=str(r.user), item=str(r.item),
                 user_persona=persona("user", r.user, "User"), item_synopsis=persona("item", r.item, "Item"),
                 item_description=items[str(r.item)], rationale=rat.get(str(int(r.idx))))
            for r in t.itertuples()]


def messages(name, d):
    s, l = ITEM[name.split("_")[0]]  # suffixed variants share the item noun, e.g. MovieLens_MS24 (other teacher)
    system = (f"You are a helpful AI assistant for {s} recommendation. Based on the user's preferences and {s} "
              "characteristics provided, generate a recommendation reasoning and predict the user's rating."
              "You must always generate a response in the following format whenever the user provides information:"
              f"Reasoning: [Provide a detailed, single-paragraph reasoning for your prediction, addressing at least "
              f"three specific points of alignment or misalignment between the user's preferences and the {s}'s "
              "characteristics.]\n"
              f"Predicted User Rating: [Predict the user's rating as an integer from 1 to 5: 1, 2, 3, 4, 5. 1 "
              f"indicates the user would strongly dislike the {s}, while 5 indicates the user would highly enjoy and "
              f"recommend it. Consider the average ratings provided for the user and the {s} in your prediction.]\n"
              "Note: Do not simply repeat the input text. Generate a new reasoning and rating prediction based on the "
              "input provided.")
    user = (f"I need a recommendation for this {s}. Here's the information:\n"
            "User Preferences:\n<User Persona>\n"
            f"{d['user_persona']}\n\n"
            f"{l} Characteristics:\n<{l} Description>\n{d['item_description']}\n\n"
            f"<{l} Synopsis>\n{d['item_synopsis']}\n\n"
            f"Based on this information, please provide a detailed reasoning for your recommendation and predict a "
            f"rating for this {s}. Follow the format specified in the system instructions.")
    return [{"role": "user", "content": system + "\n\n" + user}]


def target(d):
    return f"Reasoning: {d['rationale']}\nPredicted User Rating: {d['score']}"
