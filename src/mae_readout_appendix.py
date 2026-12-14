"""Appendix table (app:mae-readout): MAE of HyCPR-LLM with the published protocol (expected rating, fusion chosen on
validation RMSE) and with the MAE protocol of hybrid_mae.py (read-out, CF model and w chosen on validation MAE), for
every LLM and setting. Usage: python3 mae_readout_appendix.py > results/mae_readout_appendix.tex"""
import json

r = json.load(open("results/hybrid_mae.json"))
LLMS = ["mistral", "eurollm", "llama", "deepseek"]
SETS = [("LDOS-WH", "LDOS-WH"), ("Depaul-WH", "DePaul-WH"), ("Tijuana-WH", "Restaurant-WH"), ("LDOS-H", "LDOS-H"),
        ("Depaul-H", "DePaul-H"), ("Restaurant-H", "Restaurant-H"), ("YELP-WH", "Yelp-WH"), ("YELP-H", "Yelp-H"),
        ("MovieLens-H", "MovieLens-1M"), ("AmazonBooks-H", "Amazon-Books")]
better = {"small": [0, 0], "large": [0, 0]}
for i, (k, lab) in enumerate(SETS):
    if i == 6:
        print("\\midrule")
    cells = []
    for m in LLMS:
        v = r[f"{m}/{k}"]
        pub, sel = v["published_mae"], v[v["readout"]]["test_mae"]
        g = "small" if i < 6 else "large"
        better[g][0] += sel < pub - 1e-9; better[g][1] += 1
        cells.append(f"{pub:.3f} & {sel:.3f}\\textsuperscript{{{v['readout'][0]}}}")
    print(f"{lab} & " + " & ".join(cells) + " \\\\")
print(f"% selected < published: small {better['small']}, large {better['large']}")
