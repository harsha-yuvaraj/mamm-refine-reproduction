"""MiniCheck-Flan-T5-Large as a sentence detector (Table 1 baseline and the X2 partner).
Same output format as the LLM DETECT files.

    pip install --no-deps "minicheck @ git+https://github.com/Liyan06/MiniCheck.git@main"
    python src/minicheck_detect.py --data data/tofueval/mediasum.json --out outputs/mediasum/mediasum_detect_minicheck.json
"""
import argparse
import copy
import os

import nltk

from common import load_json, save_json, sentences


def load_scorer(cache_dir="ckpts"):
    for pkg in ("punkt", "punkt_tab"):
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass
    # MiniCheck's own makedirs fails if two runs start at once
    os.makedirs(cache_dir, exist_ok=True)
    from minicheck.minicheck import MiniCheck
    return MiniCheck(model_name="flan-t5-large", cache_dir=cache_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="only the first N documents (testing)")
    args = ap.parse_args()

    data = load_json(args.data)[: args.limit]
    docs, claims, where = [], [], []
    for d, item in enumerate(data):
        for j, sent in enumerate(sentences(item)):
            docs.append(item["document"])
            claims.append(sent)
            where.append((d, j))

    labels, probs, _, _ = load_scorer().score(docs=docs, claims=claims)

    out = copy.deepcopy(data)
    for item in out:
        item["detection"] = [None] * len(sentences(item))
        item.pop("detection_orig", None)
    for (d, j), lab, p in zip(where, labels, probs):
        p = float(p)
        out[d]["detection"][j] = {
            "answer": "yes" if int(lab) == 1 else "no",
            "prob": p,
            # what the LLM sees as MiniCheck's reasoning in X2
            "reasoning": f"A trained fact-checking model (MiniCheck) estimates a {p:.0%} probability "
                         f"that the document supports this sentence.",
        }
    save_json(out, args.out)
    print(f"scored {len(claims)} sentences -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
