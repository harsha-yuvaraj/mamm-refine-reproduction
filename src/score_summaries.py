"""Faithfulness of the refined summaries (Table 4 metric): MiniCheck-Flan-T5-Large, plus
AlignScore-large if installed.

A summary's score is the mean support probability over its sentences, x100. Reported as the
mean over all documents and over the documents a system changed.
    python src/score_summaries.py --refined outputs/mediasum/mediasum_refine.json --out outputs/mediasum/mediasum_e2e_scores.json
"""
import argparse
import json

import nltk
import numpy as np

from common import load_json, save_json
from minicheck_detect import load_scorer


def split(summary):
    return [s for s in nltk.sent_tokenize(summary) if s.strip()] or [summary]


def score_all(score_fn, items, systems):
    """score_fn(docs, claims) gives probabilities. Returns {system: per-document scores}."""
    docs, claims, where = [], [], []
    for d, it in enumerate(items):
        for s in systems:
            for sent in split(it["refined"][s]):
                docs.append(it["document"])
                claims.append(sent)
                where.append((d, s))
    probs = score_fn(docs, claims)
    per = {s: [[] for _ in items] for s in systems}
    for (d, s), p in zip(where, probs):
        per[s][d].append(float(p))
    return {s: [100 * float(np.mean(x)) for x in per[s]] for s in systems}


def alignscore_fn():
    """AlignScore-large scorer, or None if it can't be loaded"""
    try:
        from alignscore import AlignScore
        from huggingface_hub import hf_hub_download
        ckpt = hf_hub_download("yzha/AlignScore", "AlignScore-large.ckpt")
        scorer = AlignScore(model="roberta-large", batch_size=16, device="cuda:0",
                            ckpt_path=ckpt, evaluation_mode="nli_sp")
        return lambda docs, claims: scorer.score(contexts=docs, claims=claims)
    except Exception as e:  # optional metric, skip on any failure
        print(f"AlignScore not available ({type(e).__name__}: {e}), skipping it", flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refined", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_alignscore", action="store_true")
    args = ap.parse_args()

    items = load_json(args.refined)
    systems = list(items[0]["refined"])  # original, single, mamm
    scorer = load_scorer()
    metrics = {"minicheck": score_all(lambda d, c: scorer.score(docs=d, claims=c)[1], items, systems)}
    if not args.no_alignscore:
        fn = alignscore_fn()
        if fn:
            metrics["alignscore"] = score_all(fn, items, systems)

    out = {"doc_ids": [it["doc_id"] for it in items], "per_doc": metrics, "summary": {}}
    for m, per in metrics.items():
        for s in systems:
            changed = [i for i, it in enumerate(items) if it["refined"][s] != it["summary"]]
            out["summary"][f"{m}/{s}"] = {
                "all_docs": round(float(np.mean(per[s])), 2),
                "changed_docs": round(float(np.mean([per[s][i] for i in changed])), 2) if changed else None,
                "n_changed": len(changed),
            }
    save_json(out, args.out)
    print(json.dumps(out["summary"], indent=1), flush=True)


if __name__ == "__main__":
    main()
