"""Small end-to-end run (part of paper Table 4): CRITIQUE and REFINE on top of DETECT.
Documents with no flagged sentence keep the original summary.

Systems:
  single  Gemma DETECT, then Gemma critique, then Gemma rewrite
  mamm    Qwen + Gemma debate DETECT, then both write a critique and pick one (RERANK),
          then both rewrite the summary and pick one (RERANK)

RERANK follows the authors' *_debate_initial.py and *_debate.py. Both agents vote 1 or 2.
If they disagree, each sees both votes and votes again, up to --rounds times. A remaining
tie goes to Gemma, the stronger detector.
The authors' critique_debate_initial.py fills CRITIQUE_DEBATE_PROMPT without agent_answers,
which raises a KeyError. We use CRITIQUE_DEBATE_INITIAL_PROMPT for the first vote.

Needs 2 GPUs: Qwen on GPU 0, Gemma on GPU 1, run in parallel threads.
    python src/refine_pipeline.py --data data/tofueval/mediasum.json \
        --detect_single data/debate_output_mediasum/mediasum_detect_gemma1.json \
        --detect_mamm data/debate_output_mediasum/mediasum_detect_gemma11.json \
        --out outputs/mediasum/mediasum_refine.json
"""
import argparse
import copy
import json
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

from common import (CRITIQUE_DEBATE_INITIAL_PROMPT, CRITIQUE_DEBATE_PROMPT, CRITIQUE_PROMPT,
                    REFINEMENT_DEBATE_INITIAL_PROMPT, REFINEMENT_DEBATE_PROMPT, REFINEMENT_PROMPT,
                    LocalModel, clean_summary, load_json, parse_choice, save_json, sentences)


def flagged(item):
    """Indices of sentences flagged as unfaithful"""
    return [j for j, v in enumerate(item.get("detection") or []) if v and v["answer"] == "no"]


def critique(model, item, j):
    prompt = CRITIQUE_PROMPT.format(topic=item.get("topic", "Unknown"), document=item["document"],
                                    summary=sentences(item)[j])
    return model.run(prompt)[0].strip()


def refine(model, item, feedbacks):
    feedback = "\n".join(f"{i}. {f}" for i, f in enumerate(feedbacks, 1))
    prompt = REFINEMENT_PROMPT.format(topic=item.get("topic", "Unknown"), document=item["document"],
                                      summary=item["summary"], feedback=feedback)
    out = clean_summary(model.run(prompt)[0])
    return out or item["summary"]


def votes_text(votes):
    """Votes in the authors' "Agent i's answer" format"""
    return "\n".join(f"Agent {i+1}'s answer: {{\"reasoning\": {v['reasoning']}, \"answer\": {v['answer']}}}"
                     for i, v in enumerate(votes) if v)


def rerank(models, first_prompt, debate_prompt_fn, rounds, pool):
    """models is [qwen, gemma]. Returns (choice, log)."""
    def vote(m, prompt, tag):
        return parse_choice(m.run(prompt, tag=tag)[0])

    votes = list(pool.map(lambda m: vote(m, first_prompt, "rr0"), models))
    log = [votes]
    for r in range(1, rounds + 1):
        valid = [v for v in votes if v]
        if len({v["answer"] for v in valid}) <= 1:
            break
        # own vote first, as in the detect debate
        prompts = [debate_prompt_fn(votes_text([votes[0], votes[1]])),
                   debate_prompt_fn(votes_text([votes[1], votes[0]]))]
        new = list(pool.map(lambda mp: vote(mp[0], mp[1], f"rr{r}"), zip(models, prompts)))
        votes = [n or o for n, o in zip(new, votes)]  # keep the old vote if parsing failed
        log.append(votes)
    valid = [v for v in votes if v]
    if not valid:
        return 2, log  # no usable vote, keep Gemma's candidate
    if votes[1]:
        return votes[1]["answer"], log  # agreement, or Gemma breaks the tie
    return votes[0]["answer"], log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--detect_single", required=True, help="Gemma DETECT file (round 0)")
    ap.add_argument("--detect_mamm", required=True, help="Qwen+Gemma debate final DETECT file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=2, help="RERANK debate rounds after the first vote")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    data = load_json(args.data)[: args.limit]
    # doc_id is not unique (several summaries per document), so match items by position
    det_single = load_json(args.detect_single)[: args.limit]
    det_mamm = load_json(args.detect_mamm)[: args.limit]
    for a, b, c in zip(data, det_single, det_mamm):
        assert a["doc_id"] == b["doc_id"] == c["doc_id"] and a["summary"] == b["summary"] == c["summary"]
    cache = args.out.replace(".json", "")
    qwen = LocalModel("qwen", cache_file=cache + ".qwen.cache.jsonl", device=0)
    gemma = LocalModel("gemma", cache_file=cache + ".gemma.cache.jsonl", device=1)
    models = [qwen, gemma]
    pool = ThreadPoolExecutor(max_workers=2)

    results = []
    for d, item in enumerate(tqdm(data, desc="refine")):
        it = copy.deepcopy(item)
        it["refined"] = {"original": item["summary"]}
        topic, doc = item.get("topic", "Unknown"), item["document"]

        # ---- single model (Gemma) -------------------------------------------------
        fl = flagged(det_single[d])
        if fl:
            crits = [critique(gemma, item, j) for j in fl]
            it["refined"]["single"] = refine(gemma, item, crits)
            it["single_log"] = {"flagged": fl, "critiques": crits}
        else:
            it["refined"]["single"] = item["summary"]

        # ---- MAMM: Qwen + Gemma ---------------------------------------------------
        fl = flagged(det_mamm[d])
        if not fl:
            it["refined"]["mamm"] = item["summary"]
            results.append(it)
            continue
        chosen, crit_log = [], []
        for j in fl:
            cq, cg = pool.map(lambda m: critique(m, item, j), models)
            sent = sentences(item)[j]
            first = CRITIQUE_DEBATE_INITIAL_PROMPT.format(topic=topic, document=doc, summary=sent,
                                                          response1=cq, response2=cg)
            debate = lambda answers: CRITIQUE_DEBATE_PROMPT.format(
                topic=topic, document=doc, summary=sent, response1=cq, response2=cg, agent_answers=answers)
            pick, log = rerank(models, first, debate, args.rounds, pool)
            chosen.append(cq if pick == 1 else cg)
            crit_log.append({"sentence": j, "qwen": cq, "gemma": cg, "pick": pick, "votes": log})
        rq, rg = pool.map(lambda m: refine(m, item, chosen), models)
        if rq == rg:
            final, pick, log = rg, 2, []
        else:
            first = REFINEMENT_DEBATE_INITIAL_PROMPT.format(topic=topic, document=doc, response1=rq, response2=rg)
            debate = lambda answers: REFINEMENT_DEBATE_PROMPT.format(
                topic=topic, document=doc, response1=rq, response2=rg, agent_answers=answers)
            pick, log = rerank(models, first, debate, args.rounds, pool)
            final = rq if pick == 1 else rg
        it["refined"]["mamm"] = final
        it["mamm_log"] = {"flagged": fl, "critiques": crit_log, "refine_qwen": rq,
                          "refine_gemma": rg, "refine_pick": pick, "refine_votes": log}
        results.append(it)
        save_json(results, args.out)  # partial results after every document

    save_json(results, args.out)
    changed = {s: sum(r["refined"][s] != r["summary"] for r in results) for s in ("single", "mamm")}
    print(f"done: {len(results)} docs, summaries changed: {json.dumps(changed)}", flush=True)


if __name__ == "__main__":
    main()
