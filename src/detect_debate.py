"""Two-agent DETECT debate, following the authors' detect_debate.py and run_script.sh.

Round 0 is each agent's own DETECT file. In each round an agent sees its own last answer
first, then the other agent's. Only disagreeing sentences go to the model. Stops when all
sentences agree, or after --rounds.

One model per run:
  same-model debate (2xQwen, 2xGemma):  --model gemma --a s1.json --b s2.json --sample
  X2, LLM vs fixed MiniCheck:           --model gemma --a gemma.json --b minicheck.json --fixed_b
The Qwen + Gemma debate was run with notebooks/2_qwen_gemma_debate.ipynb.

Writes {out_prefix}_a_r{i}.json and {out_prefix}_b_r{i}.json for each round i.
"""
import argparse
import copy

from tqdm import tqdm

from common import (VERIFICATION_DEBATE_PROMPT, LocalModel, format_agent_answers, load_json,
                    parse_verification, save_json, sentences)


def disagree(x, y):
    if (x is None) != (y is None):
        return True
    return x is not None and x["answer"].lower() != y["answer"].lower()


def count_disagreements(a, b):
    return sum(disagree(x, y) for ia, ib in zip(a, b)
               for x, y in zip(ia["detection"] or [], ib["detection"] or []))


def debate_round(model, own, other, sample, tag):
    """One round for one agent. Returns an updated copy of own."""
    new = copy.deepcopy(own)
    changed = calls = 0
    for d, item in enumerate(tqdm(own, desc=tag, leave=False)):
        dets = []
        for j, sent in enumerate(sentences(item)):
            mine, theirs = item["detection"][j], other[d]["detection"][j]
            valid = [v for v in (mine, theirs) if v is not None]
            if not valid:
                dets.append(None)
                continue
            if len({v["answer"].lower() for v in valid}) == 1:  # agreement, keep valid[0] like the authors
                dets.append(valid[0])
                continue
            prompt = VERIFICATION_DEBATE_PROMPT.format(
                document=item["document"], sentence=sent, agent_answers=format_agent_answers(valid))
            result = None
            for attempt in range(3):
                result = parse_verification(model.run(prompt, sample=sample, tag=f"{tag}-{attempt}")[0])
                calls += 1
                if result is not None or not sample:
                    break  # a greedy retry gives the same text
            changed += result is None or mine is None or result["answer"] != mine["answer"]
            dets.append(result)
        new[d]["detection"] = dets
    return new, changed, calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--a", required=True, help="agent A round-0 DETECT file")
    ap.add_argument("--b", required=True, help="agent B round-0 DETECT file")
    ap.add_argument("--out_prefix", required=True)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--fixed_b", action="store_true", help="agent B never changes (MiniCheck)")
    ap.add_argument("--sample", action="store_true", help="sample instead of greedy decoding")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--limit", type=int, default=None, help="only the first N documents (testing)")
    args = ap.parse_args()

    a, b = load_json(args.a)[: args.limit], load_json(args.b)[: args.limit]
    assert len(a) == len(b), "agents must cover the same documents"
    for ia, ib in zip(a, b):
        assert ia["doc_id"] == ib["doc_id"] and len(ia["detection"] or []) == len(ib["detection"] or [])
    save_json(a, f"{args.out_prefix}_a_r0.json")
    save_json(b, f"{args.out_prefix}_b_r0.json")
    print(f"round 0: {count_disagreements(a, b)} disagreements", flush=True)

    model = None
    for i in range(1, args.rounds + 1):
        if count_disagreements(a, b) == 0:
            print("no disagreements left, stopping", flush=True)
            break
        if model is None:
            model = LocalModel(args.model, cache_file=args.cache or args.out_prefix + ".cache.jsonl")
        new_a, ch_a, calls_a = debate_round(model, a, b, args.sample, f"r{i}-a")
        if args.fixed_b:
            new_b, ch_b, calls_b = b, 0, 0
        else:
            new_b, ch_b, calls_b = debate_round(model, b, a, args.sample, f"r{i}-b")
        unchanged = new_a == a and new_b == b
        a, b = new_a, new_b
        save_json(a, f"{args.out_prefix}_a_r{i}.json")
        save_json(b, f"{args.out_prefix}_b_r{i}.json")
        print(f"round {i}: calls {calls_a}+{calls_b}, changed {ch_a}+{ch_b}, "
              f"{count_disagreements(a, b)} disagreements left", flush=True)
        if unchanged and not args.sample:
            print("nothing changed, greedy rounds would repeat, stopping", flush=True)
            break


if __name__ == "__main__":
    main()
