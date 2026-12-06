"""Single-agent DETECT (authors' detect.py with a local 4-bit model).

Greedy, one output file:
    python src/detect.py --model gemma --data data/tofueval/mediasum.json --out outputs/mediasum/mediasum_detect_gemma.json
Sampled, n answers per sentence, written to *_s1.json ... *_sn.json (self-consistency and
round 0 of the same-model debates):
    python src/detect.py --model gemma --data ... --out ... --sample 3
"""
import argparse
import copy

from tqdm import tqdm

from common import VERIFICATION_PROMPT, LocalModel, load_json, parse_verification, save_json, sentences


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="qwen, gemma, ministral, or a local model directory")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", type=int, default=0, help="number of sampled answers (0 = greedy)")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--limit", type=int, default=None, help="only the first N documents (testing)")
    args = ap.parse_args()

    data = load_json(args.data)[: args.limit]
    n = max(args.sample, 1)
    model = LocalModel(args.model, cache_file=args.cache or args.out + ".cache.jsonl")
    outs = [copy.deepcopy(data) for _ in range(n)]
    failed = 0

    for d, item in enumerate(tqdm(data, desc=f"detect {args.model}")):
        for o in outs:
            o[d]["detection"], o[d]["detection_orig"] = [], []
        for sent in sentences(item):
            prompt = VERIFICATION_PROMPT.format(document=item["document"], sentence=sent)
            if args.sample:
                responses = model.run(prompt, sample=True, n=n)
                results = [parse_verification(r) for r in responses]
                # resample only answers that failed to parse, up to 3 times
                for k in range(n):
                    for attempt in range(3):
                        if results[k] is not None:
                            break
                        results[k] = parse_verification(
                            model.run(prompt, sample=True, n=1, tag=f"retry{k}-{attempt}")[0])
            else:
                results = [parse_verification(model.run(prompt)[0])]
            for o, r in zip(outs, results):
                o[d]["detection"].append(r)
                o[d]["detection_orig"].append(r["raw_response"] if r else None)
                failed += r is None

    if args.sample:
        for k, o in enumerate(outs, 1):
            save_json(o, args.out.replace(".json", f"_s{k}.json"))
    else:
        save_json(outs[0], args.out)
    print(f"done, {failed} unparsable answers", flush=True)


if __name__ == "__main__":
    main()
