"""All results, CPU only: DETECT BACC with 95% bootstrap CIs, vote rules, self-consistency,
flips, X2, the per-round plot, and Table 4 from the MiniCheck scores. Missing runs are skipped.

    python src/evaluate.py   # reads data/ and outputs/, writes results/

Inputs:
  data/debate_output_{ds}/{ds}_detect_{qwen,gemma}{1..11}.json   Qwen+Gemma debate (file 1 = round 0)
  outputs/{ds}/{ds}_detect_minicheck.json                         MiniCheck
  outputs/{ds}/{ds}_detect_{qwen,gemma}_s{1,2,3}.json             3 sampled answers per sentence
  outputs/{ds}/{ds}_2x{qwen,gemma}_{a,b}_r{i}.json                same-model debates
  outputs/{ds}/{ds}_x2{qwen,gemma}_{a,b}_r{i}.json                LLM vs fixed MiniCheck (b)
  outputs/{ds}/{ds}_detect_ministral.json                         third model (optional)
  outputs/{ds}/{ds}_e2e_scores.json                               Table 4 MiniCheck scores (optional)
"""
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ["mediasum", "meetingbank"]
B = 1000  # bootstrap resamples
OUTPUTS = None  # set from --outputs
PAPER = {  # paper Table 1 (MediaSum, MeetingBank)
    "MiniCheck": (72.8, 69.8), "GPT-4o": (72.1, 76.5), "Claude": (72.7, 77.7),
    "2xGPT-4o": (72.5, 75.5), "2xClaude": (72.5, 76.1), "GPT-4o + Claude": (74.3, 80.2),
}


# ---------------------------------------------------------------- loading
def path(*p):
    return os.path.join(ROOT, *p)


def load_preds(f):
    """Returns (preds, labels) with 1 = faithful, or None if the file is missing.
    A failed parse counts as faithful (not flagged)."""
    if not os.path.exists(f):
        return None
    with open(f, encoding="utf-8") as fh:
        data = json.load(fh)
    p, l = [], []
    for it in data:
        for det, lab in zip(it.get("detection") or [], it.get("summary_sentence_labels") or []):
            p.append(0 if det and str(det.get("answer", "")).strip().lower() == "no" else 1)
            l.append(int(lab))
    return p, l


N_EXPECTED = {}  # dataset -> number of test sentences


def load_checked(f, ds):
    """load_preds, but skips files that don't cover the full test set"""
    r = load_preds(f)
    if r is not None and len(r[0]) != N_EXPECTED[ds]:
        print(f"WARNING: skipping {os.path.basename(f)}: {len(r[0])} sentences, expected {N_EXPECTED[ds]}")
        return None
    return r


def rounds(prefix_fn, ds, max_r=11):
    """Predictions per round for one agent, up to the first missing file"""
    out = []
    for i in range(max_r + 1):
        r = load_checked(prefix_fn(i), ds)
        if r is None:
            break
        out.append(r[0])
    return out


# ---------------------------------------------------------------- metrics
def bacc(p, l, idx=None):
    idx = range(len(l)) if idx is None else idx
    tp = fn = tn = fp = 0
    for i in idx:
        if l[i] == 1:
            tp += p[i] == 1
            fn += p[i] == 0
        else:
            tn += p[i] == 0
            fp += p[i] == 1
    if tp + fn == 0 or tn + fp == 0:
        return float("nan")
    return 100 * (tp / (tp + fn) + tn / (tn + fp)) / 2


def boot_idx(n, seed=0):
    rng = random.Random(seed)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(B)]


def ci(p, l, boots):
    vals = sorted(bacc(p, l, b) for b in boots)
    return vals[int(0.025 * B)], vals[int(0.975 * B) - 1]


def paired_diff(a, b, l, boots):
    d = sorted(bacc(a, l, bb) - bacc(b, l, bb) for bb in boots)
    return bacc(a, l) - bacc(b, l), d[int(0.025 * B)], d[int(0.975 * B) - 1]


def majority(*ps):
    return [1 if sum(v) * 2 > len(v) else 0 for v in zip(*ps)]


def either_flags(*ps):  # flagged if any voter flags
    return [min(v) for v in zip(*ps)]


def both_flag(*ps):  # flagged only if all voters flag
    return [max(v) for v in zip(*ps)]


def debate_calls(a_rounds, b_rounds, fixed_b=False):
    """LLM calls per sentence: round 0, plus one per agent per disagreeing sentence each round"""
    n = len(a_rounds[0])
    calls = n * (1 if fixed_b else 2)
    for i in range(1, len(a_rounds)):
        dis = sum(x != y for x, y in zip(a_rounds[i - 1], b_rounds[i - 1]))
        calls += dis * (1 if fixed_b else 2)
    return calls / n


def flips(p0, pf, l, idx):
    w2r = sum(1 for i in idx if p0[i] != l[i] and pf[i] == l[i])
    r2w = sum(1 for i in idx if p0[i] == l[i] and pf[i] != l[i])
    return w2r, r2w


# ---------------------------------------------------------------- main
def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # Windows console default is cp1252
    except AttributeError:
        pass
    global OUTPUTS
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=path("outputs"), help="folder with the new runs")
    OUTPUTS = os.path.abspath(ap.parse_args().outputs)
    os.makedirs(path("results"), exist_ok=True)
    report, metrics, curves = [], {}, {}

    def row(name, p, l, boots, calls=None, paper=None):
        lo, hi = ci(p, l, boots)
        metrics.setdefault(ds, {})[name] = {"bacc": round(bacc(p, l), 2), "ci": [round(lo, 1), round(hi, 1)],
                                            "calls_per_sentence": calls}
        c = "" if calls is None else f"{calls:.2f}"
        pp = "" if paper is None else f"{paper:.1f}"
        report.append(f"| {name} | {bacc(p, l):.1f} | [{lo:.1f}, {hi:.1f}] | {c} | {pp} |")

    for di, ds in enumerate(DATASETS):
        out = lambda f: os.path.join(OUTPUTS, ds, f)
        van = lambda agent, i: path("data", f"debate_output_{ds}", f"{ds}_detect_{agent}{i + 1}.json")
        _, l = load_preds(van("gemma", 0))
        N_EXPECTED[ds] = len(l)
        q_r = rounds(lambda i: van("qwen", i), ds, 10)
        g_r = rounds(lambda i: van("gemma", i), ds, 10)
        n, n_unf = len(l), l.count(0)
        boots = boot_idx(n)
        q0, g0 = q_r[0], g_r[0]
        mc = load_checked(out(f"{ds}_detect_minicheck.json"), ds)
        mc = mc[0] if mc else None

        report += [f"\n## {ds} ({n} sentences, {n_unf} unfaithful)\n",
                   "### Table 1 reproduction (BACC, 95% CI)\n",
                   "| System | BACC | 95% CI | LLM calls / sentence | Paper |", "|---|---|---|---|---|"]
        if mc:
            row("MiniCheck-Flan-T5-L", mc, l, boots, 0, PAPER["MiniCheck"][di])
        row("Qwen3-8B (single)", q0, l, boots, 1, PAPER["GPT-4o"][di])
        row("Gemma 4 12B (single)", g0, l, boots, 1, PAPER["Claude"][di])
        same = {}
        for m, pname in [("qwen", "2xGPT-4o"), ("gemma", "2xClaude")]:
            a = rounds(lambda i: out(f"{ds}_2x{m}_a_r{i}.json"), ds)
            b = rounds(lambda i: out(f"{ds}_2x{m}_b_r{i}.json"), ds)
            if a:
                same[m] = (a, b)
                row(f"2x{m.capitalize()} debate", a[-1], l, boots, debate_calls(a, b), PAPER[pname][di])
        qg_calls = debate_calls(q_r, g_r)
        row("Qwen + Gemma debate (Qwen final)", q_r[-1], l, boots, qg_calls, PAPER["GPT-4o + Claude"][di])
        row("Qwen + Gemma debate (Gemma final)", g_r[-1], l, boots, qg_calls)

        # ---- X1
        report += ["\n### X1: debate vs. voting without discussion\n",
                   "| System | BACC | 95% CI | LLM calls / sentence | Paper |", "|---|---|---|---|---|"]
        row("Either flags (Qwen, Gemma)", either_flags(q0, g0), l, boots, 2)
        row("Both flag (Qwen, Gemma)", both_flag(q0, g0), l, boots, 2)
        for m in ["qwen", "gemma"]:
            s = [load_checked(out(f"{ds}_detect_{m}_s{k}.json"), ds) for k in (1, 2, 3)]
            if all(s):
                row(f"Self-consistency {m.capitalize()} (3 samples, majority)",
                    majority(*[x[0] for x in s]), l, boots, 3)
        if mc:
            row("3-way vote (Qwen, Gemma, MiniCheck)", majority(q0, g0, mc), l, boots, 2)
        mi = load_checked(out(f"{ds}_detect_ministral.json"), ds)
        if mi:
            row("Ministral-3-8B (single)", mi[0], l, boots, 1)
            row("3-model vote (Qwen, Gemma, Ministral)", majority(q0, g0, mi[0]), l, boots, 3)

        dis = [i for i in range(n) if q0[i] != g0[i]]
        report += [f"\nInitial disagreements (Qwen vs Gemma at round 0): {len(dis)} of {n} sentences "
                   f"({sum(1 for i in dis if l[i] == 0)} unfaithful).\n",
                   "| On the disagreement subset | BACC |", "|---|---|"]
        for name, p in [("Qwen single", q0), ("Gemma single", g0), ("Debate, Qwen final", q_r[-1]),
                        ("Debate, Gemma final", g_r[-1]), ("Either flags", either_flags(q0, g0))]:
            report.append(f"| {name} | {bacc(p, l, dis):.1f} |")
        report += ["\n| Flips during debate (on initial disagreements) | wrong→right | right→wrong |", "|---|---|---|"]
        for name, p0, pf in [("Qwen", q0, q_r[-1]), ("Gemma", g0, g_r[-1])]:
            w2r, r2w = flips(p0, pf, l, dis)
            report.append(f"| {name} | {w2r} | {r2w} |")
            metrics[ds][f"flips_{name}"] = {"wrong_to_right": w2r, "right_to_wrong": r2w, "n": len(dis)}

        report += ["\n| Paired difference (bootstrap) | Δ BACC | 95% CI |", "|---|---|---|"]
        pairs = [("Debate (Gemma final) − Gemma single", g_r[-1], g0),
                 ("Debate (Qwen final) − Gemma single", q_r[-1], g0),
                 ("Debate (Gemma final) − Either flags", g_r[-1], either_flags(q0, g0))]
        if "gemma" in same:
            pairs.append(("Qwen+Gemma debate (Gemma final) − 2xGemma debate", g_r[-1], same["gemma"][0][-1]))
        for name, a, b in pairs:
            d, lo, hi = paired_diff(a, b, l, boots)
            report.append(f"| {name} | {d:+.1f} | [{lo:+.1f}, {hi:+.1f}] |")
            metrics[ds][f"diff: {name}"] = [round(d, 2), round(lo, 2), round(hi, 2)]

        # ---- X2
        if mc:
            report += ["\n### X2: MiniCheck as the debate partner\n",
                       "| System | BACC | 95% CI | LLM calls / sentence | Paper |", "|---|---|---|---|---|"]
            for m, p0 in [("qwen", q0), ("gemma", g0)]:
                M = m.capitalize()
                row(f"{M} + MiniCheck: either flags (no discussion)", either_flags(p0, mc), l, boots, 1)
                row(f"{M} + MiniCheck: both flag (no discussion)", both_flag(p0, mc), l, boots, 1)
                a = rounds(lambda i: out(f"{ds}_x2{m}_a_r{i}.json"), ds)
                b = rounds(lambda i: out(f"{ds}_x2{m}_b_r{i}.json"), ds)
                if a:
                    row(f"{M} debates MiniCheck ({M} final)", a[-1], l, boots, debate_calls(a, b, fixed_b=True))
                    d, lo, hi = paired_diff(a[-1], p0, l, boots)
                    report.append(f"| ↳ Δ vs {M} single | {d:+.1f} | [{lo:+.1f}, {hi:+.1f}] | | |")

        # ---- per-round curves
        curves[ds] = {"Qwen (vs Gemma)": [bacc(p, l) for p in q_r], "Gemma (vs Qwen)": [bacc(p, l) for p in g_r]}
        for m, (a, b) in same.items():
            curves[ds][f"2x{m.capitalize()}, agent A"] = [bacc(p, l) for p in a]
        report += ["\n### BACC per debate round\n",
                   "| Round | " + " | ".join(curves[ds]) + " |", "|---" * (len(curves[ds]) + 1) + "|"]
        for r in range(max(len(v) for v in curves[ds].values())):
            report.append(f"| {r} | " + " | ".join(f"{v[r]:.1f}" if r < len(v) else "" for v in curves[ds].values()) + " |")
        report.append("\n| Round | Qwen/Gemma disagreements |\n|---|---|")
        for r in range(len(q_r)):
            report.append(f"| {r} | {sum(x != y for x, y in zip(q_r[r], g_r[r]))} |")

        table4(ds, out(f"{ds}_e2e_scores.json"), report, metrics)

    with open(path("results", "detect_results.md"), "w", encoding="utf-8") as f:
        f.write("# Results (generated by src/evaluate.py)\n" + "\n".join(report) + "\n")
    with open(path("results", "detect_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)
    plot(curves)
    print("\n".join(report))


def table4(ds, f, report, metrics):
    """End-to-end refinement: mean MiniCheck score (x100) per summary, and MAMM vs Gemma alone"""
    if not os.path.exists(f):
        return
    with open(f, encoding="utf-8") as fh:
        sc = json.load(fh)
    if "changed" not in sc:
        print(f"WARNING: skipping {os.path.basename(f)}: old format, rerun src/score_summaries.py")
        return
    per, changed, nd = sc["per_doc"]["minicheck"], sc["changed"], len(sc["doc_ids"])
    names = {"original": "Original summary", "single": "Gemma alone (detect, critique, refine)",
             "mamm": "MAMM-Refine (Qwen + Gemma)"}
    report += [f"\n### Table 4: end-to-end refinement ({nd} summaries, MiniCheck x100)\n",
               "| System | All summaries | Summaries it changed | # changed |", "|---|---|---|---|"]
    for s, scores in per.items():
        c = changed[s]
        on_changed = f"{sum(scores[i] for i in c) / len(c):.1f}" if c else ""
        report.append(f"| {names.get(s, s)} | {sum(scores) / nd:.1f} | {on_changed} | {len(c)} |")
    metrics.setdefault(ds, {})["table4"] = {"summary": sc["summary"], "headers_removed": sc.get("headers_removed"),
                                            "skipped": sc.get("skipped")}
    if "single" in per and "mamm" in per:
        diff = [m - s for m, s in zip(per["mamm"], per["single"])]
        boots = sorted(sum(diff[i] for i in b) / nd for b in boot_idx(nd))
        d, lo, hi = sum(diff) / nd, boots[int(0.025 * B)], boots[int(0.975 * B) - 1]
        either = sorted(set(changed["single"]) | set(changed["mamm"]))
        win, loss = sum(diff[i] > 0 for i in either), sum(diff[i] < 0 for i in either)
        report.append(f"\nMAMM − Gemma alone, paired over all summaries: {d:+.1f} [{lo:+.1f}, {hi:+.1f}] "
                      f"(95% bootstrap CI). On the {len(either)} summaries either system changed: "
                      f"MAMM higher {win}, lower {loss}, same {len(either) - win - loss}.")
        metrics[ds]["table4"]["mamm_minus_single"] = [round(d, 2), round(lo, 2), round(hi, 2)]
        metrics[ds]["table4"]["mamm_vs_single_on_changed"] = {"higher": win, "lower": loss,
                                                              "same": len(either) - win - loss}


def plot(curves):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, len(curves), figsize=(7, 2.6), sharey=True)
    for ax, (ds, cs) in zip(axes, curves.items()):
        for name, ys in cs.items():
            ax.plot(range(len(ys)), ys, marker="o", markersize=3, label=name)
        ax.set_title({"mediasum": "MediaSum", "meetingbank": "MeetingBank"}[ds], fontsize=9)
        ax.set_xlabel("Debate round", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("BACC", fontsize=8)
    axes[-1].legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    fig.savefig(path("results", "debate_rounds.png"), dpi=200)


if __name__ == "__main__":
    main()
