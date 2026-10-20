# MAMM-Refine: Short Overview (Last Modified: 10/19/2026)

**Paper:** *MAMM-REFINE: A Recipe for Improving Faithfulness in Generation with Multi-Agent Collaboration*, by Wan, Chen, Stengel-Eskin, and Bansal (UNC). arXiv 2503.15272. NAACL 2025, according to the authors' GitHub (the PDF doesn't say).
**Code:** https://github.com/meetdavidwan/mammrefine

---

## 1. The problem

An LLM (a model like ChatGPT) can summarize a document. Sometimes the summary says something the document never said. This is called a **hallucination**. A summary with no hallucinations is **faithful**.

Here is the example from the paper's Figure 2:
```
Document: "...voters get ready for an historic vote on whether to split from the rest of the United Kingdom..."
Summary:  "Scots to decide on independence from U.K. in historic vote on September 18th."
                                                                    ^^^^^^^^^^^^^^ not in the document
```

**The goal of the paper is to make LLM outputs more faithful by fixing them after they are written.**

---

## 2. How the fixing works: three steps

Fixing an output after it is written is called **refinement**. Earlier work (Wadhwa et al., 2024) split it into three steps:

| Step | What it does | Output |
|---|---|---|
| **DETECT** | Checks one summary sentence against the document | "faithful: yes/no" |
| **CRITIQUE** | For a sentence flagged as bad, explains what is wrong and how to fix it | A short text, e.g. "the date is not in the source; remove it" |
| **REFINE** | Edits the summary using the critique | The corrected summary |

```
Summary ──► DETECT ──► (bad sentences) ──► CRITIQUE ──► REFINE ──► Fixed summary
```

The steps are like building blocks, and you don't have to use all three. The paper also tests shorter pipelines:
- **Refine only:** ask the model to find and fix errors in one go.
- **Detect + Refine:** fix only the summaries that DETECT flags. DETECT's one-line reason serves as the feedback.
- **Critique + Refine:** skip detection and write a critique for every summary.

---

## 3. The new idea: several LLMs working together

Instead of one LLM doing each step, the paper lets **two LLMs (called "agents") debate**:

```
Round 0:  Agent A answers alone             Agent B answers alone
               └──── each reads the other's answer and reasoning ────┘
Round 1:  A may change its answer           B may change its answer
          ... stop when they agree, or after 10 rounds
```

The two agents can be:
- **two copies of the same model**, e.g. 2× GPT-4o. The paper calls this "multi-agent, single-model". Notation: **2xG** or **2xC**.
- **two different models**, GPT-4o + Claude-3.5-Sonnet. This is "multi-agent, multi-model" (the "MAMM" in the name). Notation: **G+C**.

**The question:** for each step, which setup works best? Three choices are compared:
1. One agent, or two agents debating?
2. If two, the same model twice (2xG, 2xC) or two different models (G+C)?
3. GENERATE or RERANK (explained below)? This only applies to CRITIQUE and REFINE. DETECT already gives a yes/no answer, so there's nothing to rerank.

### A complication: debating over free text
For DETECT, agreement is easy to check because both agents just say "yes" or "no". For CRITIQUE and REFINE, each agent writes a paragraph, and it's not obvious when two paragraphs "agree". The paper tries two approaches.

**GENERATE: keep rewriting your own text**
```
Round 0:  A writes text A                  B writes text B
Round 1:  A reads B's text, rewrites A     B reads A's text, rewrites B
          ... up to 10 rounds
End:      still TWO different texts
```
- This is the standard way debate is done in earlier work on math and reasoning, where agents tend to end up with the same short answer (e.g. "42"). The authors tested whether it also works for long text.
- The problem is that two paragraphs almost never come out identical. There is no clear point to stop and no single final answer.
- **Scoring:** each agent's final text is scored on its own, and the paper reports the **average** (following Du et al., 2023). For CRITIQUE, the score is the % of critiques that name the same error as the human critique; if A gets 70% and B gets 64%, GENERATE scores 67%. For REFINE, it's the MiniCheck score of each fixed summary.

**RERANK: write candidates once, then vote on the best one**
```
Candidates (written once, never change):  #1 = A's text,  #2 = B's text
Round 0:  A votes #2,  B votes #1   → disagree
Round 1:  each reads the other's vote and reason, may switch
          A votes #2,  B votes #2   → agree, stop. #2 is the answer.
```
- Only the **votes** change between rounds. The texts are never rewritten.
- The answer is just a number (1 or 2), so agreement is easy to check and there is always **one** final text.
- The debate only happens on examples where the agents pick different candidates.
- **Who votes:** the same agents that wrote the candidates. Each is shown the document and the candidates and answers with a number plus a reason. No outside tool or human is involved. If both candidates are identical, that text is used with no vote. (These two details come from the authors' code, not the paper.)

**Result:** RERANK did as well as or better than GENERATE, and it is cheaper. For REFINE, GENERATE was 0.3 points higher, which is not a significant difference. GENERATE was only tested step by step; the final recipe uses RERANK.

---

## 4. How they tested it

- **Models:** GPT-4o (G) and Claude-3.5-Sonnet (C), two strong models of similar ability.
- **Main data:** **TofuEval**, summaries of interviews (MediaSum) and meetings (MeetingBank). Humans marked every summary sentence as faithful or not and wrote critiques for the bad ones. Each dataset has 120 test examples and 30 tuning examples.
- **Extra data:** **UltraChat**, never used for tuning, to check generalization. **ELI5**, 100 long-form question-answering examples.
- **Main score:** **MiniCheck**, a small fact-checking model that scores how well each sentence is supported by the document (0–100, higher = more faithful). A GPT-4 judge also gave a 1–5 rating.

They worked in two stages:
1. **Test each step alone** against the human labels to find the best setup for that step.
2. **Combine the best setups** into one pipeline and test it end to end.

---

## 5. Main findings

**1. DETECT: different models help; copies of one model don't.**
Two GPT-4o's or two Claude's did no better than one alone (at most +0.4). GPT-4o + Claude improved accuracy by +1.6 (MediaSum) and +2.5 (MeetingBank) over the best single model.

**2. Picking the best candidate (RERANK): debate helps, and GPT-4o + Claude was usually best.**

**3. CRITIQUE: a dedicated critique step matters a lot.**
Using DETECT's one-line reason as the critique was about 12 points worse than having a separate CRITIQUE step. RERANK beat GENERATE. Claude's critiques were the most accurate when the bad sentences were known, and they led to better fixes on the tuning data, so the recipe uses Claude for this step.

**4. REFINE: debate barely helps (+0.3).**
Once a model has a good critique, it can do the fix well on its own. GPT-4o was the best fixer. RERANK was chosen over GENERATE because it is about as good and cheaper.

**Overall rule:** debate works best when the step is a **choice** (yes/no, or "which candidate is best?"), not open-ended writing.

---

## 6. The recipe: MAMM-Refine

Take the best setup for each step:

```
DETECT   = GPT-4o + Claude debate
CRITIQUE = 2 Claude agents each write a critique, then vote on the better one (RERANK)
REFINE   = 2 GPT-4o agents each write a fixed summary, then vote on the better one (RERANK)
```

### End-to-end results (MiniCheck, higher = more faithful)

| | MediaSum | MeetingBank | UltraChat |
|---|---|---|---|
| Original summary | 74.4 | 82.1 | 77.6 |
| Refine only (1 GPT-4o) | 77.6 | **76.9** (worse!) | **75.8** (worse!) |
| Full pipeline, 1 GPT-4o per step | 79.2 | 86.6 | 80.5 |
| **MAMM-Refine** | **82.4** | **87.4** | **81.5** |

- MAMM-Refine scored highest on all three datasets.
- Asking a model to just "fix it" with no critique can make summaries **less** faithful.
- **Long-form QA, with supporting documents:** the score went from 76.7 to 82.0, again the best.
- **Long-form QA, without documents:** the simplest single-model setup did best. MAMM-Refine still beat the original answers (62.8 → 70.2) but came last among the refined versions. The recipe works best when there is a source to check against.

---

## 7. Other findings worth knowing

- **Most debates end immediately.** In one detection experiment, the agents agreed from the start on 751 of 813 sentences. When they didn't, accuracy was near coin-flip. Debate can't help when neither agent knows the answer.
- **A weak partner hurts.** The pair GPT-4o + small Llama-3.1-8B scored slightly *lower* than GPT-4o alone (detection 72.1 → 71.1; critique 95.1 → 93.8). When they disagreed, the small model usually gave in (about 82% of the time), but in the other ~18% it talked GPT-4o into its wrong answer. The paper concludes debate partners should be about equally strong.
- **Three agents.** Using three models (adding Gemini-1.5-Flash) at every step beat using two models at every step (MiniCheck 84.2 vs 83.5). It was close to the hand-tuned recipe (84.9), which was still the best. The paper suggests more agents may reduce the need to tune each step.

---

## 8. Limitations

**What the authors say:**
- Only faithfulness is measured, not readability or relevance.
- Scores are automatic; there was only a small human check.
- More steps and more agents cost more.

**What we noticed:**
- The test sets are small (120 examples per dataset; 100 for QA), and some gains are under 1 point.
- Everything depends on two closed models (GPT-4o, Claude-3.5). Claude-3.5-Sonnet has since been retired.
- Open-source models were barely tested (only one Llama-8B experiment). Only English data was used.

## 9. Future work

The paper has no future-work section. The open questions we see:
- Does the recipe work with **open-source models**?
- How do results change with **model size** or **number of agents**?
- Does it work on **other datasets**?

These are candidates for our extension.

---

## Cheat sheet

```
PROBLEM   LLM summaries contain facts not in the source (hallucinations).
FIX       DETECT bad sentences -> CRITIQUE them -> REFINE the summary.
IDEA      Let 2 LLMs debate at each step; try same-model vs different-model pairs.
FINDING   Debate helps on choices (yes/no, which candidate is best), not free writing.
          Different models help most for DETECT. Claude critiques best; GPT-4o fixes best.
RECIPE    DETECT = G+C | CRITIQUE = 2xC + RERANK | REFINE = 2xG + RERANK
RESULT    Most faithful on all 3 summary datasets and on QA with documents.
CAVEAT    Small test sets, closed models, costly, weak partners hurt.
```

---

## Notes for later (when we plan the reproduction)

You can skip this section for now.

**Per-step numbers to match (MediaSum / MeetingBank):**
- DETECT balanced accuracy: GPT-4o 72.1 / 76.5, Claude 72.7 / 77.7, G+C 74.3 / 80.2.
- REFINE, MiniCheck averaged over both: original 78.3, GPT-4o 84.6, 2xG + RERANK 84.9.

**Where the paper and code disagree:**
1. Section 4.5 cites gains of 2.8 / 0.8 / 1.0, but the table gives 2.8 / 1.6 / 0.8.
2. Appendix B.5 says the gain without documents is +6.3, but the table gives +7.4.
3. The rerank table's caption calls its columns "number of distractors" (wrong summaries mixed in), but the text calls the same columns "two candidates".
4. The 1–5 judge is called GPT-4 (`gpt-4-0125`) in the text but "GPT-4o Likert" in the table captions.
5. The REFINE comparison table (Tables 3 and 6) reports the same numbers as the final test results (MediaSum 82.4, MeetingBank 87.4), so that comparison is reported on test data. The paper doesn't say whether the REFINE choice itself was made on validation data.
6. **Important:** the authors' example script (`run_script.sh`) uses 2× GPT-4o for CRITIQUE and 2× `claude-3-sonnet` for REFINE. That's the reverse of the paper's recipe.
