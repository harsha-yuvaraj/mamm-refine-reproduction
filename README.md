# Reproducing and Extending MAMM-Refine with Small Open Models

CAI 5307 (NLP), Fall 2026. Harshavardan Yuvaraj and Van Dinh Le.

We reproduce the DETECT results (Table 1) and part of the end-to-end results (Table 4) of
[MAMM-Refine](https://arxiv.org/abs/2503.15272) (Wan et al., NAACL 2025) with two small open
models, Qwen3-8B and Gemma 4 12B, instead of GPT-4o and Claude. We add two extensions:

- **X1:** is debate better than simple voting with the same number of model calls?
- **X2:** can a small fact-checker (MiniCheck) replace the second LLM in the debate?

Our code adapts the authors' code and prompts ([meetdavidwan/mammrefine](https://github.com/meetdavidwan/mammrefine)) to run local 4-bit models.

## Repository

| Path | Contents |
|---|---|
| `data/tofueval/` | TofuEval test sets (MediaSum 324 sentences, MeetingBank 328), from the authors' repo (MIT license) |
| `data/debate_output_*/` | Notebooks 1 and 2: Qwen and Gemma alone (file 1) and their debate rounds (files 2 to 11) |
| `src/common.py` | Authors' prompts, 4-bit model loader with a disk cache, parsing |
| `src/detect.py` | One model labels each summary sentence (greedy, or n samples) |
| `src/detect_debate.py` | Two-agent debate (same-model debates and X2) |
| `src/minicheck_detect.py` | MiniCheck-Flan-T5-Large as a detector |
| `src/refine_pipeline.py` | CRITIQUE and REFINE for the small Table 4 run |
| `src/score_summaries.py` | MiniCheck (and AlignScore) scores of refined summaries |
| `src/evaluate.py` | All tables (DETECT and Table 4), confidence intervals and the per-round plot (CPU) |
| `scripts/run_detect_experiments.sh` | All new DETECT runs for one dataset |
| `notebooks/` | The 4 Kaggle notebooks that ran all experiments, numbered in run order |
| `outputs/` | Outputs of notebooks 3 and 4: DETECT runs, refined summaries, their MiniCheck scores and run logs |
| `results/` | Tables and figures made by `src/evaluate.py` |

## Reproduce the tables (CPU, about 1 minute)

All model outputs are in the repo, so the tables can be rebuilt without a GPU:

```bash
pip install matplotlib
python src/evaluate.py
```

This writes `results/detect_results.md`, `results/detect_metrics.json` and `results/debate_rounds.png`.

## Rerun the experiments (GPU)

All experiments ran on Kaggle with two T4 GPUs. Each notebook clones this repo and reads its
inputs from it, so the notebooks can also be run on their own.

**Kaggle setup (for each notebook):**

1. On Kaggle, click *Create → New Notebook*, then *File → Import Notebook* and upload the `.ipynb` file from `notebooks/`.
2. In the right panel, set *Accelerator* to **GPU T4 x2** and turn **Internet on** (Kaggle asks for phone verification once).
3. Click *Add Input → Models* and add **Qwen 3** (Transformers, `8b`, version 1) and **Gemma 4** (Transformers, `gemma-4-12b-it`, version 2).

**Run in this order:**

| # | Notebook | What it runs | Time (T4 x2) | Output |
|---|---|---|---|---|
| 1 | `1_single_models.ipynb` | Qwen and Gemma alone label every sentence (Table 1). Click *Run All*. | ~4 h | `{dataset}_detect_{qwen,gemma}1.json`, same as in `data/debate_output_{dataset}/` |
| 2 | `2_qwen_gemma_debate.ipynb` | Qwen + Gemma debate, up to 10 rounds (Table 1). Set `DATASET`, *Run All*, repeat for the other dataset. | | `{dataset}_detect_{qwen,gemma}{1..11}.json`, same as in `data/debate_output_{dataset}/` |
| 3 | `3_detect_experiments.ipynb` | MiniCheck, 2xQwen and 2xGemma debates, self-consistency (Table 1, X1), LLM vs MiniCheck debates (X2) | ~4 h | `outputs.zip`, unzip into the repo root |
| 4 | `4_table4_ministral.ipynb` | Refine with Gemma alone and with Qwen + Gemma, MiniCheck scores (Table 4), Ministral 3 8B alone (X1) | ~4 h | `outputs_table4_ministral.zip`, unzip into the repo root |

Then rebuild the tables with `python src/evaluate.py`.

- Notebooks 3 and 4 have a quick check: keep `TEST = True` and click *Run All* (about 20 to 25 min,
  a few documents, results in `outputs_test/`). For the full run, set `TEST = False` and use
  *Save Version → Save & Run All (Commit)*, then download the zip from the version's *Output* tab.
- Notebook 4 skips refine and Ministral when their outputs are already in `outputs/`. With the
  committed outputs, a full run only redoes the MiniCheck scores. To redo everything, delete
  `outputs/*/*_refine.json` and `outputs/*/*_detect_ministral.json` in the clone first.
- Decoding is greedy (sampled runs use a fixed seed), so a rerun on the same setup should give the
  same labels. Different GPUs or library versions can still change a few answers.

### Where each result comes from

| Result | Notebook | Files |
|---|---|---|
| Table 1: Qwen alone, Gemma alone; X1: voting without discussion | 1 | `data/debate_output_{dataset}/*_detect_{qwen,gemma}1.json` |
| Table 1: Qwen + Gemma debate; X1: answer changes during debate | 2 | `data/debate_output_{dataset}/*_detect_{qwen,gemma}{2..11}.json` |
| Table 1: MiniCheck, 2xQwen, 2xGemma | 3 | `outputs/{dataset}/*_detect_minicheck.json`, `*_2x{qwen,gemma}_*.json` |
| X1: self-consistency | 3 | `outputs/{dataset}/*_detect_{qwen,gemma}_s{1,2,3}.json` |
| X1: Ministral alone, 3-model vote | 4 | `outputs/{dataset}/*_detect_ministral.json` |
| X2: LLM vs MiniCheck debate | 3 | `outputs/{dataset}/*_x2{qwen,gemma}_*.json` |
| Table 4 | 4 | `outputs/{dataset}/*_refine.json`, `*_e2e_scores.json` |
| All tables, intervals, plot | `src/evaluate.py` | `results/` |

### Without Kaggle

Notebooks 1 and 2 are Kaggle only. The steps of notebooks 3 and 4 run on any machine with a GPU, from the repo root:

```bash
pip install -r requirements.txt
pip install --no-deps "minicheck @ git+https://github.com/Liyan06/MiniCheck.git@main"
CUDA_VISIBLE_DEVICES=0 bash scripts/run_detect_experiments.sh mediasum
CUDA_VISIBLE_DEVICES=1 bash scripts/run_detect_experiments.sh meetingbank
# Table 4 for one dataset (needs 2 GPUs), then its MiniCheck scores
python src/refine_pipeline.py --data data/tofueval/mediasum.json \
  --detect_single data/debate_output_mediasum/mediasum_detect_gemma1.json \
  --detect_mamm data/debate_output_mediasum/mediasum_detect_gemma11.json \
  --out outputs/mediasum/mediasum_refine.json
python src/score_summaries.py --refined outputs/mediasum/mediasum_refine.json \
  --out outputs/mediasum/mediasum_e2e_scores.json --no_alignscore
# Ministral alone
python src/detect.py --model ministral --data data/tofueval/mediasum.json \
  --out outputs/mediasum/mediasum_detect_ministral.json
python src/evaluate.py
```

`--model qwen` and `--model gemma` find the models attached on Kaggle, or download them with
`kagglehub`. A local model folder also works, for example `--model /path/to/Qwen3-8B`.

## Results

Main numbers below. The full tables (95% bootstrap intervals, vote rules, flips during debate,
BACC per round) are in [`results/detect_results.md`](results/detect_results.md).

**DETECT (Table 1).** Balanced accuracy (BACC) of sentence-level labels. The paper columns are
GPT-4o for our Qwen rows and Claude for our Gemma rows.

| System | MediaSum | Paper | MeetingBank | Paper |
|---|---|---|---|---|
| MiniCheck-Flan-T5-L | 72.8 | 72.8 | 69.8 | 69.8 |
| Qwen3-8B alone (paper: GPT-4o) | 64.9 | 72.1 | 64.4 | 76.5 |
| Gemma 4 12B alone (paper: Claude) | 73.9 | 72.7 | 71.5 | 77.7 |
| 2xQwen debate | 64.9 | 72.5 | 65.1 | 75.5 |
| 2xGemma debate | 77.4 | 72.5 | 72.5 | 76.1 |
| Qwen + Gemma debate (Qwen final) | 73.9 | 74.3 | 71.5 | 80.2 |
| Qwen + Gemma debate (Gemma final) | 74.8 | | 70.6 | |

**Extensions.** LLM calls per sentence are given as MediaSum / MeetingBank.

| System | LLM calls / sentence | MediaSum | MeetingBank |
|---|---|---|---|
| Qwen + Gemma debate (Gemma final) | 2.7 / 2.5 | 74.8 | 70.6 |
| X1: either model flags (Qwen, Gemma), no discussion | 2 | 75.6 | 71.1 |
| X1: Gemma self-consistency (3 samples, majority) | 3 | 74.1 | 72.5 |
| X1: Ministral 3 8B alone | 1 | 68.0 | 65.8 |
| X1: 3-model majority vote (Qwen, Gemma, Ministral) | 3 | 68.0 | 67.9 |
| X2: Gemma debates MiniCheck (Gemma final) | 2.7 / 2.3 | 74.5 | 71.5 |
| X2: Gemma or MiniCheck flags, no discussion | 1 | 75.9 | 73.0 |

**End-to-end refinement (Table 4).** MiniCheck score (x100) of the final summaries.

| System | MediaSum (120) | MeetingBank (119) |
|---|---|---|
| Original summary | 72.3 | 79.1 |
| Gemma alone (detect, critique, refine) | 78.5 | 84.6 |
| MAMM-Refine (Qwen + Gemma) | 76.9 | 83.5 |
| MAMM − Gemma alone (95% CI) | −1.5 [−4.1, +0.7] | −1.0 [−3.2, +0.7] |

Takeaways:

- MiniCheck matches the paper exactly, so the data and the BACC computation are set up the same way.
- Gemma 4 12B matches the paper's API models on MediaSum but is about 6 points lower on MeetingBank.
  Qwen3-8B is 7 to 12 points lower.
- In the Qwen + Gemma debate, Qwen moves toward Gemma's answers (MediaSum 64.9 to 73.9), but the
  result is within 1 point of Gemma alone on both datasets.
- **X1:** flagging a sentence when either model flags it, with no discussion, is as good as the
  debate (paired difference −0.8 and −0.5, both intervals include 0).
- **X2:** debating MiniCheck barely changes Gemma (+0.6 and +0.0). Simply combining their flags gives
  our best results without debate at one LLM call per sentence.
- **Table 4:** both systems raise the MiniCheck score by 4 to 6 points. Unlike the paper, MAMM-Refine
  is not better than Gemma alone (the interval includes 0).
- One MeetingBank summary is empty in TofuEval and is skipped in Table 4.

## Changes from the authors' code

- API calls replaced by local 4-bit (nf4) models with thinking mode off and greedy decoding.
  Sampling (temperature 0.7, top-p 0.95) is used only for self-consistency and same-model debates.
- Every model call is cached on disk, so a crashed run resumes where it stopped.
- `critique_debate_initial.py` in the authors' repo fills a prompt without `agent_answers` and
  crashes. We use the matching `*_INITIAL_PROMPT`.
- The authors' repo has no evaluation code. BACC, bootstrap intervals and vote baselines are ours.
- In RERANK (Table 4), a tie that remains after the debate rounds goes to Gemma, the stronger detector.
- A few rewrites (6 of 141) start with the prompt's header line ("Summary of the above document
  on topic ...:"). The header is removed before scoring and in `refine_pipeline.py`.
