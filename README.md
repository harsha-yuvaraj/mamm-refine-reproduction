# Reproducing and Extending MAMM-Refine with Small Open Models

CAI 5307 (NLP), Fall 2026. Harshavardan Yuvaraj and Van Dinh Le.

We reproduce [MAMM-Refine](https://aclanthology.org/2025.naacl-long.498/) (Wan et al., NAACL 2025)
with two small open models, Qwen3-8B and Gemma 4 12B, instead of GPT-4o and Claude:

- **Table 1:** DETECT, finding unfaithful summary sentences
- **Table 4:** end-to-end refinement (main rows)

Extensions:

- **X1:** is debate better than simple voting with the same number of model calls?
- **X2:** can a small fact-checker (MiniCheck) replace the second LLM in the debate?

Our code adapts the authors' code and prompts ([meetdavidwan/mammrefine](https://github.com/meetdavidwan/mammrefine)) to local 4-bit models.

## Quick start: rebuild all tables (CPU, about 1 minute)

All model outputs are in the repo, so no GPU is needed:

```bash
pip install matplotlib
python src/evaluate.py
```

This writes `results/detect_results.md` (all tables), `results/detect_metrics.json` and `results/debate_rounds.png`.

## Repository

| Path | Contents |
|---|---|
| `data/tofueval/` | The TofuEval test sets, MediaSum and MeetingBank, from the authors' repo (MIT license) |
| `data/debate_output_*/` | Outputs of notebooks 1 and 2. File 1 is each model alone, files 2 to 11 are the debate rounds |
| `notebooks/` | The 4 Kaggle notebooks that ran all experiments, numbered in run order |
| `src/` | Python code for detection, refinement, scoring and the tables (`evaluate.py`). Prompts and model loading are in `common.py` |
| `scripts/run_detect_experiments.sh` | All DETECT runs of notebook 3 for one dataset |
| `outputs/` | Outputs of notebooks 3 and 4, with run logs |
| `results/` | Tables and the plot made by `src/evaluate.py` |

## Rerun the experiments (Kaggle GPU)

Each notebook clones this repo and reads its data from it.

**Setup, for each notebook:**

1. On Kaggle, click *Create → New Notebook*, then *File → Import Notebook* and upload the `.ipynb` file from `notebooks/`.
2. In the right panel, set *Accelerator* to **GPU T4 x2** and turn **Internet on** (needs phone verification once).
3. Click *Add Input → Models* and add **Qwen 3** (Transformers, `8b`, version 1) and **Gemma 4** (Transformers, `gemma-4-12b-it`, version 2).

**Run in this order:**

| # | Notebook | Runs | Time (T4 x2) | Output |
|---|---|---|---|---|
| 1 | `1_single_models.ipynb` | Qwen alone and Gemma alone (Table 1) | ~4 h | `{dataset}_detect_{qwen,gemma}1.json` |
| 2 | `2_qwen_gemma_debate.ipynb` | Qwen + Gemma debate, up to 10 rounds (Table 1). Set `DATASET` and run it once for each dataset | | `{dataset}_detect_{qwen,gemma}{1..11}.json` |
| 3 | `3_detect_experiments.ipynb` | MiniCheck, 2xQwen and 2xGemma (Table 1), self-consistency (X1) and LLM vs MiniCheck debates (X2) | ~8 h | `outputs.zip` |
| 4 | `4_table4_ministral.ipynb` | Refinement and MiniCheck scores (Table 4), Ministral 3 8B alone (X1) | ~4 h | `outputs_table4_ministral.zip` |

- **Notebooks 1 and 2:** click *Run All*. The outputs are saved in `/kaggle/working/output/`.
- **Notebooks 3 and 4:** set `TEST = False`, then *Save Version → Save & Run All (Commit)*.
  Download the zip from the version's *Output* tab and unzip it into the repo root.
  For a quick check first, keep `TEST = True` and click *Run All*. It takes 20 to 25 minutes on a few documents.
- **Notebook 4** skips refinement and Ministral because their outputs are already in `outputs/`.
  To redo them, add this cell right after the cell that clones the repo: `!rm outputs/*/*_refine.json outputs/*/*_detect_ministral.json`
- Then rebuild the tables with `python src/evaluate.py`.
- Decoding is greedy (sampled runs use a fixed seed), so the same setup should give the same labels.
  Different GPUs or library versions can still change a few answers.

**Where each result comes from:**

| Notebook | Paper tables | Extensions |
|---|---|---|
| 1 | Table 1: Qwen and Gemma alone | X1: voting without discussion |
| 2 | Table 1: Qwen + Gemma debate | X1: answer changes during the debate |
| 3 | Table 1: MiniCheck, 2xQwen, 2xGemma | X1: self-consistency. X2: all runs |
| 4 | Table 4 | X1: Ministral alone and the 3-model vote |

### Without Kaggle

Notebooks 1 and 2 are Kaggle only. Notebooks 3 and 4 run on any machine with a GPU, from the repo root:

```bash
pip install -r requirements.txt
pip install --no-deps "minicheck @ git+https://github.com/Liyan06/MiniCheck.git@main"
# notebook 3
CUDA_VISIBLE_DEVICES=0 bash scripts/run_detect_experiments.sh mediasum
CUDA_VISIBLE_DEVICES=1 bash scripts/run_detect_experiments.sh meetingbank
# notebook 4, one dataset: Table 4 (needs 2 GPUs), MiniCheck scores, Ministral alone
python src/refine_pipeline.py --data data/tofueval/mediasum.json \
  --detect_single data/debate_output_mediasum/mediasum_detect_gemma1.json \
  --detect_mamm data/debate_output_mediasum/mediasum_detect_gemma11.json \
  --out outputs/mediasum/mediasum_refine.json
python src/score_summaries.py --refined outputs/mediasum/mediasum_refine.json \
  --out outputs/mediasum/mediasum_e2e_scores.json --no_alignscore
python src/detect.py --model ministral --data data/tofueval/mediasum.json \
  --out outputs/mediasum/mediasum_detect_ministral.json
python src/evaluate.py
```

`--model qwen` and `--model gemma` find the models attached on Kaggle, or download them with
`kagglehub`. A local model folder also works, for example `--model /path/to/Qwen3-8B`.

## Results

These are the main numbers. All tables, with 95% bootstrap intervals, are in [`results/detect_results.md`](results/detect_results.md).

**DETECT (Table 1).** Balanced accuracy (BACC) of the sentence labels. In the paper columns, Qwen rows are compared with GPT-4o and Gemma rows with Claude.

| System | MediaSum | Paper | MeetingBank | Paper |
|---|---|---|---|---|
| MiniCheck-Flan-T5-L | 72.8 | 72.8 | 69.8 | 69.8 |
| Qwen3-8B alone | 64.9 | 72.1 | 64.4 | 76.5 |
| Gemma 4 12B alone | 73.9 | 72.7 | 71.5 | 77.7 |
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

**Takeaways:**

- MiniCheck gets exactly the paper's numbers, so our data and BACC computation are set up the same way.
- Gemma 4 12B matches the paper's models on MediaSum and is about 6 points lower on MeetingBank. Qwen3-8B is 7 to 12 points lower.
- In the Qwen + Gemma debate, Qwen moves toward Gemma's answers, but the result stays within 1 point of Gemma alone.
- **X1:** flagging a sentence when either model flags it, with no discussion, is as good as the debate. The differences are −0.8 and −0.5 points, and both intervals include 0.
- **X2:** debating MiniCheck barely changes Gemma, by +0.6 and +0.0 points. Simply combining their flags gives our best results without debate, with only one LLM call per sentence.
- **Table 4:** both systems raise the MiniCheck score by 4 to 6 points. Unlike in the paper, MAMM-Refine is not better than Gemma alone, since the interval includes 0.
- One MeetingBank summary is empty in TofuEval and is skipped in Table 4.

## Changes from the authors' code

- We use local 4-bit (nf4) models instead of API calls, with thinking mode off and greedy decoding.
  Sampling (temperature 0.7, top-p 0.95) is used only for self-consistency and same-model debates.
- Every model call is cached on disk, so a crashed run resumes where it stopped.
- `critique_debate_initial.py` in the authors' repo fills a prompt without `agent_answers` and crashes. We use the matching `*_INITIAL_PROMPT`.
- The authors' repo has no evaluation code. BACC, bootstrap intervals and vote baselines are ours.
- In RERANK (Table 4), a tie left after the debate rounds goes to Gemma, the stronger detector.
- A few rewrites (6 of 141) start with the prompt's header line ("Summary of the above document on topic ...:"). The header is removed before scoring and in `refine_pipeline.py`.
