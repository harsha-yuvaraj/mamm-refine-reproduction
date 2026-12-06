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
| `data/debate_output_*/` | Phase 1 runs: Qwen and Gemma alone (file 1) and their debate rounds (files 2 to 11) |
| `src/common.py` | Authors' prompts, 4-bit model loader with a disk cache, parsing |
| `src/detect.py` | One model labels each summary sentence (greedy, or n samples) |
| `src/detect_debate.py` | Two-agent debate (same-model debates and X2) |
| `src/minicheck_detect.py` | MiniCheck-Flan-T5-Large as a detector |
| `src/refine_pipeline.py` | CRITIQUE and REFINE for the small Table 4 run |
| `src/score_summaries.py` | MiniCheck (and AlignScore) scores of refined summaries |
| `src/evaluate.py` | All tables (DETECT and Table 4), confidence intervals and the per-round plot (CPU) |
| `scripts/run_detect_experiments.sh` | All new DETECT runs for one dataset |
| `notebooks/` | Kaggle notebooks that run the scripts |
| `phase 1/` | Phase 1 notebooks (single models and the Qwen + Gemma debate) |
| `outputs/` | Raw outputs of the new runs |
| `results/` | Tables and figures made by `src/evaluate.py` |

## Reproduce the tables (CPU, about 1 minute)

All model outputs are in the repo, so the tables can be rebuilt without a GPU:

```bash
pip install matplotlib
python src/evaluate.py
```

This writes `results/detect_results.md`, `results/detect_metrics.json` and `results/debate_rounds.png`.

## Rerun the experiments (GPU)

We used Kaggle with **GPU T4 x2** and Internet on. Attach two models to the notebook: Qwen 3
(Transformers, `8b`) and Gemma 4 (Transformers, `gemma-4-12b-it`).

1. **DETECT experiments (Table 1, X1, X2):** run `notebooks/kaggle_detect_experiments.ipynb`.
   Set `TEST = True` for a 20-minute check on 2 documents, or `TEST = False` for the full run (about 4 hours).
2. **End-to-end (Table 4) and Ministral (X1):** run `notebooks/kaggle_table4_ministral.ipynb`.
   It refines all summaries with Gemma alone and with Qwen + Gemma, scores them with MiniCheck,
   then runs Ministral 3 8B alone (downloaded from Hugging Face, 17 GB).
   Set `TEST = True` for a 25-minute check, or `TEST = False` for the full run (about 4 hours).
   Refine and Ministral are skipped when their outputs are already in `outputs/`, so with the
   committed outputs a full rerun (`TEST = False`) only redoes the MiniCheck scores.

On another machine with a GPU, the same steps run from the repo root:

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

TBD

## Changes from the authors' code

- API calls replaced by local 4-bit (nf4) models with thinking mode off and greedy decoding.
  Sampling (temperature 0.7, top-p 0.95) is used only for self-consistency and same-model debates.
- Every model call is cached on disk, so a crashed run resumes where it stopped.
- `critique_debate_initial.py` in the authors' repo fills a prompt without `agent_answers` and
  crashes. We use the matching `*_INITIAL_PROMPT`.
- The authors' repo has no evaluation code. BACC, bootstrap intervals and vote baselines are ours.
