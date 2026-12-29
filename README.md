# GuaraTune

<p align="center">
  <strong>Framework to build the LLMs of the <a href="https://guarania.org" >GuaranIA</a> project.</strong>
</p>

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#installation">Installation</a> •
   <a href="#quick-start-recommended">Quick start</a> •
   <a href="#1-data-preparation">Data preparation</a> •
   <a href="#2-continued-pre-training-cpt">Continued pre-training (CPT)</a> •
   <a href="#3-evaluation">Evaluation</a> •
   <a href="#citation">Citation</a>
</p>

---

## Overview

This repository contains the code, data, and configurations developed to
conduct both full and LoRA **continued pre-training (CPT)** of state-of-the-art 
open-source base models (check [supported models](#supported-models)) on the 
[Kuatia](https://huggingface.co/datasets/guaran-ia/kuatia) corpus, which is 
a Guarani/Jopara-based corpus created by the [GuaranIA](https://guarania.org) project.

### Pipeline

The full training pipeline consists of four steps:

1. Data preparation
2. CPT execution
3. Model evaluation
4. Performance analysis

Before starting, follow the installation instructions below.

### Supported Models

Currently, the framework supports the training and evaluation of the following 
Gemma 4 variants. 

| Model                        | Parameters | Requiered GPU Memory |
| ---------------------------- | ---------- | ------------------ | 
| google/gemma-3-4B            | 4B         | ~55 GB (bf16)      |
| google/gemma-4-E2B           | 5B (active 2B)         | ~55 GB (bf16)      |
| google/gemma-4-E4B           | 8B (active 4B)         | ~80 GB (bf16)      |
| google/gemma-4-12B           | 12B        | ~93 GB (bf16)*     |

* Text-only CPT, freezing audio and vision.

> [!Note]
> New models can be added by following the instructions described in 
> [configs/train/README.md](configs/train/README.md).

## Installation

> [!Note]
> The supported runtime is Python 3.12 on Linux with an NVIDIA GPU. The provided GPU
> dependency file targets CUDA 12.8. Install the matching PyTorch wheel set for a
> different CUDA version or platform before installing the project lock. The pipeline
> script requires Bash 4.3 or later; verify it with `bash --version`.

1. Create and activate a fresh Python 3.12 environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

2. Install the CUDA 12.8 PyTorch build:

```bash
python -m pip install -r requirements-gpu-cu128.txt
```

> [!Important]
> Do not use `requirements-gpu-cu128.txt` on macOS or a CPU-only environment. Use the
> [PyTorch installation selector](https://pytorch.org/get-started/locally/) to install
> a compatible wheel set, then continue with the next step.

3. Install the pinned runtime lock:

```bash
python -m pip install -r requirements.txt
```

4. Install development tooling when changing the project:

```bash
python -m pip install -r requirements-dev.txt
```

5. Rename the file `.env.sample` to `.env` and set local secrets:

```bash
HF_TOKEN=...
WANDB_API_KEY=...
```

6. Verify the environment:

```bash
python -m src.check_environment --require-cuda
```

For full-parameter multi-GPU runs that enable DeepSpeed in a training matrix, install
DeepSpeed separately on the GPU VM:

```bash
python -m pip install deepspeed
```

### Dependency Reproducibility

`requirements.in` is the human-maintained list of direct runtime dependencies.
`requirements.txt` is its generated, fully pinned lock. `requirements-dev.in` and
`requirements-dev.txt` extend that lock with development tools. The CUDA-specific
PyTorch packages are intentionally kept in `requirements-gpu-cu128.txt`, because
their wheel index and build tags depend on the target platform.

After changing a `.in` file, regenerate both locks from a development environment:

```bash
python scripts/compile_requirements.py
```

The lock compiler uses `pip-tools==7.5.2` and `pip<26`, as pinned in
`requirements-dev.in`. Do not edit generated `.txt` lock files by hand.

### LlamaFactory and LM-Eval

Training employs [LlamaFactory](https://github.com/hiyouga/LlamaFactory) while the
evaluation is based on [LM-Eval](https://github.com/EleutherAI/lm-evaluation-harness).
The pip dependency locks pin both upstream frameworks and their Python dependencies.

| Upstream project | Pinned commit | Role |
| --- | --- | --- |
| [LlamaFactory](https://github.com/hiyouga/LlamaFactory) | [`ef2d8f9`](https://github.com/hiyouga/LlamaFactory/commit/ef2d8f9da66ef13378dc8068dabc99cfe89a9736) | Continued pre-training |
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | [`f4d4b3d`](https://github.com/EleutherAI/lm-evaluation-harness/commit/f4d4b3de3ee6741a7151a9fe74945ee515262f4c) | Model evaluation |

## Quick start (recommended)

Run the full CPT pipeline, including data checks, CPT config generation, training, 
evaluation, and result analysis, by executing the following command

```bash
scripts/run_pipeline.sh --model <model_key>
```

### CLI reference

| Argument | Default | Mandatory | Description |
| --- | --- | --- | --- |
| `--model MODEL_KEY` | --- | Yes | Model key declared in `configs/train/*_cpt_matrix.yaml` (e.g., gemma4_4b). |
| `--profile PROFILE` | `experiments` | No | Training and evaluation profile to generate and run. |
| `--data DATA_CONFIG` | All data configurations | No | Data configuration to run, for example `C1` or `C1_kuatia`. Repeat to run multiple data configurations. |
| `--corpus DATA_CONFIG` | All data configurations | No | Alias for `--data`. |
| `--config DATA_CONFIG` | All data configurations | No | Alias for `--data`. |
| `--data-config-file PATH` | `configs/data/gemma4_cpt.yaml` | No | Data preparation config file used to resolve corpora and prepare missing data artifacts. |
| `--method METHOD` | All CPT methods | No | CPT method to run. Supported forms include `full`, `lora`, `lora64`, `lora_r64`, `lora:64`, and quoted forms such as `"lora 64"`. Repeat to run multiple methods. |
| `--eval-matrix PATH` | Auto-detected by model key | No | Evaluation matrix file. When omitted, the script finds the matrix in `configs/evaluation/*_eval_matrix.yaml` whose `model.key` matches `--model`. |
| `--eval-suite SUITE` | All evaluation suites | No | Evaluation suite to run, for example `perplexity` or `global_mmlu_lite`. Repeat to run multiple suites. |
| `--no-eval-base` | `False` | No | Exclude base-model evaluations from the selected evaluation configs. |
| `--skip-evaluation` | `False` | No | Skip evaluation config generation and execution. |
| `--skip-analysis` | `False` | No | Skip evaluation result analysis. |
| `--benchmark-language LANG` | `all` | No | Benchmark language for the comparison table produced by `src.analyze_eval_results`. Supported values are defined by that script. |
| `--env-file PATH` | `.env` | No | Local secret env file forwarded to training through `src.train_config`. |
| `--cleanup-checkpoints BOOL` | `true` | No | Remove checkpoint directories after each successful training run; retain the final root model. |
| `--cleanup-optimizers BOOL` | `true` | No | Pass optimizer cleanup setting to `src.train_config`. |
| `--force-data-prep` | `False` | No | Run data preparation even if required artifacts already exist. |
| `--no-overwrite` | `False` | No | Do not overwrite generated training or evaluation configs during preparation. |
| `--dry-run` | `False` | No | Print selected training configs without launching training, evaluation, or analysis. |
| `-h`, `--help` | `False` | No | Show script help and exit. |

### Examples

To run only selected configurations:

```bash
scripts/run_pipeline.sh --model <model_key> --data C1 --method full
scripts/run_pipeline.sh --model <model_key> --data C1 --data C2 --method lora64 --method lora512
scripts/run_pipeline.sh --model <model_key> --data C1 --data C2 --method lora64 --method lora512
scripts/run_pipeline.sh --model <model_key> --data C1 --method full --eval-suite perplexity
```

## Step by step execution

If a greater control over each step of the pipeline is preferred, the pipeline 
can also be run step by step.

### 1. Data preparation

To prevent training and validation leakage, the pipeline loads Kuatia's `compiled_full` subset and reads its records across the upstream splits. Project-level source assignments in `data/kuatia_config.yaml` determine how each corpus is assigned because some upstream split labels are incorrect. Kuatia 2.0's `nature` field determines whether each document is natural or synthetic. Test, instruction, and excluded sources are not added to CPT corpora. See the [Kuatia dataset card](https://huggingface.co/datasets/guaran-ia/kuatia) for its subset and metadata description.

To avoid "catastrophic forgetting" where the model forgets its old knowledge as 
it learns new things, CPT is proposed to be conducted through several data mixture
configurations that combine Guarani with Spanish and English. The refined
[English FineWeb-Edu](https://huggingface.co/datasets/guaran-ia/fineweb-edu-refined)
and [Spanish FineWeb-Edu](https://huggingface.co/datasets/guaran-ia/fineweb-edu-es-refined)
variants are used in the training mixtures below.

- `C1_kuatia`: Kuatia.
- `C2_kuatia_no_synthetic`: Kuatia but excluding synthetic documents.
- `C3_kuatia_es20`: `C1` plus Spanish FineWeb-Edu at 20% of `C1` tokens.
- `C4_kuatia_no_synthetic_es20`: `C2` plus Spanish FineWeb-Edu at 20% of `C2` tokens.
- `C5_kuatia_en20`: `C1` plus English FineWeb-Edu at 20% of `C1` tokens.
- `C6_kuatia_no_synthetic_en20`: `C2` plus English FineWeb-Edu at 20% of `C2` tokens.
- `C7_kuatia_es10_en10`: `C1` plus Spanish FineWeb-Edu at 10% and English FineWeb-Edu at 10% of `C1` tokens.
- `C8_kuatia_no_synthetic_es10_en10`: `C2` plus Spanish FineWeb-Edu at 10% and English FineWeb-Edu at 10% of `C2` tokens.

FineWeb-Edu samples, both English and Spanish, are fixed, seeded, full-document samples. 
The configured percentages are approximate token proportions: the sampler keeps complete 
documents and stops after reaching the requested proportion, so the final token count can 
be slightly above the requested amount. Train and validation FineWeb-Edu selections are 
stored separately so the same selected document is not used in both splits.
Before sampling FineWeb selections, preparation scans each configured source and
reports its usable document, word, and tokenizer-token totals. It fails if the
combined train and validation token quotas cannot be met.

> [!IMPORTANT]  
> The data preparation procedure is config-backed and can be executed by running 
> the following command:

```bash
python -m src.prepare_data --config configs/data/gemma4_cpt.yaml --overwrite
```

This writes:

- `data/train/C1_kuatia.jsonl`
- `data/train/C2_kuatia_no_synthetic.jsonl`
- `data/train/C3_kuatia_es20.jsonl`
- `data/train/C4_kuatia_no_synthetic_es20.jsonl`
- `data/train/C5_kuatia_en20.jsonl`
- `data/train/C6_kuatia_no_synthetic_en20.jsonl`
- `data/train/C7_kuatia_es10_en10.jsonl`
- `data/train/C8_kuatia_no_synthetic_es10_en10.jsonl`
- `data/validation/C1_kuatia.jsonl`
- `data/validation/C2_kuatia_no_synthetic.jsonl`
- `data/validation/C3_kuatia_es20.jsonl`
- `data/validation/C4_kuatia_no_synthetic_es20.jsonl`
- `data/validation/C5_kuatia_en20.jsonl`
- `data/validation/C6_kuatia_no_synthetic_en20.jsonl`
- `data/validation/C7_kuatia_es10_en10.jsonl`
- `data/validation/C8_kuatia_no_synthetic_es10_en10.jsonl`
- `data/source_revisions.lock.json`
- `data/selections/*.selection.jsonl.gz`
- `data/manifests/*.manifest.json`
- `data/dataset_info.json`

Each final corpus is split into a training file under `data/train/` and a validation 
file under `data/validation/`. The source revision lock records the exact Hugging Face 
dataset commits used by a preparation run. Generated manifest files include the 
config path plus train/validation corpus and component accounting for each generated 
JSONL file.

> [!NOTE]
> Token counts are computed with the tokenizer configured in `configs/data/gemma4_cpt.yaml`.

#### CLI reference

| Argument | Default | Mandatory | Description |
| --- | --- | --- | --- |
| `--output-dir` | `None` | No | Override the output directory defined in the data config. |
| `--overwrite` | `False` | No | Replace existing generated data artifacts. |
| `--env-file` | `.env` | No | Load Hugging Face credentials for gated datasets; existing process variables take precedence. |
| `--preflight-only` | `False` | No | Print source and corpus metadata and exit without writing artifacts. |

#### Add new datasets

New datasets can be added to the pre-defined data mixture configuration by following 
the instructions in [data/README.md](data/README.md). Also, a totally new data 
configuration can be included by implementing the steps listed in 
[configs/data/README.md](configs/data/README.md).

### 2. Continued Pre-Training (CPT)

> [!Important]
> To prepare CPT, generate the training configurations from the target model matrix by running:

```bash
python -m src.generate_train_configs --model <model_key> --overwrite
```

This creates:

- `configs/train/generated/smoke/<model_key>/*.yaml`
- `configs/train/generated/experiments/<model_key>/*.yaml`


The smoke profile contains one short LoRA run on `C1_kuatia`, while the experiments profile contains:
- full-parameter CPT over `C1_kuatia` through `C8_kuatia_no_synthetic_es10_en10`
- LoRA CPT over the same corpora with ranks `64`, `128`, `256`, and `512`

> [!Note]
> Training configs report to [Weights & Biases](https://wandb.ai) by default through 
> `report_to: wandb`. W&B defaults live in the matrix `reporting` block and are 
> generated into `configs/train/generated/wandb.env`. The project is intentionally 
> broad, while `WANDB_RUN_GROUP` separates model families. Set `WANDB_API_KEY` in 
> `.env` to authenticate into Weights & Biases before training. Override `WANDB_ENV_FILE` 
> to use a different env file. Use `WANDB_MODE=offline` for disconnected runs, 
> then sync later with `wandb sync`.

##### CLI reference

| Argument | Default | Mandatory | Description |
| --- | --- | --- | --- |
| `--model` | --- | Yes | Model key (e.g., gemma4_4b) whose training matrix is stored in `configs/train`. |
| `--profile` | All profiles | No | Profile to generate. Repeat the argument to generate multiple profiles. |
| `--overwrite` | `False` | No | Replace existing generated YAML files and W&B environment file. |

>[!Note]
>New training configurations can be added by following the instructions presented 
>in [configs/train/README.md](configs/train/README.md).

#### Run CPT from profile

After preparing the CPT configuration, CPT experiments can be run by model-scoped 
profile. 

> [!Important]
> To execute an entire profile for one model, run

```bash
python -m src.train_profile experiments --model <model_key>
```

Generated profile runs can skip specific configs by indicating the: 

- Filename stem

```bash
python -m src.train_profile experiments --model <model_key> --exclude <model_key>_full_C1_kuatia
```

- Filename

```bash
python -m src.train_profile experiments --model <model_key> --exclude <model_key>_full_C1_kuatia.yaml
```

- Full path

```bash
python -m src.train_profile experiments --model <model_key> --exclude configs/train/generated/experiments/<model_key>/<model_key>_full_C1_kuatia.yaml
```

- Glob pattern:

```bash
python -m src.train_profile experiments --model <model_key> --exclude '<model_key>_full_*'
```

##### CLI reference

| Argument | Default | Mandatory | Description |
| --- | --- | --- | --- |
| `profile` | `experiments` | No | Generated training profile to run. |
| `--model` | `None` | No | Model key to run inside the generated profile, for example `gemma4_4b`. |
| `--env-file` | `.env` | No | Local secret environment file forwarded to each training run. |
| `--exclude` | None | No | Config filename, stem, path, or glob pattern to skip. Repeat for multiple exclusions. |
| `--cleanup-checkpoints BOOL` | `true` | No | Remove checkpoint directories after each successful training run; retain the final root model. |
| `--cleanup-optimizers` | `True` | No | Remove `optimizer.pt` files after each training run to save disk space. |

>[!Note]
>Training wrappers remove `checkpoint-N` directories by default only after the
>training process exits successfully. Failed or interrupted runs retain their
>checkpoints for recovery. The final model, tokenizer, configuration, and results
>in the run's root directory are preserved. To retain checkpoints with their optimizer state, 
>pass both `--cleanup-checkpoints false --cleanup-optimizers false` to `src.train_config`,
>`src.train_profile`, or `scripts/run_pipeline.sh`. Using only
>`--cleanup-checkpoints false` retains checkpoint directories but still applies
>the existing optimizer cleanup.

#### Run CPT from config

Alternatively, an individual CPT experiment can be run by executing:

```bash
python -m src.train_config configs/train/generated/experiments/<model_key>/<model_key>_full_C1_kuatia.yaml
```

Also run a group of configs by passing a quoted glob pattern:

```bash
python -m src.train_config 'configs/train/generated/experiments/<model_key>/<model_key>_lora_r64_*'
```

##### CLI reference

| Argument | Default | Mandatory | Description |
| --- | --- | --- | --- |
| `config_patterns` | --- | Yes | One or more generated LLaMA Factory training config paths or glob patterns. |
| `--env-file` | `.env` | No | Local secret environment file containing values such as `HF_TOKEN` and `WANDB_API_KEY`. |
| `--cleanup-checkpoints BOOL` | `true` | No | Remove checkpoint directories after each successful training run; retain the final root model. |
| `--cleanup-optimizers` | `True` | No | Remove `optimizer.pt` files after training completes to save disk space. |

> [!Tip]
> For multi-GPU or DeepSpeed runs, set the LLaMA Factory torchrun environment 
> variables before launching: `CUDA_VISIBLE_DEVICES=0,1,2,3 FORCE_TORCHRUN=1`

> [!Note]
> Tune the target model matrix under `configs/train/` for the actual VM memory 
> before long runs. Set `model.cutoff_len` as the model-level default, or override 
> it per method with `defaults.full.cutoff_len` or `defaults.lora.cutoff_len`. The 
> other likely knobs are `gradient_accumulation_steps`, `flash_attn`, `deepspeed`, 
> and the full/LoRA learning rates.

### 3. Evaluation

The framework evaluates models using state-of-the-art benchmarks across diverse tasks. 
Assessment not only includes Guarani but also Spanish--important because Jopara, 
a widely used Guarani variant, blends Guarani and Spanish--and English to preserve 
the model's multilingual capabilities. The table below lists each benchmark, 
its language (GN = Guarani, ES = Spanish, EN = English), the capability it 
assesses, and the metric used in the evaluation.

| Benchmark | Language | Capacity | Task | Metric |
| --- | --- | --- | --- | --- |
| Belele | [GN](https://huggingface.co/datasets/facebook/belebele/viewer/grn_Latn), [EN](https://huggingface.co/datasets/facebook/belebele/viewer/eng_Latn), [ES](https://huggingface.co/datasets/facebook/belebele/viewer/spa_Latn) | Reading comprenhension | Multiple-choice QA | Accuracy |
| MultiWiki-QA | [GN](https://huggingface.co/datasets/alexandrainst/multi-wiki-qa/viewer/gn), [EN](https://huggingface.co/datasets/alexandrainst/multi-wiki-qa/viewer/en), [ES](https://huggingface.co/datasets/alexandrainst/multi-wiki-qa/viewer/es) | Reading comprenhension | Generation | F1, Exact match |
| Flores+ | [GN](https://huggingface.co/datasets/openlanguagedata/flores_plus/viewer/gug_Latn/dev), [EN](https://huggingface.co/datasets/openlanguagedata/flores_plus/viewer/eng_Latn/dev), [ES](https://huggingface.co/datasets/openlanguagedata/flores_plus/viewer/spa_Latn/dev) | Translation | Generation | BLEU, chrf++ |
| Global MMLU Lite | [GN](https://huggingface.co/datasets/guaran-ia/gn-global-mmlu-lite), [EN](https://huggingface.co/datasets/CohereLabs/Global-MMLU-Lite/viewer/en/test), [ES](https://huggingface.co/datasets/CohereLabs/Global-MMLU-Lite/viewer/es/test) | General knowledge | Multiple-choice QA | Accuracy |
| INCLUDE 2.0 | [GN](https://huggingface.co/datasets/epfl-nlp/include-2.0/viewer/guarani), [ES](https://huggingface.co/datasets/epfl-nlp/include-2.0/viewer/spanish) | Regional and global knowledge | Multiple-choice QA | Exact match (strict and tolerant) |
| MGSM | [GN](https://huggingface.co/datasets/guaran-ia/gn-mgsm), [EN](https://huggingface.co/datasets/juletxara/mgsm/viewer/en/test), [ES](https://huggingface.co/datasets/juletxara/mgsm/viewer/es/test) | Specialized reasoning (mathematics) | Generation| Exact match |
| WNLI | [GN](https://huggingface.co/datasets/guaran-ia/gn-wnli), [EN](https://huggingface.co/datasets/nyu-mll/glue/viewer/wnli/test), [ES](https://huggingface.co/datasets/PlanTL-GOB-ES/wnli-es/blob/main/wnli-test-shuffled-es.csv) | Common sense & inference | Multiple-choice QA | Accuracy |
| PIQA | [GN](https://huggingface.co/datasets/guaran-ia/gn-piqa), [EN](https://huggingface.co/datasets/mrlbenchmarks/global-piqa-nonparallel/viewer/eng_latn), [ES](https://huggingface.co/datasets/mrlbenchmarks/global-piqa-nonparallel/viewer/spa_latn_spai) | Common sense & inference | Multiple-choice QA | Normalized accuracy | 
| TruthfulQA-MC1 | [GN](https://huggingface.co/datasets/guaran-ia/gn-truthfulqa), [EN](https://huggingface.co/datasets/HiTZ/truthfulqa-multi/viewer/en/validation), [ES](https://huggingface.co/datasets/HiTZ/truthfulqa-multi/viewer/es/validation) | Truthfulness and factuality | Multiple-choice QA | Accuracy |
| ARC Easy | [EN](https://huggingface.co/datasets/allenai/ai2_arc/viewer/ARC-Easy/validation), [ES](https://huggingface.co/datasets/BSC-LT/arc_es/viewer/ARC_Easy_es) | Specialized reasoning (science) | Multiple-choice QA | Normalized accuracy |
| ARC Challenge | [EN](https://huggingface.co/datasets/allenai/ai2_arc/viewer/ARC-Challenge/validation), [ES](https://huggingface.co/datasets/BSC-LT/arc_es/viewer/ARC_Challenge_es) | Specialized reasoning (science) | Multiple-choice QA | Normalized accuracy |
| GPQA (main) | [EN](https://huggingface.co/datasets/Idavidrein/gpqa/viewer/gpqa_main), [ES](https://huggingface.co/datasets/ellamind/gpqa-multilingual/viewer/spa) | Specialized reasoning (biology, physics, chemistry) | Multiple-choice QA | Accuracy |
| XStoryCloze | [EN](https://huggingface.co/datasets/juletxara/xstory_cloze/viewer/en/eval), [ES](https://huggingface.co/datasets/juletxara/xstory_cloze/viewer/es/eval) | Common sense & inference | Multiple-choice QA | Accuracy |
| HellaSwag | [EN](https://huggingface.co/datasets/Rowan/hellaswag/viewer/default/validation), [ES](https://huggingface.co/datasets/alvarobartt/hellaswag-okapi-eval-es) | Common sense & inference | Multiple-choice QA | Normalized accuracy | 
| COPA | [EN](https://huggingface.co/datasets/aps/super_glue/viewer/copa/validation), [ES](https://huggingface.co/datasets/BSC-LT/COPA-es) | Causal reasoning | Multiple-choice QA | Accuracy |

For the Spanish INCLUDE 2.0 evaluation, only test documents whose `country` field
is exactly `Paraguay` are scored. The Guarani INCLUDE 2.0 evaluation continues to
use all documents in its test split.

>[!Note]
>Guarani Global MMLU Lite, MGSM, and WNLI use local files under `data/evaluation`
>when available. If those files are absent, evaluation loads the matching
>[Global MMLU Lite](https://huggingface.co/datasets/guaran-ia/gn-global-mmlu-lite),
>[MGSM](https://huggingface.co/datasets/guaran-ia/gn-mgsm), [PIQA](https://huggingface.co/datasets/guaran-ia/gn-piqa), and [WNLI](https://huggingface.co/datasets/guaran-ia/gn-wnli) repositories.

Guarani TruthfulQA-MC1 uses six examples from its `train` split and scores on
`validation`. If `train` is missing or has fewer than six examples, evaluation
randomly samples the shortfall from `validation`, stores the selected rows in
`outputs/evaluation/cache/fewshot_selections/guarani_truthfulqa_mc1.json`, and
reuses that sample in later runs. Fallback examples are excluded from scoring.
Remove the manifest to draw a new sample.

Complementing the evaluations conducted with the mentioned benchkmarks, the framework
assesses model performance through perplexity on [COREGUAPA](https://corpus.spl.gov.py), a high-quality 
proprietary corpus curated by the Paraguayan Secretariat of Linguistic Policy. This 
evaluation is ignored if the set is not available at `data/evaluation`.

> [!Important]
> `src.eval_profile` refreshes the selected model's generated configs from its matrix before running, so no separate config-generation step is needed for a profile evaluation. To generate configs separately for inspection or to run one config with `src.eval_config`, run:

```bash
python -m src.generate_eval_configs --matrix configs/evaluation/<model_key>_eval_matrix.yaml --overwrite
```

This writes config files under:

- `configs/evaluation/generated/smoke/<model_key>/`
- `configs/evaluation/generated/experiments/<model_key>/`

> [!Note]
> The local lm-eval task definitions live in `evaluation/lm_eval_tasks/`
> - `guarani_coreguapa_perplexity` reads `data/evaluation/coreguapa_identified_all.jsonl`
> - Guarani, English, and Spanish benchmark tasks are grouped in the evaluation matrix suites.

Evaluation results, samples, and request caches are stored under `outputs/evaluation/`. 
Profile runs checkpoint each benchmark task in its `results.json`, but every
execution starts fresh by default. Add `--resume` after a failure to skip completed
tasks and continue with remaining available tasks in generated config order. Task
order, including language order within a suite, follows the evaluation matrix.
Tasks skipped because their data is unavailable remain retryable on a later run.

##### CLI reference

| Argument | Default | Mandatory | Description |
| --- | --- | --- | --- |
| `--matrix` | --- | Yes | Evaluation matrix YAML file used to generate lm-evaluation-harness configs. |
| `--profile` | All profiles | No | Profile to generate. Repeat the argument to generate multiple profiles. |
| `--overwrite` | `False` | No | Replace existing generated YAML files. |

> [!Important]
> To run an evaluation from a config, execute:

```bash
python -m src.eval_config configs/evaluation/generated/smoke/<model_key>/<model_key>_base_global_mmlu_lite.yaml
```

##### CLI reference

| Argument | Default | Mandatory | Description |
| --- | --- | --- | --- |
| `config_path` | --- | Yes | Generated lm-evaluation-harness config YAML file to run. |
| `--resume` | Not enabled | No | Reuse completed tasks from a matching prior run. Without this flag, start fresh. |

> [!Important]
> Alternatively, a full profile can be executed:

```bash
python -m src.eval_profile experiments --model <model_key>
```

To run all registered models in a profile for one language, use `--language`:

```bash
python -m src.eval_profile experiments --language spanish
```

Accepted language names are `english`, `spanish`, `guarani`, or their codes
`en`, `es`, and `gn`. Language-filtered runs save results in language-specific
subdirectories so they keep results for the other tasks in each suite.

The profile evaluation run support exclusions:

```bash
python -m src.eval_profile experiments --model <model_key> --exclude '<model_key>_full_C1_kuatia_*'
```

> [!Note]
> The generated experiment profile evaluates the base model, full CPT checkpoints, 
> and LoRA adapters against the benchmark suites listed in 
> `configs/evaluation/<model_key>_matrix.yaml`. 
> 
> The full and LoRA configs expect training outputs under the model-specific 
> `outputs/train/<model_key>/experiments` directory.

##### CLI reference

| Argument | Default | Mandatory | Description |
| --- | --- | --- | --- |
| `profile` | `experiments` | No | Generated evaluation profile to run. |
| `--model` | `None` | No | Model key to run inside the generated profile, for example `gemma4_12b`. |
| `--language` | `None` | No | Run only tasks for English (`en`), Spanish (`es`), or Guarani (`gn`) across all registered models. |
| `--exclude` | `None` | No | Config filename, stem, path, or glob pattern to skip. Repeat for multiple exclusions. |
| `--resume` | Not enabled | No | Resume completed tasks from matching results. Without this flag, start fresh. |

> [!Important]
> To evaluate a model against a specific benchmark, execute:

```bash
python -m src.eval_benchmark --model <model_key> --benchmark <benchmark_name>
```

Repeat `--model` to run the same benchmark for several models in one invocation:

```bash
python -m src.eval_benchmark --model gemma3_4b --model gemma4_2b --model gemma4_12b --benchmark mgsm
```

Omit `--model` to run it for every model registered in `configs/evaluation`:

```bash
python -m src.eval_benchmark --benchmark mgsm
```

For the `Flores+` benchkmark both the source and target languages should be specified

```bash
python -m src.eval_benchmark --model <model_key> --benchmark flores --source_language <language_name> --target_language <language_name> 
```

##### CLI reference

| Argument | Default | Mandatory | Description |
| --- | --- | --- | --- |
| `--model` | All registered models; repeatable | No | Model key to evaluate, for example `gemma4_4b`. Repeat to select multiple models; omit to run all registered models. |
| `--benchmark` | --- | Yes | Benchmark name to be scored. Accepted values: `mmlu`, `belele`, `multiwikiqa`, `flores`, `mgsm`, `piqa`, `include`, `arceasy`, `arcchallenge`, `hellaswag`, `xstorycloze`, `gpqa`, `wnli`, `copa`, `truthfulqa`. |
| `--language` | `None` | No | Optional language of the benchmark to be scored. Accepted values: `spanish`, `english`, `guarani`. |
| `--cpt-method` | `None` | No | Optional CPT method to be evaluated. Accepted values: `base`, `full`, `lora`. If this parameters is omitted `base` and all `full` and `LoRA` CPT variants are evaluated. |
| `--lora-rank` | `None` | No | LoRA rank to be evaluated. Accepted values: `64`, `128`, `256`, `512`. |
| `--dataset-configuration` | `None` | No | Optional dataset configuration to be evaluated. Accepted values: `c1`, `c2`, `c3`, `c4`, `c5`, `c6`, `c7`, `c8`. If this parameter is omitted all dataset configuration variants are evaluated. |

> [!Note]
> Check [configs/evaluation/README.md](configs/evaluation/README.md) for instructions 
> on how to add new evaluation configurations. Also, new LM-Eval tasks can be 
> included by following steps listed in [evaluation/lm_eval_tasks/README.md](evaluation/lm_eval_tasks/README.md).

#### Analyze evaluation results

> [!Important]
> After evaluation runs finish, summarize all available results for one or more models:

```bash
python -m src.analyze_eval_results --model <model_key> --model another_model_key --profile experiments
```

The evaluation profile runner writes benchmark results per task under each variant's
`english_benchmarks`, `spanish_benchmarks`, or `guarani_benchmarks` directory.
FLORES tasks are stored directly under the variant directory. Perplexity and
instruction results remain in their suite directories. The runner does not generate
summary tables; run the analyzer after the profile finishes to produce the summary
and perplexity comparison reports. The analyzer prefers task-level benchmark files
and falls back to previous suite-level and single-run files only when a canonical
task result is absent.

The benchmark comparison table can be restricted to one evaluation language:

```bash
python -m src.analyze_eval_results --model <model_key> --profile experiments --benchmark-language en
```

The analyzer writes reports under `results/<model_key>/` for one model or
`results/combined_<model_keys>/` for multiple models. It produces:

- `<model_dir>/evaluation_percentage_by_benchmark_<model_key>.csv`, a grouped
  report using the regular summary's selected metrics, with 95% confidence
  intervals beside variant scores
- `<model_dir>/evaluation_score_by_benchmark.md`, a benchmark-by-model table grouped by language, with score and gain columns, approximate 95% confidence intervals, language averages, and FLORES chrF++ results at the bottom
- `<model_dir>/evaluation_score_by_benchmark_<language>.md` when `--benchmark-language` is set to `en`, `es`, or `gn`
- `<model_dir>/evaluation_perplexity.md` when multiple model variants are available, comparing base and CPT variants for the selected models

Here, `<model_dir>` is `results/<model_key>` for one model and
`results/combined_<model_keys>` for multiple models. `--output-dir` sets the
parent directory in which this model-specific directory is created.

The percentage-by-benchmark CSV contains the metrics selected for the regular
summary, with each variant score followed by its 95% confidence interval. It omits
instance counts, fallback metrics, BBH subtasks, and standard errors as standalone
metrics. The score-by-benchmark Markdown report includes signed differences from
the matching base model.

All evaluation reports use the same variant labels. Base checkpoints are labeled
`<Model> Base`. When the trained variants share a CPT method and dataset
configuration (including LoRA rank, when applicable), their labels are just the
model names. Markdown reports include a shared setup note, and the CSV records it
in a companion `.csv.metadata.md` file. When setups differ, each trained label
includes the method and dataset configuration, for example `Gemma4 4B Full CPT C1`.

##### CLI reference

| Argument | Default | Mandatory | Description |
| --- | --- | --- | --- |
| `--model` | --- | Yes | Model key to analyze. Repeat the option to analyze multiple models. |
| `--evaluation-root` | `outputs/evaluation` | No | Root directory containing evaluation outputs. |
| `--profile` | All profiles | No | Evaluation profile to include. Repeat the option to include multiple profiles. |
| `--cpt-method` | `full_lora` | No | CPT methods to include: `full`, `lora`, or `full_lora`. Base model rows remain available for comparison. |
| `--exclude-base` | Off | No | Report only trained variants. Omits base models and all gain columns or rows, while retaining scores and confidence intervals. |
| `--output-dir` | `results` | No | Parent directory for model-specific analysis report directories. |
| `--benchmark-markdown-name` | Auto-generated | No | Benchmark-by-model markdown output filename. |
| `--benchmark-language` | `all` | No | Benchmark language to include in the comparison table. Supported values: `all`, `en`, `es`, `gn`. |
| `--perplexity-markdown-name` | Auto-generated | No | Perplexity-by-model markdown output filename. |
| `--language-average-markdown-name` | Auto-generated | No | Language-average benchmark markdown output filename. |

## License

This project is licensed under the GNU GPLv3 License. Model weights and corpus 
content are subject to their respective licenses.

## Citation

If you use GuaraTune in research, please cite the repository and identify the
commit or release used:

```bibtex
@software{guarania_guaratune,
  author = {{Saldivar, Jorge}},
  title = {GuaraTune: Framework to Build GuaranIA Language Models},
  url = {https://github.com/guaran-ia/models},
  year = {2026}
}
```

Also cite the base models, datasets, benchmarks, and frameworks used in your
work according to their upstream terms and
[third-party notices](THIRD_PARTY_NOTICES.md).
