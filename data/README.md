# Add a Dataset

New source datasets are registered in `configs/data/gemma4_cpt.yaml`.

The relevant sections are:

- `sources`: Hugging Face datasets or Hugging Face Parquet-backed repositories.
- `corpora`: final CPT dataset configurations, including Kuatia synthetic-data 
handling and optional augmentation ratios.

The pipeline loads Kuatia's `compiled_full` subset and reads records across its
upstream splits. Because some upstream split labels are incorrect,
`data/kuatia_config.yaml` assigns each source to the project's train,
validation, test, instruction, or excluded group. The
Kuatia `nature` field controls whether synthetic rows are included in each CPT
configuration. If `commit_id` is unset, preparation resolves the configured
`requested_revision` and records the resulting immutable commit in the revision
lock and manifests.

English and Spanish augmentations use `guaran-ia/fineweb-edu-refined` and
`guaran-ia/fineweb-edu-es-refined`. Before sampling FineWeb selections,
preparation counts usable documents, whitespace-separated words, and tokens
using the configured model tokenizer. It requires enough total tokens for the
largest train selection plus the validation selection, and fails with the
measured capacity and required quota when the source is too small.

Preparation loads Hugging Face credentials from `.env` by default. Use
`--env-file PATH` to select another file. Values already exported in the process
environment take precedence over file values. For gated Kuatia access, the
credential must belong to the Hugging Face account that was granted access.

To add a new source, first add it under `sources`:

```yaml
sources:
  new_dataset:
    name: new_dataset
    dataset: organization/dataset-name
    version: null
    loader: datasets
    requested_revision: null
    commit_id: <resolved_hugging_face_commit>
    selection_path: data/selections/new_dataset.selection.jsonl.gz
```

Use `loader: datasets` for sources that work through `datasets.load_dataset(...)`.
Use `loader: hf_parquet` when the source should be read directly from Hugging Face 
Parquet shards under a repository path or language/config directory. `commit_id` 
pins the exact source revision used for reproducibility.

Then add a corpus entry to `configs/data/gemma4_cpt.yaml`:

```yaml
corpora:
  C9_kuatia_new20:
    kuatia:
      include_synthetic: true
    augmentations:
      - source: new_dataset
        ratio: 0.2
        ratio_reference: C1_kuatia
        train_selection_path: data/selections/C9_kuatia_new20.new_dataset.train.selection.jsonl.gz
        validation_selection_path: data/selections/C9_kuatia_new20.new_dataset.validation.selection.jsonl.gz
```

Regenerate the data artifacts:

```bash
python -m src.prepare_data --config configs/data/gemma4_cpt.yaml --overwrite
```

The new corpus name must also be added to any training matrix profile that should 
train on it, for example `profiles.experiments.corpora` in `configs/train/gemma4-12_cpt_matrix.yaml`. 
For evaluation, add the same corpus name to `profiles.experiments.training_corpora` in `configs/evaluation/gemma4-12_eval_matrix.yaml` so trained variants can be evaluated. Then regenerate train and evaluation configs:

```bash
python -m src.generate_train_configs --model gemma4_12b --overwrite
python -m src.generate_eval_configs --matrix configs/evaluation/gemma4-12_eval_matrix.yaml --overwrite
```
