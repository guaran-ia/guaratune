from __future__ import annotations

import json
import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from src import analyze_eval_results, eval_benchmark, eval_config, eval_profile, generate_eval_configs, generate_train_configs, llamafactory_train, prepare_data
from src.train_config import parse_env_assignment


def test_train_run_name() -> None:
    assert generate_train_configs.run_name("gemma4_4b", "full", "C1_kuatia", None) == "gemma4_4b_full_C1_kuatia"
    assert generate_train_configs.run_name("gemma4_4b", "lora", "C1_kuatia", 64) == "gemma4_4b_lora_r64_C1_kuatia"
    with pytest.raises(ValueError, match="LoRA"):
        generate_train_configs.run_name("gemma4_4b", "lora", "C1_kuatia", None)


def test_checkpoint_wrapper_resolves_layer_from_transformers5_partial() -> None:
    class Layer:
        pass

    layer = Layer()

    def forward(module: Layer, hidden_states: str) -> str:
        return hidden_states

    wrapped_forward = partial(forward, layer)

    assert llamafactory_train.resolve_checkpoint_module(
        wrapped_forward, Layer
    ) is layer


def test_gemma4_audio_attention_is_forced_to_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from types import ModuleType

    llamafactory = ModuleType("llamafactory")
    model = ModuleType("llamafactory.model")
    model_utils = ModuleType("llamafactory.model.model_utils")
    attention = ModuleType("llamafactory.model.model_utils.attention")

    def configure(config: object, model_args: object) -> None:
        config._attn_implementation = "sdpa"  # type: ignore[attr-defined]

    attention.configure_attn_implementation = configure  # type: ignore[attr-defined]
    llamafactory.model = model  # type: ignore[attr-defined]
    model.model_utils = model_utils  # type: ignore[attr-defined]
    model_utils.attention = attention  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "llamafactory", llamafactory)
    monkeypatch.setitem(sys.modules, "llamafactory.model", model)
    monkeypatch.setitem(sys.modules, "llamafactory.model.model_utils", model_utils)
    monkeypatch.setitem(
        sys.modules, "llamafactory.model.model_utils.attention", attention
    )

    config = SimpleNamespace(
        model_type="gemma4",
        text_config=SimpleNamespace(),
        audio_config=SimpleNamespace(),
        vision_config=SimpleNamespace(),
    )
    llamafactory_train.patch_gemma4_attention_config()
    attention.configure_attn_implementation(config, SimpleNamespace())

    assert config.text_config._attn_implementation == "sdpa"
    assert config.vision_config._attn_implementation == "sdpa"
    assert config.audio_config._attn_implementation == "eager"


def test_kuatia_config_uses_compiled_full_and_all_upstream_splits() -> None:
    config = prepare_data.load_config("configs/data/gemma4_cpt.yaml")
    spec = prepare_data.source_specs_from_config(config)["kuatia"]

    assert spec.dataset == "guaran-ia/kuatia"
    assert spec.config == "compiled_full"
    assert spec.split == "all"
    assert spec.revision == "main"
    prepare_data.validate_kuatia_split_config(
        prepare_data.load_config("data/kuatia_config.yaml")
    )


@pytest.mark.parametrize(
    ("config_path", "english_dataset", "spanish_dataset"),
    [
        (
            "configs/data/gemma3_cpt.yaml",
            "guaran-ia/fineweb-edu-refined",
            "guaran-ia/fineweb-edu-es-refined",
        ),
        (
            "configs/data/gemma4_cpt.yaml",
            "guaran-ia/fineweb-edu-refined",
            "guaran-ia/fineweb-edu-es-refined",
        ),
    ],
)
def test_cpt_configs_use_refined_fineweb_sources(
    config_path: str, english_dataset: str, spanish_dataset: str
) -> None:
    sources = prepare_data.source_specs_from_config(
        prepare_data.load_config(config_path)
    )
    assert sources["fineweb_edu_en"].dataset == english_dataset
    assert sources["fineweb_edu_es"].dataset == spanish_dataset
    assert sources["fineweb_edu_en"].revision == "main"
    assert sources["fineweb_edu_es"].revision == "main"
    assert sources["fineweb_edu_en"].text_column == "text_refined"
    assert sources["fineweb_edu_es"].text_column == "text_refined"


def test_measure_source_capacity_counts_docs_words_and_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
            return text.split()

    rows = [{"text": "one two three"}, {"text": "four five"}, {"text": "  "}]
    monkeypatch.setattr(prepare_data, "load_stream", lambda *args, **kwargs: rows)
    spec = prepare_data.SourceSpec(
        name="fineweb_edu_en",
        dataset="guaran-ia/fineweb-edu-refined",
        config=None,
        split="train",
        text_column="text",
        id_column="id",
        loader="datasets",
        revision="main",
    )

    capacity = prepare_data.measure_source_capacity(spec, FakeTokenizer())

    assert capacity == {"documents": 2, "words": 5, "tokens": 5}


def test_source_capacity_rejects_shortfall() -> None:
    capacity = {"documents": 50_000, "words": 5_000_000, "tokens": 9_000_000}
    prepare_data.validate_source_capacity("fineweb_edu_en", 8_000_000, capacity)
    with pytest.raises(RuntimeError, match="10,000,000 tokens are required"):
        prepare_data.validate_source_capacity("fineweb_edu_en", 10_000_000, capacity)


def test_source_capacity_preflight_sums_train_and_validation_quotas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    measured = []

    def fake_measure(spec: prepare_data.SourceSpec, tokenizer: object) -> dict[str, int]:
        measured.append(spec.name)
        return {"documents": 50_000, "words": 4_000_000, "tokens": 120}

    monkeypatch.setattr(prepare_data, "measure_source_capacity", fake_measure)
    config = {
        "sources": {
            "fineweb_edu_en": {
                "dataset": "guaran-ia/fineweb-edu-refined",
                "split": "train",
                "requested_revision": "main",
                "loader": "datasets",
            }
        }
    }
    specs = {
        "fineweb_edu_en": [
            {"split": "train", "requested_tokens": 100},
            {"split": "validation", "requested_tokens": 20},
        ]
    }

    prepare_data.preflight_manifest_source_capacities(config, specs, object())

    assert measured == ["fineweb_edu_en"]

    monkeypatch.setattr(
        prepare_data,
        "measure_source_capacity",
        lambda *args, **kwargs: {
            "documents": 50_000,
            "words": 4_000_000,
            "tokens": 119,
        },
    )
    with pytest.raises(RuntimeError, match="120 tokens are required"):
        prepare_data.preflight_manifest_source_capacities(config, specs, object())


def test_manifest_config_resolves_unpinned_source_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_sha = "a" * 40

    class FakeHfApi:
        def dataset_info(self, dataset: str, revision: str | None = None) -> SimpleNamespace:
            assert dataset == "guaran-ia/kuatia"
            assert revision == "main"
            return SimpleNamespace(sha=expected_sha)

    monkeypatch.setattr(prepare_data, "HfApi", FakeHfApi)
    config = {
        "sources": {
            "kuatia": {
                "dataset": "guaran-ia/kuatia",
                "requested_revision": "main",
                "commit_id": None,
            }
        }
    }

    resolved = prepare_data.resolve_manifest_config_source_revisions(config)

    assert resolved["sources"]["kuatia"]["commit_id"] == expected_sha
    assert config["sources"]["kuatia"]["commit_id"] is None
    assert prepare_data.source_lock_from_manifest_config(resolved)["kuatia"][
        "resolved_revision"
    ] == expected_sha


def test_load_stream_flattens_all_upstream_splits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    datasets = {
        "validation": [{"id": "v1"}],
        "train": [{"id": "t1"}],
        "test": [{"id": "x1"}],
        "instruct": [{"id": "i1"}],
    }

    def fake_load_dataset(dataset: str, **kwargs: object) -> dict[str, list[dict[str, str]]]:
        calls.append((dataset, kwargs))
        return datasets

    monkeypatch.setattr(prepare_data, "load_dataset", fake_load_dataset)
    spec = prepare_data.SourceSpec(
        name="kuatia",
        dataset="guaran-ia/kuatia",
        config="compiled_full",
        split="all",
        text_column="text",
        id_column="id",
        loader="datasets",
        revision="deadbeef",
    )

    rows = list(prepare_data.load_stream(spec, shuffle=False, seed=0, buffer_size=1))

    assert calls == [("guaran-ia/kuatia", {
        "streaming": True,
        "token": True,
        "name": "compiled_full",
        "revision": "deadbeef",
    })]
    assert [(row["id"], row["_upstream_split"]) for row in rows] == [
        ("i1", "instruct"),
        ("x1", "test"),
        ("t1", "train"),
        ("v1", "validation"),
    ]


def test_load_stream_explains_gated_dataset_authentication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_load_dataset(dataset: str, **kwargs: object) -> object:
        raise RuntimeError(
            f"Dataset '{dataset}' is a gated dataset on the Hub. You must be authenticated."
        )

    monkeypatch.setattr(prepare_data, "load_dataset", fake_load_dataset)
    monkeypatch.setattr(
        prepare_data,
        "huggingface_auth_status",
        lambda: "the process token belongs to Hugging Face user 'authorized-user'",
    )
    spec = prepare_data.SourceSpec(
        name="kuatia",
        dataset="guaran-ia/kuatia",
        config="compiled_full",
        split="all",
        text_column="text",
        id_column="id",
        loader="datasets",
        revision="deadbeef",
    )

    with pytest.raises(RuntimeError, match="same Hugging Face account") as error:
        prepare_data.load_stream(spec, shuffle=False, seed=0, buffer_size=1)
    assert "authorized-user" in str(error.value)
    assert "gated dataset on the Hub" in str(error.value)


def test_prepare_data_loads_hf_token_from_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token_file = tmp_path / ".env"
    token_file.write_text("HF_TOKEN=hf-test-token\n", encoding="utf-8")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_ACCESS_TOKEN", raising=False)

    prepare_data.load_huggingface_environment(str(token_file))

    assert os.environ["HF_TOKEN"] == "hf-test-token"


def test_kuatia_component_records_nature_source_and_upstream_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
            return text.split()

    rows = [
        {
            "id": "same-id",
            "text": "natural words",
            "corpus": "",
            "corpus_id": "ancora",
            "nature": "natural",
            "_upstream_split": "train",
        },
        {
            "id": "same-id",
            "text": "synthetic words",
            "corpus": "Ancora",
            "nature": "synthetic",
            "_upstream_split": "validation",
        },
    ]
    monkeypatch.setattr(prepare_data, "load_stream", lambda *args, **kwargs: rows)
    spec = prepare_data.SourceSpec(
        name="kuatia",
        dataset="guaran-ia/kuatia",
        config="compiled_full",
        split="all",
        text_column="text",
        id_column="id",
        loader="datasets",
        revision="deadbeef",
    )
    component = tmp_path / "kuatia.jsonl"
    selection = tmp_path / "kuatia.selection.jsonl"

    stats = prepare_data.write_kuatia_component(
        "kuatia",
        spec,
        FakeTokenizer(),
        str(component),
        str(selection),
        max_docs=None,
        corpus_id_by_name={"Ancora": "ancora", "ancora": "ancora"},
        local_split_by_corpus_id={"ancora": "train"},
    )

    entries = [json.loads(line) for line in selection.read_text().splitlines()]
    assert stats.documents == 2
    assert [entry["nature"] for entry in entries] == ["natural", "synthetic"]
    assert [entry["corpus_id"] for entry in entries] == ["ancora", "ancora"]
    assert entries[0]["corpus"] == "ancora"
    assert [entry["local_split"] for entry in entries] == ["train", "train"]
    assert [entry["upstream_split"] for entry in entries] == [
        "train",
        "validation",
    ]
    assert [entry["id"] for entry in entries] == [
        "kuatia:train:same-id",
        "kuatia:validation:same-id",
    ]


def test_kuatia_corpus_can_be_inferred_from_row_id_prefix() -> None:
    assert prepare_data.kuatia_corpus_from_row_id(
        "guarania-scraped_0",
        {"Scraped": "guarania-scraped", "guarania-scraped": "guarania-scraped"},
    ) == "guarania-scraped"
    assert prepare_data.kuatia_corpus_from_row_id(
        "unknown_0", {"Scraped": "guarania-scraped"}
    ) is None


def test_kuatia_manifest_record_filter_uses_local_corpus_and_nature(
    tmp_path: Path,
) -> None:
    selection_dir = tmp_path / "selections"
    selection_dir.mkdir()
    selection_path = selection_dir / "kuatia.selection.jsonl"
    component_path = tmp_path / "train" / "components" / "kuatia.jsonl"
    component_path.parent.mkdir(parents=True)
    records = [
        ({"id": "a-natural", "text": "natural"}, "train_a", "natural"),
        ({"id": "a-synthetic", "text": "synthetic"}, "train_a", "synthetic"),
        ({"id": "b-natural", "text": "validation"}, "validation_b", "natural"),
    ]
    component_path.write_text(
        "".join(json.dumps(record) + "\n" for record, _, _ in records)
    )
    selection_path.write_text(
        "".join(
            json.dumps(
                {
                    "id": record["id"],
                    "corpus_id": corpus_id,
                    "nature": nature,
                    "tokens": 1,
                }
            )
            + "\n"
            for record, corpus_id, nature in records
        )
    )

    from io import StringIO

    output = StringIO()
    documents, tokens = prepare_data.write_kuatia_manifest_records(
        output,
        output_dir=str(tmp_path),
        source_config={"selection_path": str(selection_path)},
        allowed_corpus_ids={"train_a"},
        include_synthetic=False,
    )

    assert (documents, tokens) == (1, 1)
    assert json.loads(output.getvalue()) == {"id": "a-natural", "text": "natural"}


def test_eval_variant_name() -> None:
    assert generate_eval_configs.variant_name("base", None, None) == "base"
    assert generate_eval_configs.variant_name("full", "C1_kuatia", None) == "full_C1_kuatia"
    assert generate_eval_configs.variant_name("lora", "C1_kuatia", 64) == "lora_r64_C1_kuatia"


def test_instruction_tasks_are_filtered_from_non_instruction_suite() -> None:
    matrix = {
        "suites": {
            "instruction": {"tasks": ["ifeval"]},
            "mixed": {"tasks": ["regular_task", "ifeval"]},
        }
    }
    tasks, include_instruction = generate_eval_configs.filtered_tasks_for_variant(
        matrix,
        {"include_instruction_tasks": False},
        "mixed",
        matrix["suites"]["mixed"],
        {},
    )
    assert tasks == ["regular_task"]
    assert include_instruction is False


def test_eval_config_skips_missing_local_json_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    include_path = tmp_path / "tasks"
    include_path.mkdir()
    (include_path / "private_task.yaml").write_text(
        "\n".join(
            [
                "task: private_task",
                "dataset_path: json",
                "dataset_kwargs:",
                "  data_files:",
                "    test: private/missing.jsonl",
            ]
        ),
        encoding="utf-8",
    )
    (include_path / "public_task.yaml").write_text(
        "task: public_task\ndataset_path: huggingface/dataset\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    available, skipped = eval_config.available_tasks(
        {"include_path": str(include_path), "tasks": ["private_task", "public_task"]}
    )
    assert available == ["public_task"]
    assert skipped == [
        {
            "task": "private_task",
            "reason": "missing_local_evaluation_data",
            "paths": ["private/missing.jsonl"],
        }
    ]


@pytest.mark.parametrize(
    ("task_name", "dataset_id", "data_files", "test_split"),
    [
        (
            "guarani_mgsm_direct",
            "guaran-ia/gn-mgsm",
            {"train": "mgsm-train.jsonl", "test": "mgsm-test.jsonl"},
            "test",
        ),
        (
            "guarani_global_mmlu_lite",
            "guaran-ia/gn-global-mmlu-lite",
            {"dev": "mmlu-dev.jsonl", "test": "mmlu-test.jsonl"},
            "test",
        ),
        (
            "guarani_wnli",
            "guaran-ia/gn-wnli",
            {"train": "wnli-train.jsonl", "dev": "wnli-dev.jsonl"},
            "dev",
        ),
    ],
)
def test_eval_config_uses_hugging_face_fallback_for_missing_guarani_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task_name: str,
    dataset_id: str,
    data_files: dict[str, str],
    test_split: str,
) -> None:
    include_path = tmp_path / "tasks"
    include_path.mkdir()
    data_file_lines = "\n".join(
        f"    {split}: {path}" for split, path in data_files.items()
    )
    (include_path / f"{task_name}.yaml").write_text(
        f"task: {task_name}\ndataset_path: json\ndataset_kwargs:\n"
        f"  data_files:\n{data_file_lines}\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    available, skipped = eval_config.available_tasks(
        {"include_path": str(include_path), "tasks": [task_name]}
    )
    assert available == [task_name]
    assert skipped == []

    class FakeTask:
        def __init__(self) -> None:
            self.config = {
                "doc_to_text": "{{question}}",
                "process_docs": "existing processor",
            }
            self.fewshot_cfg = SimpleNamespace(split=None)

        def set_config(self, key: str, value: object) -> None:
            self.config[key] = value

    task = FakeTask()
    load_specs: list[str | dict[str, object]] = []

    class FakeFactory:
        def build(
            self,
            entry: dict[str, object],
            *,
            overrides: dict[str, object],
            registry: dict[str, object],
        ) -> FakeTask:
            load_specs.append(overrides)
            task.config.update(
                {key: value for key, value in overrides.items() if key != "task"}
            )
            task.DATASET_PATH = str(overrides["dataset_path"])
            task.DATASET_NAME = overrides["dataset_name"]
            return task

    class FakeTaskManager:
        task_index = {task_name: {"task": task_name}}
        _factory = FakeFactory()

        def load(self, spec: str | FakeTask) -> dict[str, dict[str, FakeTask]]:
            if isinstance(spec, FakeTask):
                return {"tasks": {task_name: spec}}
            return {"tasks": {spec: task}}

    resolved = eval_config.resolve_task_specs_for_evaluation(
        [task_name], None, FakeTaskManager(), include_path=include_path
    )
    assert resolved == [task]
    assert task.config["dataset_path"] == dataset_id
    assert task.config["dataset_name"] is None
    assert task.config["dataset_kwargs"] == {}
    assert task.config["test_split"] == test_split
    assert task.config["doc_to_text"] == "{{question}}"
    assert task.config["process_docs"] == "existing processor"
    assert task.DATASET_PATH == dataset_id
    assert task.DATASET_NAME is None
    assert load_specs == [
        {
            "task": task_name,
            "dataset_path": dataset_id,
            "dataset_name": None,
            "dataset_kwargs": {},
            "test_split": test_split,
        }
    ]


def test_parse_env_assignment() -> None:
    assert parse_env_assignment("") is None
    assert parse_env_assignment("# comment") is None
    assert parse_env_assignment("export WANDB_PROJECT='guarania models'") == (
        "WANDB_PROJECT",
        "guarania models",
    )
    with pytest.raises(ValueError):
        parse_env_assignment("export A=1 B=2")


def test_parse_variant() -> None:
    assert analyze_eval_results.parse_variant("base") == {
        "training_method": "base",
        "corpus": None,
        "lora_rank": None,
    }
    assert analyze_eval_results.parse_variant("full_C1_kuatia") == {
        "training_method": "full",
        "corpus": "C1_kuatia",
        "lora_rank": None,
    }
    assert analyze_eval_results.parse_variant("lora_r64_C1_kuatia") == {
        "training_method": "lora",
        "corpus": "C1_kuatia",
        "lora_rank": 64,
    }


def test_benchmark_labels_keep_lora_rank_for_same_corpus() -> None:
    variants = [
        {
            "model_key": "gemma4_4b",
            "variant": "full_C7_kuatia_es10_en10",
            "training_method": "full",
            "corpus": "C7_kuatia_es10_en10",
            "lora_rank": None,
            "guarani_wnli_acc": 0.45,
        },
        *[
            {
                "model_key": "gemma4_4b",
                "variant": f"lora_r{rank}_C7_kuatia_es10_en10",
                "training_method": "lora",
                "corpus": "C7_kuatia_es10_en10",
                "lora_rank": rank,
                "guarani_wnli_acc": score,
            }
            for rank, score in ((64, 0.408), (128, 0.41), (256, 0.42), (512, 0.44))
        ],
    ]

    expected_labels = [
        "Gemma4 4B Full CPT C7",
        "Gemma4 4B LoRA r64 C7",
        "Gemma4 4B LoRA r128 C7",
        "Gemma4 4B LoRA r256 C7",
        "Gemma4 4B LoRA r512 C7",
    ]
    assert analyze_eval_results.benchmark_model_labels(variants) == expected_labels

    rows, columns = analyze_eval_results.benchmark_table(variants, "gn", {})
    assert columns == [
        "benchmark",
        *[
            column
            for label in expected_labels
            for column in (label, f"Gain {label}")
        ],
    ]
    wnli_row = next(row for row in rows if row["benchmark"] == "WNLI GN (acc)")
    assert [wnli_row[label] for label in expected_labels] == [
        45.0,
        40.8,
        41.0,
        42.0,
        44.0,
    ]


@pytest.mark.parametrize(
    ("second_variant", "trained_labels", "shared"),
    [
        ("lora_r256_C7_kuatia_es10_en10", ("Gemma3 4B", "Gemma4 2B"), True),
        ("full_C7_kuatia_es10_en10", ("Gemma3 4B LoRA r256 C7", "Gemma4 2B Full CPT C7"), False),
        ("lora_r256_C1_kuatia", ("Gemma3 4B LoRA r256 C7", "Gemma4 2B LoRA r256 C1"), False),
        ("lora_r64_C7_kuatia_es10_en10", ("Gemma3 4B LoRA r256 C7", "Gemma4 2B LoRA r64 C7"), False),
    ],
)
def test_combined_cli_uses_the_same_labels_in_every_report(
    tmp_path: Path, second_variant: str, trained_labels: tuple[str, str], shared: bool
) -> None:
    models = ("gemma3_4b", "gemma4_2b")
    evaluation_root = tmp_path / "evaluation"
    for model, variant, base in zip(
        models, ("lora_r256_C7_kuatia_es10_en10", second_variant), (0.3, 0.4)
    ):
        for run, score in (("base", base), (variant, 0.6)):
            path = evaluation_root / "experiments" / model / run / "guarani_benchmarks"
            path.mkdir(parents=True)
            (path / "results.json").write_text(json.dumps({
                "results": {"guarani_wnli": {"acc,none": score}},
            }), encoding="utf-8")

    note = "Trained variants use LoRA r256 with dataset configuration C7:"
    for language, order in (("all", models), ("gn", models[::-1])):
        output = tmp_path / language
        result = CliRunner().invoke(analyze_eval_results.main, [
            "--model", order[0], "--model", order[1],
            "--evaluation-root", str(evaluation_root),
            "--output-dir", str(output), "--benchmark-language", language,
        ])
        assert result.exit_code == 0, (result.output, result.exception)
        reports = list(output.glob("*/*.md"))
        tables = [path for path in reports if not path.name.endswith(".metadata.md")]
        assert len(tables) == 4
        for path in tables:
            report = path.read_text(encoding="utf-8")
            for label in ("Gemma3 4B Base", "Gemma4 2B Base", *trained_labels):
                assert f"| {label} |" in report
            assert (note in report) == shared
        benchmark = next(path for path in tables if "score_by_benchmark" in path.name)
        report = benchmark.read_text(encoding="utf-8")
        for label in trained_labels:
            assert f"| Gain {label} |" in report
        assert "+30.00" in report and "+20.00" in report
        csv_path, = output.glob("*/*.csv")
        csv_lines = csv_path.read_text(encoding="utf-8").splitlines()
        for label in trained_labels:
            assert any(f",{label},CI {label}," in f"{line}," for line in csv_lines)
        metadata = list(output.glob("*/*.csv.metadata.md"))
        assert bool(metadata) == shared
        if shared:
            assert note in metadata[0].read_text(encoding="utf-8")

    trained_only = tmp_path / "trained-only"
    result = CliRunner().invoke(analyze_eval_results.main, [
        "--model", models[0], "--model", models[1],
        "--evaluation-root", str(evaluation_root),
        "--output-dir", str(trained_only), "--exclude-base",
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    tables = [
        path for path in trained_only.glob("*/*.md")
        if not path.name.endswith(".metadata.md")
    ]
    assert len(tables) == 4
    for path in tables:
        report = path.read_text(encoding="utf-8")
        assert " Base" not in report
        assert "Gain" not in report
        for label in trained_labels:
            assert f"| {label} |" in report
    csv_path, = trained_only.glob("*/*.csv")
    csv_report = csv_path.read_text(encoding="utf-8")
    assert " Base" not in csv_report
    assert "gain" not in csv_report.lower()
    assert "0.600" in csv_report


def test_exclude_base_rejects_base_only_results(tmp_path: Path) -> None:
    path = tmp_path / "experiments" / "gemma4_2b" / "base" / "guarani_benchmarks"
    path.mkdir(parents=True)
    (path / "results.json").write_text(
        json.dumps({"results": {"guarani_wnli": {"acc,none": 0.4}}}),
        encoding="utf-8",
    )
    output = tmp_path / "reports"
    result = CliRunner().invoke(analyze_eval_results.main, [
        "--model", "gemma4_2b", "--evaluation-root", str(tmp_path),
        "--output-dir", str(output), "--exclude-base",
    ])
    assert result.exit_code == 1
    assert "No trained evaluation results remain" in result.output
    assert not output.exists()


def test_merge_rows_sorts_lora_ranks_numerically() -> None:
    rows = [
        {
            "model_key": "gemma4_4b",
            "variant": f"lora_r{rank}_C7_kuatia_es10_en10",
            "training_method": "lora",
            "corpus": "C7_kuatia_es10_en10",
            "lora_rank": rank,
        }
        for rank in (512, 64, 256, 128)
    ]

    merged = analyze_eval_results.merge_rows(rows)

    assert [row["lora_rank"] for row in merged] == [64, 128, 256, 512]
    assert analyze_eval_results.benchmark_model_labels(merged) == [
        "Gemma4 4B LoRA r64 C7",
        "Gemma4 4B LoRA r128 C7",
        "Gemma4 4B LoRA r256 C7",
        "Gemma4 4B LoRA r512 C7",
    ]


def test_skipped_tasks_are_persisted_and_mark_analysis_incomplete(tmp_path: Path) -> None:
    evaluation_root = tmp_path / "evaluation"
    output_path = evaluation_root / "experiments" / "gemma4_12b" / "base" / "perplexity"
    eval_config.write_results(
        str(output_path),
        {
            "metadata": {
                "model_key": "gemma4_12b",
                "variant": "base",
                "profile": "experiments",
            },
            "results": {},
            "groups": {},
        },
        executed_tasks=[],
        skipped_tasks=[
            {
                "task": "guarani_coreguapa_perplexity",
                "reason": "missing_local_evaluation_data",
                "paths": ["data/evaluation/coreguapa_identified_all.jsonl"],
            }
        ],
    )

    result_path = output_path / "results.json"
    persisted = json.loads(result_path.read_text(encoding="utf-8"))
    evaluation = persisted["guarania_evaluation"]
    assert evaluation["status"] == "incomplete"
    assert evaluation["executed_tasks"] == []
    assert evaluation["skipped_tasks"] == [
        {
            "task": "guarani_coreguapa_perplexity",
            "reason": "missing_local_evaluation_data",
            "paths": ["data/evaluation/coreguapa_identified_all.jsonl"],
        }
    ]
    assert evaluation["task_runs"]["guarani_coreguapa_perplexity"]["status"] == "skipped"

    rows = analyze_eval_results.analyze_results(
        str(evaluation_root), ("gemma4_12b",), ("experiments",)
    )
    assert rows == [
        {
            "model_key": "gemma4_12b",
            "variant": "base",
            "profiles": "experiments",
            "training_method": "base",
            "corpus": None,
            "eval_corpus": None,
            "lora_rank": None,
            "evaluation_status": "incomplete",
            "skipped_tasks": "guarani_coreguapa_perplexity",
        }
    ]


def test_write_results_merges_partial_runs_and_replaces_rerun_task(tmp_path: Path) -> None:
    output_path = tmp_path / "experiments" / "gemma4_4b" / "base" / "english_benchmarks"
    eval_config.write_results(
        str(output_path),
        {
            "results": {"arc_easy": {"acc,none": 0.5}},
            "groups": {},
            "configs": {"arc_easy": {"num_fewshot": 0}},
            "n-shot": {"arc_easy": 0},
            "n-samples": {"arc_easy": {"effective": 100}},
            "samples": {"arc_easy": [{"sample": 1}]},
        },
        executed_tasks=["arc_easy"],
        skipped_tasks=[],
    )
    first_timestamp = json.loads(
        (output_path / "results.json").read_text(encoding="utf-8")
    )["guarania_evaluation"]["task_runs"]["arc_easy"]["completed_at"]

    eval_config.write_results(
        str(output_path),
        {
            "results": {"copa": {"acc,none": 0.7}},
            "groups": {},
            "configs": {"copa": {"num_fewshot": 0}},
            "n-shot": {"copa": 0},
            "n-samples": {"copa": {"effective": 50}},
            "samples": {"copa": [{"sample": 2}]},
        },
        executed_tasks=["copa"],
        skipped_tasks=[],
    )
    eval_config.write_results(
        str(output_path),
        {
            "results": {"arc_easy": {"acc,none": 0.6}},
            "groups": {},
            "configs": {"arc_easy": {"num_fewshot": 0}},
            "n-shot": {"arc_easy": 0},
            "n-samples": {"arc_easy": {"effective": 100}},
        },
        executed_tasks=["arc_easy"],
        skipped_tasks=[],
    )

    persisted = json.loads((output_path / "results.json").read_text(encoding="utf-8"))
    samples = json.loads((output_path / "samples.json").read_text(encoding="utf-8"))
    assert persisted["results"] == {
        "arc_easy": {"acc,none": 0.6},
        "copa": {"acc,none": 0.7},
    }
    assert persisted["configs"].keys() == {"arc_easy", "copa"}
    assert persisted["n-samples"]["copa"]["effective"] == 50
    assert (
        persisted["guarania_evaluation"]["task_runs"]["arc_easy"]["completed_at"]
        >= first_timestamp
    )
    assert samples == {"copa": [{"sample": 2}]}


def test_evaluation_resumes_after_failed_task_in_configured_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_names = [
        "guarani_global_mmlu_lite",
        "english_global_mmlu_lite",
        "spanish_global_mmlu_lite",
    ]
    config = {
        "model": "hf",
        "model_args": {"pretrained": "model/path"},
        "metadata": {"suite": "global_mmlu_lite"},
        "tasks": task_names,
        "output_path": str(tmp_path / "results"),
        "seed": 7,
    }
    monkeypatch.setattr(eval_config, "TaskManager", lambda **kwargs: object())
    monkeypatch.setattr(eval_config, "available_tasks", lambda _: (task_names, []))
    monkeypatch.setattr(
        eval_config,
        "resolve_task_specs_for_evaluation",
        lambda names, *_args, **_kwargs: names,
    )
    model_instances = []
    monkeypatch.setattr(
        eval_config,
        "create_lm_instance",
        lambda _: model_instances.append(object()) or model_instances[-1],
    )
    calls = []
    fail_english = True

    def fake_evaluate(*, model, tasks, **kwargs):
        nonlocal fail_english
        task_name = tasks[0]
        calls.append((task_name, model))
        if task_name == "english_global_mmlu_lite" and fail_english:
            fail_english = False
            raise RuntimeError("temporary failure")
        return {"results": {task_name: {"acc,none": 0.5}}, "groups": {}}

    monkeypatch.setattr(
        eval_config, "lm_eval", SimpleNamespace(simple_evaluate=fake_evaluate)
    )

    with pytest.raises(RuntimeError, match="temporary failure"):
        eval_config.do_run_evaluation(config)

    result_paths = [
        Path(eval_config.task_result_output_path(config, task)) / "results.json"
        for task in task_names
    ]
    states = [
        json.loads(path.read_text(encoding="utf-8"))["guarania_evaluation"]["task_runs"][task]
        for path, task in zip(result_paths[:2], task_names[:2])
    ]
    assert states[0]["status"] == "complete"
    assert states[1]["status"] == "failed"
    assert not result_paths[2].exists()
    assert [name for name, _ in calls] == task_names[:2]

    eval_config.do_run_evaluation(config, resume=True)
    completed = [json.loads(path.read_text(encoding="utf-8")) for path in result_paths]
    assert [name for name, _ in calls] == [
        task_names[0], task_names[1], *task_names[1:]
    ]
    assert [name for name, _ in calls[2:]] == task_names[1:]
    assert len(model_instances) == 2  # one model construction per invocation
    assert calls[0][1] is calls[1][1]
    assert calls[2][1] is calls[3][1]
    assert all(
        item["guarania_evaluation"]["task_runs"][task]["status"] == "complete"
        for item, task in zip(completed, task_names)
    )
    assert [next(iter(item["results"])) for item in completed] == task_names


def test_benchmark_task_results_and_samples_are_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_names = ["guarani_global_mmlu_lite", "spanish_global_mmlu_lite"]
    config = {
        "model": "hf",
        "model_args": {"pretrained": "model/path"},
        "metadata": {
            "profile": "experiments",
            "model_key": "gemma4_4b",
            "variant": "base",
            "suite": "global_mmlu_lite",
        },
        "tasks": task_names,
        "output_path": str(tmp_path / "evaluation" / "experiments" / "gemma4_4b" / "base" / "global_mmlu_lite"),
    }
    monkeypatch.setattr(eval_config, "TaskManager", lambda **kwargs: object())
    monkeypatch.setattr(eval_config, "available_tasks", lambda _: (config["tasks"], []))
    monkeypatch.setattr(
        eval_config,
        "resolve_task_specs_for_evaluation",
        lambda names, *_args, **_kwargs: names,
    )
    monkeypatch.setattr(eval_config, "create_lm_instance", lambda _: object())

    def fake_evaluate(*, tasks, **kwargs):
        task_name = tasks[0]
        return {
            "results": {task_name: {"acc,none": 0.5}},
            "groups": {},
            "samples": {task_name: [{"task": task_name}]},
        }

    monkeypatch.setattr(
        eval_config, "lm_eval", SimpleNamespace(simple_evaluate=fake_evaluate)
    )
    eval_config.do_run_evaluation(config)

    output_paths = [
        Path(eval_config.task_result_output_path(config, task)) for task in task_names
    ]
    for task_name, output_path in zip(task_names, output_paths):
        results = json.loads((output_path / "results.json").read_text(encoding="utf-8"))
        samples = json.loads((output_path / "samples.json").read_text(encoding="utf-8"))
        assert list(results["results"]) == [task_name]
        assert list(samples) == [task_name]

    eval_config.do_run_evaluation({**config, "tasks": [task_names[0]]})
    assert json.loads((output_paths[1] / "samples.json").read_text(encoding="utf-8")) == {
        task_names[1]: [{"task": task_names[1]}]
    }


def test_evaluation_defaults_to_fresh_run_and_resume_is_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_names = ["guarani_global_mmlu_lite"]
    config = {
        "model": "hf",
        "model_args": {"pretrained": "model/path"},
        "tasks": task_names,
        "output_path": str(tmp_path / "results"),
        "seed": 7,
    }
    monkeypatch.setattr(eval_config, "TaskManager", lambda **kwargs: object())
    monkeypatch.setattr(eval_config, "available_tasks", lambda _: (task_names, []))
    monkeypatch.setattr(
        eval_config, "resolve_task_specs_for_evaluation", lambda names, *_a, **_k: names
    )
    monkeypatch.setattr(eval_config, "create_lm_instance", lambda _: object())
    calls = []
    monkeypatch.setattr(
        eval_config,
        "lm_eval",
        SimpleNamespace(
            simple_evaluate=lambda *, tasks, **_kwargs: (
                calls.append(tasks[0])
                or {"results": {tasks[0]: {"acc,none": 0.6}}, "groups": {}}
            )
        ),
    )

    eval_config.do_run_evaluation(config)
    eval_config.do_run_evaluation(config, resume=True)
    eval_config.do_run_evaluation(config)
    assert calls == [task_names[0], task_names[0]]


def test_changed_evaluation_config_discards_stale_result_payload(tmp_path: Path) -> None:
    output_path = tmp_path / "results"
    tasks = ["arc_easy"]
    original_config = {
        "output_path": str(output_path),
        "model": "hf",
        "model_args": {"pretrained": "model/path"},
        "tasks": tasks,
        "limit": 10,
    }
    eval_config.write_results(
        str(output_path),
        {"results": {"arc_easy": {"acc,none": 0.4}}, "groups": {}},
        executed_tasks=tasks,
        skipped_tasks=[],
        expected_tasks=tasks,
        config_fingerprint=eval_config.evaluation_config_fingerprint(original_config),
    )
    changed_config = {**original_config, "limit": 20}

    assert eval_config.prepare_resume_state(changed_config, tasks) == set()
    persisted = json.loads((output_path / "results.json").read_text(encoding="utf-8"))
    assert "results" not in persisted
    assert persisted["guarania_evaluation"]["config_fingerprint"] == (
        eval_config.evaluation_config_fingerprint(changed_config)
    )


def test_skipped_task_preserves_prior_success_and_updates_attempt_status(tmp_path: Path) -> None:
    output_path = tmp_path / "experiments" / "gemma4_4b" / "base" / "english_benchmarks"
    eval_config.write_results(
        str(output_path),
        {"results": {"copa": {"acc,none": 0.7}}, "groups": {}},
        executed_tasks=["copa"],
        skipped_tasks=[],
    )
    eval_config.write_results(
        str(output_path),
        {"results": {}, "groups": {}},
        executed_tasks=[],
        skipped_tasks=[{"task": "copa", "reason": "missing_local_evaluation_data"}],
    )

    persisted = json.loads((output_path / "results.json").read_text(encoding="utf-8"))
    task_run = persisted["guarania_evaluation"]["task_runs"]["copa"]
    assert persisted["results"]["copa"]["acc,none"] == 0.7
    assert task_run["status"] == "skipped"
    assert task_run["completed_at"]
    assert persisted["guarania_evaluation"]["status"] == "incomplete"


def test_analysis_selects_latest_task_across_canonical_and_legacy_paths(
    tmp_path: Path,
) -> None:
    evaluation_root = tmp_path / "evaluation"
    canonical_path = (
        evaluation_root
        / "experiments"
        / "gemma4_4b"
        / "full_C1_kuatia"
        / "english_benchmarks"
        / "english_copa"
        / "results.json"
    )
    legacy_path = (
        canonical_path.parents[1]
        / "single_benchmark"
        / "english_copa_acc"
        / "results.json"
    )

    def write_result(path: Path, completed_at: str, score: float, shots: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "date": completed_at,
                    "results": {
                        "english_copa": {
                            "acc,none": score,
                            "acc_stderr,none": 0.01,
                        }
                    },
                    "groups": {},
                    "configs": {
                        "english_copa": {
                            "task": "english_copa",
                            "test_split": "validation",
                            "num_fewshot": shots,
                        }
                    },
                    "n-shot": {"english_copa": shots},
                    "n-samples": {"english_copa": {"effective": int(score * 1000)}},
                    "guarania_evaluation": {
                        "task_runs": {
                            "english_copa": {"completed_at": completed_at}
                        }
                    },
                }
            ),
            encoding="utf-8",
        )

    write_result(canonical_path, "2026-10-01T00:00:00+00:00", 0.5, 0)
    write_result(legacy_path, "2026-10-02T00:00:00+00:00", 0.7, 2)

    rows = analyze_eval_results.analyze_results(
        str(evaluation_root), ("gemma4_4b",), ("experiments",)
    )
    assert len(rows) == 1
    assert rows[0]["english_copa_acc"] == 0.5
    counts = analyze_eval_results.collect_metric_sample_counts(
        str(evaluation_root), ("gemma4_4b",), ("experiments",)
    )
    assert counts["english_copa_acc"] == 500
    technical_rows = analyze_eval_results.technical_sheet_rows(
        str(evaluation_root), ("gemma4_4b",), ("experiments",)
    )
    assert len(technical_rows) == 1
    assert technical_rows[0]["num_fewshot"] == 0
    assert technical_rows[0]["instances"] == 500

    write_result(canonical_path, "2026-10-03T00:00:00+00:00", 0.8, 1)
    rows = analyze_eval_results.analyze_results(
        str(evaluation_root), ("gemma4_4b",), ("experiments",)
    )
    assert rows[0]["english_copa_acc"] == 0.8


def test_analysis_prefers_canonical_result_on_timestamp_tie(tmp_path: Path) -> None:
    evaluation_root = tmp_path / "evaluation"
    canonical_path = (
        evaluation_root
        / "experiments"
        / "gemma4_4b"
        / "base"
        / "english_benchmarks"
        / "english_copa"
        / "results.json"
    )
    legacy_path = (
        canonical_path.parents[1] / "single_benchmark" / "english_copa" / "results.json"
    )
    for path, value in ((canonical_path, 0.8), (legacy_path, 0.4)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "date": "2026-10-01T00:00:00+00:00",
                    "results": {"english_copa": {"acc,none": value}},
                    "groups": {},
                }
            ),
            encoding="utf-8",
        )

    rows = analyze_eval_results.analyze_results(
        str(evaluation_root), ("gemma4_4b",), ("experiments",)
    )
    assert rows[0]["english_copa_acc"] == 0.8


def test_analysis_falls_back_to_legacy_result_when_canonical_is_missing(
    tmp_path: Path,
) -> None:
    evaluation_root = tmp_path / "evaluation"
    legacy_path = (
        evaluation_root / "experiments" / "gemma4_4b" / "base"
        / "english_benchmarks" / "single_benchmark" / "english_copa" / "results.json"
    )
    legacy_path.parent.mkdir(parents=True)
    legacy_path.write_text(
        json.dumps({"results": {"english_copa": {"acc,none": 0.64}}}),
        encoding="utf-8",
    )

    rows = analyze_eval_results.analyze_results(
        str(evaluation_root), ("gemma4_4b",), ("experiments",)
    )
    assert rows[0]["english_copa_acc"] == 0.64


def test_analysis_reports_shared_group_metric_once_across_task_files(
    tmp_path: Path,
) -> None:
    evaluation_root = tmp_path / "evaluation"
    variant_path = evaluation_root / "experiments" / "gemma4_4b" / "base"
    for index, task_name in enumerate(("english_copa", "english_wnli"), start=1):
        result_path = (
            variant_path / "english_benchmarks" / task_name / "results.json"
        )
        result_path.parent.mkdir(parents=True)
        result_path.write_text(
            json.dumps({
                "date": f"2026-10-0{index}T00:00:00+00:00",
                "results": {task_name: {"acc,none": 0.5}},
                "groups": {"shared_group": {"acc,none": index / 10}},
                "group_subtasks": {"shared_group": ["english_copa", "english_wnli"]},
            }),
            encoding="utf-8",
        )

    artifacts = analyze_eval_results.selected_result_artifacts(
        str(evaluation_root), ("gemma4_4b",), ("experiments",)
    )
    group_artifacts = [data for _, data in artifacts if "shared_group" in data.get("groups", {})]
    assert len(group_artifacts) == 1
    assert group_artifacts[0]["groups"]["shared_group"]["acc,none"] == 0.2


def test_single_benchmark_configs_use_task_specific_output_paths() -> None:
    matrix = generate_eval_configs.load_yaml(
        "configs/evaluation/gemma4-12_eval_matrix.yaml"
    )
    task_name, suite_name = eval_benchmark.find_benchmark_task(
        matrix, "mmlu", "gn", "smoke"
    )
    metrics = eval_benchmark.configured_metrics(matrix, task_name, suite_name)
    configs = eval_benchmark.build_run_configs(
        matrix,
        "smoke",
        task_name,
        suite_name,
        metrics,
        cpt_method=None,
        lora_rank=None,
        dataset_configuration=None,
    )

    assert {config["metadata"]["variant"] for config in configs} == {
        "base",
        "lora_r64_C1_kuatia",
    }
    assert all(
        config["output_path"].endswith(
            "/guarani_benchmarks/guarani_global_mmlu_lite"
        )
        for config in configs
    )

    flores_task = "guarani_flores_plus_eng_to_grn"
    flores_config = {
        "output_path": "/outputs/evaluation/experiments/gemma4_12b/base/flores_plus",
        "metadata": {"suite": "flores_plus"},
    }
    assert eval_config.task_result_output_path(flores_config, flores_task).endswith(
        f"/base/{flores_task}"
    )


def test_language_filter_uses_the_profile_task_output_path() -> None:
    task_name = "spanish_global_mmlu_lite"
    config = {
        "output_path": "/outputs/evaluation/experiments/gemma4_12b/base/global_mmlu_lite",
        "metadata": {"suite": "global_mmlu_lite"},
        "tasks": ["guarani_global_mmlu_lite", task_name],
    }

    filtered = eval_profile.filter_config_for_language(config, "es")

    assert filtered is not None
    assert filtered["tasks"] == [task_name]
    assert eval_config.task_result_output_path(filtered, task_name).endswith(
        f"/spanish_benchmarks/{task_name}"
    )


def test_merge_rows_rejects_conflicting_metrics() -> None:
    row = {
        "model_key": "gemma4_12b",
        "variant": "base",
        "profiles": "experiments",
        "training_method": "base",
        "corpus": None,
        "eval_corpus": None,
        "lora_rank": None,
        "evaluation_status": "complete",
        "skipped_tasks": "",
        "benchmark_acc": 0.5,
    }

    with pytest.raises(ValueError, match="Conflicting metric benchmark_acc"):
        analyze_eval_results.merge_rows([row, row | {"benchmark_acc": 0.6}])


def test_merge_rows_combines_non_overlapping_metrics() -> None:
    row = {
        "model_key": "gemma4_12b",
        "variant": "base",
        "profiles": "experiments",
        "training_method": "base",
        "corpus": None,
        "eval_corpus": None,
        "lora_rank": None,
        "evaluation_status": "complete",
        "skipped_tasks": "",
        "benchmark_acc": 0.5,
    }

    assert analyze_eval_results.merge_rows(
        [row, row | {"benchmark_f1": 0.6}]
    ) == [row | {"benchmark_f1": 0.6}]


def test_benchmark_table_matches_grouped_report_format(tmp_path: Path) -> None:
    base = {
        "model_key": "gemma4_4b",
        "variant": "base",
        "training_method": "base",
        "global_mmlu_lite_acc": 0.3875,
        "global_mmlu_lite_acc_stderr": 0.0125,
        "guarani_2m_belebele_acc": 0.43,
        "guarani_multiwikiqa_f1": 0.2021,
        "spanish_global_mmlu_lite_acc": 0.6325,
        "english_global_mmlu_lite_acc": 0.70,
        "guarani_flores200_eng_to_grn_bleu": 0.67,
        "guarani_flores200_eng_to_grn_chrf_plus_plus": 3.4,
    }
    variant = base | {
        "variant": "full_C1_kuatia",
        "training_method": "full",
        "corpus": "C1_kuatia",
        "global_mmlu_lite_acc": 0.325,
        "global_mmlu_lite_acc_stderr": 0.005,
        "guarani_2m_belebele_acc": 0.4667,
        "guarani_multiwikiqa_f1": 0.2874,
        "spanish_global_mmlu_lite_acc": 0.5625,
        "english_global_mmlu_lite_acc": 0.665,
        "guarani_flores200_eng_to_grn_bleu": 0.89,
        "guarani_flores200_eng_to_grn_chrf_plus_plus": 4.0,
    }

    sample_counts = {
        "global_mmlu_lite_acc": 2,
        "guarani_2m_belebele_acc": 2,
        "guarani_multiwikiqa_f1": 2,
        "spanish_global_mmlu_lite_acc": 2,
        "english_global_mmlu_lite_acc": 2,
        "guarani_flores200_eng_to_grn_bleu": 2,
    }
    rows, columns = analyze_eval_results.benchmark_table(
        [base, variant], "all", sample_counts
    )
    output_path = tmp_path / "evaluation_score_by_benchmark.md"
    analyze_eval_results.write_benchmark_markdown(
        str(output_path), rows, columns, ("gemma4_4b",), [base, variant]
    )
    report = output_path.read_text(encoding="utf-8")

    assert report.startswith("# Gemma4 4B (Full CPT)\n\n")
    assert report.index("| **Guarani** |") < report.index("| Average |")
    assert report.index("| Average |") < report.index("| **Spanish** |")
    assert report.index("| **Spanish** |") < report.index("| **English** |")
    assert report.index("| **English** |") < report.index("## Variant reference")
    assert report.index("| MultiWikiQA GN (F1) |") < report.index("| FLORES+ EN->GN (chrF++) |")
    assert report.index("| FLORES+ EN->GN (chrF++) |") < report.index("| Average | 26.34 | **27.98** | +1.64 |")
    assert "| **Translation** |" not in report
    assert "| Global MMLU Lite GN (acc) | **38.75 (36.30, 41.20)** | 32.50 (31.52, 33.48) | -6.25 |" in report
    assert "| Belebele GN (acc) | 43.00 | **46.67** | +3.67 |" in report
    assert "| Average | 26.34 | **27.98** | +1.64 |" in report
    assert "| benchmark | Gemma4 4B Base | Gemma4 4B | Gain Gemma4 4B |" in report
    assert "(-95% CI, +95% CI)" not in report
    assert "FLORES+ EN->GN (chrF++)" in report
    assert "FLORES+ EN->GN (BLEU)" not in report
    assert "Average of en benchmarks" not in report
    assert "## Variant reference\n* C1: Kuatia" in report
    assert ">[!Note]" in report
    assert "Token totals are the number of tokens" in report
    assert "| Instances |" not in report
    assert "Gain columns show signed score-point differences" in report
    assert "Values in parentheses are the lower and upper bounds of an approximate 95% confidence interval" in report
    mmlu_row = next(row for row in rows if row.get("benchmark") == "Global MMLU Lite GN (acc)")
    assert mmlu_row["_standard_errors"] == {"Gemma4 4B Base": 1.25, "Gemma4 4B": 0.5}
    assert "standard_errors" not in columns
    assert "_standard_errors" not in report

    average_rows, average_columns = analyze_eval_results.language_average_table(
        [base, variant]
    )
    assert [row['variant'] for row in average_rows] == ['Gemma4 4B Base', 'Gemma4 4B']
    average_path = tmp_path / "evaluation_average_score_by_language.md"
    analyze_eval_results.write_language_average_markdown(
        str(average_path), average_rows, average_columns
    )
    average_report = average_path.read_text(encoding="utf-8")
    assert average_report.startswith("# Gemma4 4B (Full CPT)\n\n")
    assert "| Variant | Guarani Average | Guarani Gain | English Average | English Gain | Spanish Average | Spanish Gain |" in average_report
    assert "95% confidence intervals" not in average_report
    assert "| Gemma4 4B |" in average_report
    assert "full_C1_kuatia" not in average_report
    assert "## Variant reference\n* C1: Kuatia" in average_report
    assert "Token totals are the number of tokens" in average_report
    assert ">[!Note]" in average_report
    assert "* C8: Kuatia without synthetic + 10% Spanish FineWeb-Edu + 10% FineWeb-Edu" in average_report

    filtered_rows, _ = analyze_eval_results.benchmark_table(
        [base, variant], "es", sample_counts
    )
    filtered_labels = [row["benchmark"] for row in filtered_rows]
    assert "**Spanish**" in filtered_labels
    assert "**Guarani**" not in filtered_labels
    assert "Global MMLU Lite ES (acc)" in filtered_labels
    assert "FLORES+ EN->GN (BLEU)" not in filtered_labels

    assert analyze_eval_results.benchmark_report_heading(
        ("gemma4_4b", "llama3_8b"),
        [base, variant, {"training_method": "lora"}],
    ) == "Gemma4 4B, Llama3 8B (Full CPT, LoRA)"


def test_language_average_report_explains_parenthetical_ci_without_header_suffix(
    tmp_path: Path,
) -> None:
    rows = [
        {
            "model_key": "gemma4_4b",
            "variant": "base",
            "training_method": "base",
            "guarani_average": 50.0,
            "guarani_average_stderr": 1.0,
            "guarani_gain_base": None,
            "guarani_is_base": True,
        },
        {
            "model_key": "gemma4_4b",
            "variant": "C7 (LoRA r64)",
            "training_method": "lora",
            "guarani_average": 60.0,
            "guarani_average_stderr": 0.5,
            "guarani_gain_base": 10.0,
            "guarani_is_base": False,
        },
    ]
    columns = ["variant", "guarani_average", "guarani_gain_base"]
    output_path = tmp_path / "evaluation_average_score_by_language.md"

    analyze_eval_results.write_language_average_markdown(
        str(output_path), rows, columns
    )
    report = output_path.read_text(encoding="utf-8")

    assert "| Variant | Guarani Average | Guarani Gain |" in report
    assert "(-95% CI, +95% CI)" not in report
    assert "60.00 (59.02, 60.98)" in report
    assert "Values in parentheses are the lower and upper bounds" in report


def test_task_specs_apply_matrix_overrides_per_task() -> None:
    specs = eval_config.task_specs_for_evaluation(
        ["arc_easy", "arc_challenge", "unconfigured_task"],
        {
            "arc_easy": {"num_fewshot": 0, "test_split": "validation"},
            "arc_challenge": {
                "num_fewshot": 25,
                "fewshot_split": "train",
                "test_split": "validation",
            },
        },
    )
    assert specs == [
        {"task": "arc_easy", "num_fewshot": 0, "test_split": "validation"},
        {
            "task": "arc_challenge",
            "num_fewshot": 25,
            "fewshot_split": "train",
            "test_split": "validation",
        },
        "unconfigured_task",
    ]


def test_mutated_task_data_bypasses_lm_eval_request_cache() -> None:
    task = SimpleNamespace()
    calls = []

    def build_all_requests(**kwargs: object) -> None:
        calls.append(kwargs)

    task.build_all_requests = build_all_requests
    eval_config._disable_request_cache_for_task_data(task)
    task.build_all_requests(cache_requests=True, rewrite_requests_cache=True)

    assert calls == [{'cache_requests': False, 'rewrite_requests_cache': False}]


def test_resolved_task_specs_apply_overrides_to_loaded_task_objects() -> None:
    class FakeTask:
        def __init__(self) -> None:
            self.config = {}
            self.fewshot_cfg = SimpleNamespace(split=None)

        def set_config(self, key: str, value: object) -> None:
            self.config[key] = value

    task = FakeTask()
    plain_task = FakeTask()
    loaded_tasks = {"local_task": task, "plain_task": plain_task}

    class FakeTaskManager:
        def load(self, name: str) -> dict[str, dict[str, FakeTask]]:
            return {"tasks": {name: loaded_tasks[name]}}

    resolved = eval_config.resolve_task_specs_for_evaluation(
        ["local_task", "plain_task"],
        {
            "local_task": {
                "num_fewshot": 5,
                "fewshot_split": "train",
                "test_split": "dev",
            }
        },
        FakeTaskManager(),
    )
    assert resolved == [task, plain_task]
    assert task.config == {
        "num_fewshot": 5,
        "fewshot_split": "train",
        "test_split": "dev",
    }
    assert task.fewshot_cfg.split == "train"


def test_evaluation_matrix_generates_per_task_fewshot_overrides() -> None:
    matrix = generate_eval_configs.load_yaml(
        "configs/evaluation/gemma4-4_eval_matrix.yaml"
    )
    config = generate_eval_configs.evaluation_config(
        matrix, "smoke", "english_benchmarks", "base", None, None
    )
    assert config.get("num_fewshot") is None
    assert config["task_overrides"]["arc_easy"]["num_fewshot"] == 0
    assert config["task_overrides"]["arc_challenge"] == {
        "metrics": ["acc_norm"],
        "num_fewshot": 25,
        "fewshot_split": "train",
        "test_split": "validation",
    }


def test_eval_task_overrides_reject_invalid_fewshot_values() -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        eval_config.task_specs_for_evaluation(
            ["arc_easy"], {"arc_easy": {"num_fewshot": -1}}
        )


def test_eval_profile_refreshes_configs_from_current_matrix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    written = []
    monkeypatch.setattr(
        generate_eval_configs,
        "write_yaml",
        lambda path, data, overwrite: written.append((path, data, overwrite)),
    )
    count = eval_profile.refresh_profile_configs("smoke", "gemma4_4b")
    assert count > 0
    assert count == len(written)
    assert all(overwrite for _, _, overwrite in written)
    assert any(
        data.get("task_overrides", {}).get("english_global_mmlu_lite", {}).get(
            "num_fewshot"
        ) == 5
        for _, data, _ in written
    )


def test_benchmark_stderr_uses_the_selected_fallback_metric() -> None:
    spec = {
        "metrics": ("primary_acc_norm", "fallback_acc"),
        "scale": 100.0,
        "label": "Example GN",
    }
    row = {
        "fallback_acc": 0.4,
        "fallback_acc_stderr": 0.03,
        "primary_acc_norm_stderr": 0.01,
    }
    assert analyze_eval_results.benchmark_standard_error(row, spec) == 3.0
    assert analyze_eval_results.benchmark_standard_error(
        {"fallback_acc": 0.4, "fallback_acc_stderr": "N/A"}, spec
    ) is None


def test_mgsm_reports_only_flexible_extract_metric(tmp_path: Path) -> None:
    evaluation_root = tmp_path / "evaluation"
    result_path = (
        evaluation_root / "experiments" / "gemma4_4b" / "base"
        / "guarani_benchmarks" / "guarani_mgsm_direct" / "results.json"
    )
    data = {
        "metadata": {
            "profile": "experiments",
            "model_key": "gemma4_4b",
            "variant": "base",
        },
        "results": {
            "guarani_mgsm_direct": {
                "exact_match,remove_whitespace": 0.41,
                "exact_match_stderr,remove_whitespace": 0.02,
                "exact_match,flexible-extract": 0.53,
                "exact_match_stderr,flexible-extract": 0.03,
                "exact_match": 0.47,
            },
            "guarani_wnli": {"acc,none": 0.7},
        },
        "groups": {},
    }

    rows = analyze_eval_results.extract_result_records(
        str(result_path), str(evaluation_root), data
    )
    assert len(rows) == 1
    assert rows[0]["guarani_mgsm_direct_exact_match_flexible_extract"] == 0.53
    assert rows[0]["guarani_mgsm_direct_exact_match_flexible_extract_stderr"] == 0.03
    assert "guarani_mgsm_direct_exact_match_remove_whitespace" not in rows[0]
    assert "guarani_mgsm_direct_exact_match" not in rows[0]
    assert rows[0]["guarani_wnli_acc"] == 0.7


def test_language_average_standard_error_propagates_available_metrics() -> None:
    row = {
        "global_mmlu_lite_acc": 0.5,
        "global_mmlu_lite_acc_stderr": 0.01,
        "guarani_mgsm_direct_exact_match_flexible_extract": 0.9,
        "guarani_mgsm_cot_exact_match": 0.6,
        "guarani_mgsm_cot_exact_match_stderr": 0.02,
    }
    assert analyze_eval_results.language_average_standard_error(row, "gn") == pytest.approx(
        (1**2 + 2**2) ** 0.5 / 2
    )
    assert analyze_eval_results.language_average_standard_error(
        row | {"guarani_mgsm_cot_exact_match_stderr": "N/A"}, "gn"
    ) is None
    average_rows, columns = analyze_eval_results.language_average_table([row])
    assert average_rows[0]["guarani_average_stderr"] == pytest.approx(
        (1**2 + 2**2) ** 0.5 / 2
    )
    assert "guarani_average_stderr" not in columns


def test_language_average_includes_flores_chrf_but_not_bleu_and_formats_ci(
    tmp_path: Path,
) -> None:
    row = {
        "model_key": "gemma4_4b",
        "variant": "base",
        "training_method": "base",
        "global_mmlu_lite_acc": 0.5,
        "global_mmlu_lite_acc_stderr": 0.01,
        "guarani_flores200_eng_to_grn_chrf_plus_plus": 50.0,
        "guarani_flores200_eng_to_grn_chrf_plus_plus_stderr": 0.02,
        "guarani_flores200_eng_to_grn_bleu": 70.0,
        "guarani_flores200_eng_to_grn_bleu_stderr": 5.0,
    }
    assert analyze_eval_results.language_average_score(row, "gn") == 50.0
    average_rows, columns = analyze_eval_results.language_average_table([row])
    output_path = tmp_path / "average.md"
    analyze_eval_results.write_language_average_markdown(
        str(output_path), average_rows, columns
    )
    report = output_path.read_text(encoding="utf-8")
    assert "| Gemma4 4B Base | **50.00 (49.02, 50.98)** | **--** |  | -- |  | -- |" in report
    assert analyze_eval_results.default_language_average_table_name() == (
        "evaluation_average_score_by_language.md"
    )


def test_technical_sheet_lists_task_configuration_metadata(tmp_path: Path) -> None:
    evaluation_root = tmp_path / "evaluation"
    result_dir = evaluation_root / "experiments" / "gemma4_4b" / "full_C1_kuatia" / "guarani_benchmarks"
    result_dir.mkdir(parents=True)
    result = {
        "metadata": {
            "model_key": "gemma4_4b",
            "variant": "full_C1_kuatia",
            "profile": "experiments",
        },
        "results": {"guarani_wnli": {"acc,none": 0.7, "sample_len": 49}},
        "configs": {
            "guarani_wnli": {
                "task": "guarani_wnli",
                "dataset_name": None,
                "num_fewshot": 5,
                "test_split": "dev",
            }
        },
        "n-shot": {"guarani_wnli": 5},
        "n-samples": {"guarani_wnli": {"original": 49, "effective": 49}},
    }
    (result_dir / "results.json").write_text(json.dumps(result), encoding="utf-8")
    benchmark_rows = analyze_eval_results.technical_sheet_rows(
        str(evaluation_root), ("gemma4_4b",), ("experiments",)
    )
    variant_rows = analyze_eval_results.unique_variant_rows(
        [
            {
                "model_key": "gemma4_4b",
                "variant": "full_C1_kuatia",
                "training_method": "full",
                "corpus": "C1_kuatia",
            }
        ]
    )
    output_path = tmp_path / "technical_sheet.md"
    analyze_eval_results.write_technical_sheet(
        str(output_path), variant_rows, benchmark_rows
    )
    report = output_path.read_text(encoding="utf-8")
    assert "Full CPT" in report
    assert "WNLI" in report
    assert "Guarani (GN)" in report
    assert "| 49 | 5 | dev |" in report


def test_perplexity_report_uses_short_variant_headers_and_reference(tmp_path: Path) -> None:
    variants = [
        {
            "model_key": "gemma4_4b",
            "variant": "base",
            "training_method": "base",
            "eval_corpus": "coreguapa",
            "word_perplexity": 100.0,
            "byte_perplexity": 5.0,
            "bits_per_byte": 2.3,
        },
        {
            "model_key": "gemma4_4b",
            "variant": "full_C1_kuatia",
            "training_method": "full",
            "corpus": "C1_kuatia",
            "eval_corpus": "coreguapa",
            "word_perplexity": 10.0,
            "byte_perplexity": 2.0,
            "bits_per_byte": 1.1,
        },
    ]
    table_rows, columns = analyze_eval_results.perplexity_table(variants)
    output_path = tmp_path / "evaluation_perplexity.md"
    analyze_eval_results.write_perplexity_markdown(
        str(output_path), table_rows, columns, variants
    )
    report = output_path.read_text(encoding="utf-8")
    assert report.startswith("# Gemma4 4B (Full CPT)\n\n")
    assert "| Perplexity metric | Gemma4 4B Base | Gemma4 4B |" in report
    assert "| word perplexity | 100.00 | **10.00** |" in report
    assert "coreguapa" not in report.lower()
    assert "## Variant reference" in report
    assert ">[!Note]" in report
    assert "Token totals are the number of tokens" in report


def test_percentage_by_benchmark_csv_includes_variant_confidence_intervals(
    tmp_path: Path,
) -> None:
    metric = "global_mmlu_lite_acc_norm"
    base = {
        "model_key": "gemma4_4b",
        "variant": "base",
        "training_method": "base",
        metric: 0.5,
        f"{metric}_stderr": 0.01,
    }
    c1 = base | {
        "variant": "full_C1_kuatia",
        "training_method": "full",
        "corpus": "C1_kuatia",
        metric: 0.6,
        f"{metric}_stderr": 0.02,
        f"{metric}_gain_base": 20.0,
    }
    output_path = tmp_path / analyze_eval_results.default_pretty_output_name(
        ("gemma4_4b",)
    )
    analyze_eval_results.pretty_report_csv(
        str(output_path),
        [base, c1],
        [metric, f"{metric}_gain_base"],
        {metric: 400},
    )
    report = output_path.read_text(encoding="utf-8")
    assert output_path.name == "evaluation_percentage_by_benchmark_gemma4_4b.csv"
    assert "Instances" not in report
    assert "Metric,Gemma4 4B Base,CI Gemma4 4B Base,Gemma4 4B,CI Gemma4 4B" in report
    assert '0.500,"[0.480, 0.520]",0.600,"[0.561, 0.639]"' in report
    assert "Gain Global MMLU Lite Normalized Accuracy,--,,20.00%," in report


def test_new_guarani_tasks_use_distinct_fewshot_and_scored_splits() -> None:
    mmlu = eval_config.load_lm_eval_task_yaml(
        "evaluation/lm_eval_tasks/guarani_global_mmlu_lite.yaml"
    )
    mgsm = eval_config.load_lm_eval_task_yaml(
        "evaluation/lm_eval_tasks/guarani_mgsm_cot.yaml"
    )
    wnli = eval_config.load_lm_eval_task_yaml(
        "evaluation/lm_eval_tasks/guarani_wnli.yaml"
    )
    assert set(mmlu["dataset_kwargs"]["data_files"]) == {"dev", "test"}
    assert set(mgsm["dataset_kwargs"]["data_files"]) == {"train", "test"}
    assert set(wnli["dataset_kwargs"]["data_files"]) == {"train", "dev"}

    for model in ("gemma4-2", "gemma4-4", "gemma4-12"):
        matrix = generate_eval_configs.load_yaml(
            f"configs/evaluation/{model}_eval_matrix.yaml"
        )
        suite = matrix["suites"]["guarani_benchmarks"]
        assert suite["tasks"] == [
            "guarani_mgsm_cot",
            "guarani_wnli",
            "guarani_piqa",
            "guarani_truthfulqa_mc1",
        ]
        assert suite["task_overrides"]["guarani_mgsm_cot"] == {
            "metrics": ["exact_match"],
            "num_fewshot": 8,
            "fewshot_split": "train",
            "test_split": "test",
        }
        assert suite["task_overrides"]["guarani_wnli"] == {
            "metrics": ["acc"],
            "num_fewshot": 5,
            "fewshot_split": "train",
            "test_split": "dev",
        }
        assert "guarani_benchmarks" in matrix["profiles"]["experiments"]["suites"]
        assert suite["task_overrides"]["guarani_truthfulqa_mc1"] == {
            "metrics": ["acc"],
            "num_fewshot": 6,
            "fewshot_split": "train",
            "test_split": "validation",
        }
        assert matrix["suites"]["global_mmlu_lite"]["task_overrides"][
            "guarani_global_mmlu_lite"
        ]["fewshot_split"] == "dev"


def test_guarani_piqa_is_zero_shot_and_available_as_a_benchmark() -> None:
    task = eval_config.load_lm_eval_task_yaml(
        "evaluation/lm_eval_tasks/guarani_piqa.yaml"
    )
    assert task["dataset_path"] == "guaran-ia/gn-piqa"
    assert task["num_fewshot"] == 0
    assert task["test_split"] == "test"
    assert task["doc_to_text"] == "{{prompt.strip()}}\nMbohovái:"
    assert task["doc_to_choice"] == "{{[solution0, solution1]}}"
    assert task["doc_to_target"] == "label"
    assert task["doc_to_decontamination_query"] == "prompt"
    assert [metric["metric"] for metric in task["metric_list"]] == ["acc_norm"]

    for model in ("gemma3-4", "gemma4-2", "gemma4-4", "gemma4-12"):
        matrix = generate_eval_configs.load_yaml(
            f"configs/evaluation/{model}_eval_matrix.yaml"
        )
        task_name, suite_name = eval_benchmark.find_benchmark_task(
            matrix, "piqa", "gn", "experiments"
        )
        assert (task_name, suite_name) == ("guarani_piqa", "guarani_benchmarks")
        assert matrix["suites"][suite_name]["task_overrides"][task_name] == {
            "metrics": ["acc_norm"],
            "num_fewshot": 0,
        }

    assert any(
        score_spec["label"] == "PIQA GN (acc_norm)"
        and "guarani_piqa_acc_norm" in score_spec["metrics"]
        for score_spec in analyze_eval_results.BENCHMARK_SCORE_SPECS
    )


def test_guarani_truthfulqa_task_is_added_to_all_evaluation_matrices() -> None:
    task = eval_config.load_lm_eval_task_yaml(
        "evaluation/lm_eval_tasks/guarani_truthfulqa_mc1.yaml"
    )
    assert task["dataset_path"] == "guaran-ia/gn-truthfulqa"
    assert task["dataset_name"] == "default"
    assert task["training_split"] == "train"
    assert task["test_split"] == "validation"
    assert task["doc_to_choice"] == "{{mc1_targets.choices}}"
    assert task["doc_to_target"] == 0

    for model in ("gemma3-4", "gemma3-12", "gemma4-2", "gemma4-4", "gemma4-12"):
        matrix = generate_eval_configs.load_yaml(
            f"configs/evaluation/{model}_eval_matrix.yaml"
        )
        suite = matrix["suites"]["guarani_benchmarks"]
        assert "guarani_truthfulqa_mc1" in suite["tasks"]
        assert suite["task_overrides"]["guarani_truthfulqa_mc1"] == {
            "metrics": ["acc"],
            "num_fewshot": 6,
            "fewshot_split": "train",
            "test_split": "validation",
        }
        assert eval_benchmark.find_benchmark_task(
            matrix, "truthfulqa", "gn", "experiments"
        ) == ("guarani_truthfulqa_mc1", "guarani_benchmarks")

    assert any(
        spec["label"] == "TruthfulQA-MC1 GN (acc)"
        and "guarani_truthfulqa_mc1_acc" in spec["metrics"]
        for spec in analyze_eval_results.BENCHMARK_SCORE_SPECS
    )


def test_guarani_truthfulqa_fallback_sample_is_random_once_then_reused(
    tmp_path: Path,
) -> None:
    class FakeRandom:
        def __init__(self, chosen: list[int]) -> None:
            self.chosen = chosen
            self.calls = 0

        def sample(self, population: range, count: int) -> list[int]:
            self.calls += 1
            assert count == len(self.chosen)
            assert set(self.chosen) <= set(population)
            return self.chosen

    rows = [{"id": index, "question": f"Q{index}"} for index in range(8)]
    manifest_path = str(tmp_path / "fewshot.json")
    first_random = FakeRandom([3, 1])
    first_dataset = {"train": rows[:4], "validation": rows[4:]}

    eval_config.prepare_guarani_truthfulqa_dataset(
        first_dataset, manifest_path, sample_indices=first_random
    )

    assert first_random.calls == 1
    assert [row["id"] for row in first_dataset["train"]] == [0, 1, 2, 3, 7, 5]
    assert [row["id"] for row in first_dataset["validation"]] == [4, 6]

    second_random = FakeRandom([0, 2])
    second_dataset = {"train": rows[:4], "validation": rows[4:]}
    eval_config.prepare_guarani_truthfulqa_dataset(
        second_dataset, manifest_path, sample_indices=second_random
    )

    assert second_random.calls == 0
    assert [row["id"] for row in second_dataset["train"]] == [0, 1, 2, 3, 7, 5]
    assert [row["id"] for row in second_dataset["validation"]] == [4, 6]


def test_guarani_truthfulqa_fallback_handles_missing_train_and_rejects_stale_cache(
    tmp_path: Path,
) -> None:
    class FakeRandom:
        def sample(self, population: range, count: int) -> list[int]:
            return list(population)[:count]

    rows = [{"id": index, "question": f"Q{index}"} for index in range(8)]
    manifest_path = str(tmp_path / "fewshot.json")
    dataset = {"validation": rows}
    eval_config.prepare_guarani_truthfulqa_dataset(
        dataset, manifest_path, sample_indices=FakeRandom()
    )

    assert [row["id"] for row in dataset["train"]] == list(range(6))
    assert [row["id"] for row in dataset["validation"]] == [6, 7]

    changed_dataset = {
        "validation": rows[:-1] + [{"id": 99, "question": "changed"}]
    }
    with pytest.raises(ValueError, match="does not match the current dataset"):
        eval_config.prepare_guarani_truthfulqa_dataset(
            changed_dataset, manifest_path, sample_indices=FakeRandom()
        )


def test_include_2_0_tasks_use_paper_protocol_and_zero_shot() -> None:
    from evaluation.lm_eval_tasks import utils

    class FakeDataset:
        column_names = ["country", "question", "choices", "answer"]

        def __init__(self, rows: list[dict[str, object]]) -> None:
            self.rows = rows

        def map(self, function: object) -> "FakeDataset":
            return FakeDataset([function(row) for row in self.rows])

        def filter(self, function: object) -> "FakeDataset":
            return FakeDataset([row for row in self.rows if function(row)])

        def __len__(self) -> int:
            return len(self.rows)

    source_row = {
        "country": "Paraguay",
        "question": "Mba'épa Paraguay retã táva guasu?",
        "choices": ["Asunción", "Encarnación", "Ciudad del Este", "Villarrica"],
        "answer": "A",
    }
    processed = utils.process_include_docs(FakeDataset([source_row]))
    assert processed.rows[0]["answer_letter"] == "A"
    assert processed.rows[0]["choices"] == source_row["choices"]
    include_prompt = utils.doc_to_include_text(processed.rows[0])
    assert "Question from Paraguay" in include_prompt
    assert "<answer>A/B/C/D</answer>" in include_prompt

    other_country_row = {**source_row, "country": "Argentina"}
    whitespace_country_row = {**source_row, "country": " Paraguay "}
    spanish_processed = utils.process_spanish_include_docs(
        FakeDataset([source_row, other_country_row, whitespace_country_row])
    )
    assert [row["country"] for row in spanish_processed.rows] == ["Paraguay"]

    class IncludeTask:
        def __init__(self) -> None:
            self.config = SimpleNamespace(test_split="test", process_docs=object())
            self.dataset = {"test": FakeDataset([source_row, other_country_row])}
            self.task_docs = self.dataset["test"]
            self.features = list(FakeDataset.column_names)
            self._training_docs = None
            self._fewshot_docs = None

        def set_config(self, key: str, value: object) -> None:
            setattr(self.config, key, value)

        def build_all_requests(self, **kwargs: object) -> dict[str, object]:
            return kwargs

    task = IncludeTask()
    assert eval_config._filter_spanish_include_task(task) == 1
    assert [row["country"] for row in task.dataset["test"].rows] == ["Paraguay"]
    assert task.config.process_docs is None
    assert task.task_docs is task.dataset["test"]
    assert task.build_all_requests(
        cache_requests=True, rewrite_requests_cache=True
    ) == {"cache_requests": False, "rewrite_requests_cache": False}

    assert (
        len(utils.process_include_docs(FakeDataset([source_row, other_country_row])).rows)
        == 2
    )
    with pytest.raises(ValueError, match="no documents.*Paraguay"):
        utils.process_spanish_include_docs(FakeDataset([other_country_row]))

    legacy_row = {
        "country": "Paraguay",
        "question": "Pregunta",
        "options": source_row["choices"],
        "answer": 3,
    }
    assert utils.process_include_docs(FakeDataset([legacy_row])).rows[0][
        "answer_letter"
    ] == "D"

    assert utils.process_include_results(
        {"answer_letter": "B"}, ["Reasoning\n<answer>B</answer>"]
    ) == {"em_hard": 1.0, "em_soft": 1.0}
    assert utils.process_include_results(
        {"answer_letter": "B"}, ["<answer>B. Madrid</answer>"]
    ) == {"em_hard": 0.0, "em_soft": 1.0}
    assert utils.process_include_results(
        {"answer_letter": "C"}, ["The answer is C."]
    ) == {"em_hard": 0.0, "em_soft": 1.0}


def test_local_copa_es_task_avoids_upstream_transformers_metrics_import() -> None:
    from evaluation.lm_eval_tasks import utils

    task_dir = Path(__file__).resolve().parents[1] / "evaluation/lm_eval_tasks"
    config = eval_config.load_lm_eval_task_yaml(
        str(task_dir / "copa_es.yaml")
    )
    assert config["dataset_path"] == "BSC-LT/COPA-es"
    assert config["validation_split"] == "validation"
    assert config["test_split"] == "test"
    assert config["process_docs"] == "utils.process_docs_copa_es"
    assert config["doc_to_choice"] == "{{[choice1, choice2]}}"
    assert config["doc_to_target"] == "{{choice1 if label == 0 else choice2}}"

    class FakeDataset:
        def __init__(self, rows: list[dict[str, object]]) -> None:
            self.rows = rows

        def map(self, function: object) -> "FakeDataset":
            return FakeDataset([function(row) for row in self.rows])

    processed = utils.process_docs_copa_es(
        FakeDataset([{"choice1": "El Retrete", "choice2": "El agua"}])
    )
    assert processed.rows == [{"choice1": "el Retrete", "choice2": "el agua"}]
    assert utils.process_include_results(
        {"answer_letter": "D"}, ["I cannot determine the answer."]
    ) == {"em_hard": 0.0, "em_soft": 0.0}

    for task_name, config_name in (
        ("guarani_include_2_0", "guarani"),
        ("spanish_include_2_0", "spanish"),
    ):
        task = eval_config.load_lm_eval_task_yaml(
            str(task_dir / f"{task_name}.yaml")
        )
        assert task["dataset_path"] == "epfl-nlp/include-2.0"
        assert task["dataset_name"] == config_name
        assert task["test_split"] == "test"
        assert task["num_fewshot"] == 0
        assert [item["metric"] for item in task["metric_list"]] == [
            "em_hard",
            "em_soft",
        ]
        expected_processor = (
            "utils.process_spanish_include_docs"
            if task_name == "spanish_include_2_0"
            else "utils.process_include_docs"
        )
        assert task["process_docs"] == expected_processor

    for model in ("gemma3-4", "gemma4-2", "gemma4-4", "gemma4-12"):
        matrix = generate_eval_configs.load_yaml(
            f"configs/evaluation/{model}_eval_matrix.yaml"
        )
        suite = matrix["suites"]["include_2_0"]
        assert suite["tasks"] == ["guarani_include_2_0", "spanish_include_2_0"]
        assert "include_2_0" in matrix["profiles"]["experiments"]["suites"]
        config = generate_eval_configs.evaluation_config(
            matrix, "experiments", "include_2_0", "base", None, None
        )
        assert not config.get("apply_chat_template", False)
        assert not config.get("system_instruction")
        assert config["task_overrides"]["guarani_include_2_0"]["num_fewshot"] == 0
        assert config["task_overrides"]["spanish_include_2_0"]["num_fewshot"] == 0

        for language, task_name in (
            ("gn", "guarani_include_2_0"),
            ("es", "spanish_include_2_0"),
        ):
            assert eval_benchmark.find_benchmark_task(
                matrix, "include", language, "experiments"
            ) == (task_name, "include_2_0")

    assert {
        score_spec["label"]
        for score_spec in analyze_eval_results.BENCHMARK_SCORE_SPECS
        if "INCLUDE 2.0" in score_spec["label"]
    } == {"INCLUDE 2.0 GN (em_soft)", "INCLUDE 2.0 ES (em_soft)"}
    report_rows, _ = analyze_eval_results.benchmark_table(
        [
            {
                "model_key": "gemma4_4b",
                "variant": "base",
                "training_method": "base",
                "guarani_include_2_0_em_soft": 0.71,
                "spanish_include_2_0_em_soft": 0.82,
            }
        ],
        "all",
        {},
    )
    assert {row["benchmark"] for row in report_rows} >= {
        "INCLUDE 2.0 GN (em_soft)",
        "INCLUDE 2.0 ES (em_soft)",
    }


def test_spanish_wnli_uses_csv_files_instead_of_dataset_script() -> None:
    task = eval_config.load_lm_eval_task_yaml(
        "evaluation/lm_eval_tasks/wnli_es.yaml"
    )
    assert task["dataset_path"] == "csv"
    assert set(task["dataset_kwargs"]["data_files"]) == {
        "train",
        "validation",
        "test",
    }
    assert task["dataset_kwargs"]["data_files"]["validation"].endswith(
        "wnli-dev-es.csv"
    )
    assert task["output_type"] == "multiple_choice"
    assert task["metric_list"][0]["metric"] == "acc"


def test_mgsm_cot_across_languages() -> None:
    for path in Path("configs/evaluation").glob("*_eval_matrix.yaml"):
        suites = generate_eval_configs.load_yaml(str(path))["suites"]
        for language, name in (
            ("guarani", "guarani_mgsm_cot"),
            ("english", "english_mgsm_cot"),
            ("spanish", "spanish_mgsm_cot"),
        ):
            suite = suites[f"{language}_benchmarks"]
            assert [t for t in suite["tasks"] if "mgsm" in t] == [name]
            task = eval_config.load_lm_eval_task_yaml(f"evaluation/lm_eval_tasks/{name}.yaml")
            assert task["doc_to_target"] == "utils.mgsm_target"
            assert task["process_results"] == "utils.mgsm_results"
            assert task["num_fewshot"] == 8
            assert task["generation_kwargs"]["do_sample"] is False
            settings = suite["task_overrides"][name]
            assert settings["num_fewshot"] == 8
            assert settings["fewshot_split"] == "train"
            assert settings.get("test_split", "test") == "test"
            assert settings["metrics"] == ["exact_match"]


def test_mgsm_cot_targets() -> None:
    from evaluation.lm_eval_tasks import utils

    for prefix in ("Step-by-Step Answer:", "Respuesta paso a paso:"):
        assert utils.mgsm_target({"answer": prefix + " 2 + 2 = 4."}) == "2 + 2 = 4."
    assert utils.mgsm_target({"answer_number": 4}) == "4"


def test_mgsm_numerical_scoring() -> None:
    from evaluation.lm_eval_tasks.utils import mgsm_results

    for response, target, expected in [
        ("The answer is $243.00.", 243, 1),
        ("La respuesta es 27.000 dólares.", 27000, 1),
        ("−20.", 20, 0),
        ("0,5", 5, 0),
        ("La respuesta es 9,00. (2 pasos)", 9, 1),
        ("$1,234.00", 1234, 1),
        ("16.50", 16, 0),
        ("", 0, 0),
    ]:
        assert mgsm_results({"answer_number": target}, [response]) == {"exact_match": expected}
