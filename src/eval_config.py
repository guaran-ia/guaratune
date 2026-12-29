#!/usr/bin/env python3
"""Run one generated lm-evaluation-harness config."""

from __future__ import annotations

import hashlib
from functools import wraps
import click
import importlib
import importlib.util
import json
import os
import random
import tempfile
import yaml
from datetime import datetime, timezone

from src.train_config import DEFAULT_SECRET_ENV_FILE, load_env_file, normalize_hf_token_env
from typing import Any


MGSM_COT_TASKS = {'guarani_mgsm_cot', 'english_mgsm_cot', 'spanish_mgsm_cot'}

# Local JSONL versions are used when present; otherwise these tasks load the
# equivalent Guarani dataset directly through the Hugging Face datasets loader.
HUGGING_FACE_EVALUATION_FALLBACKS = {
    'guarani_mgsm_direct': 'guaran-ia/gn-mgsm',
    'guarani_mgsm_cot': 'guaran-ia/gn-mgsm',
    'guarani_global_mmlu_lite': 'guaran-ia/gn-global-mmlu-lite',
    'guarani_wnli': 'guaran-ia/gn-wnli',
}
HUGGING_FACE_EVALUATION_FALLBACK_TEST_SPLITS = {
    'guarani_mgsm_direct': 'test',
    'guarani_mgsm_cot': 'test',
    'guarani_global_mmlu_lite': 'test',
    'guarani_wnli': 'dev',
}
GUARANI_TRUTHFULQA_TASK = 'guarani_truthfulqa_mc1'
GUARANI_TRUTHFULQA_DATASET = 'guaran-ia/gn-truthfulqa'
GUARANI_TRUTHFULQA_FEWSHOT_COUNT = 6


if importlib.util.find_spec('lm_eval') is not None:
    lm_eval = importlib.import_module('lm_eval')
    TaskManager = importlib.import_module('lm_eval.tasks').TaskManager
    handle_non_serializable = importlib.import_module(
        'lm_eval.utils'
    ).handle_non_serializable
else:
    lm_eval = None
    TaskManager = None
    handle_non_serializable = None


def load_yaml(path: str) -> dict[str, Any]:
    """Load a YAML file as a dictionary.

    Args:
        path: YAML file path.

    Returns:
        Parsed YAML dictionary.

    Raises:
        ValueError: If the YAML file does not contain a mapping.
    """
    with open(path, 'r', encoding='utf-8') as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ValueError(f'YAML file must contain a mapping: {path}')

    return data


def load_lm_eval_task_yaml(path: str) -> dict[str, Any]:
    """Load an lm-eval task YAML file.

    Args:
        path: Task YAML file path.

    Returns:
        Parsed task configuration.
    """
    class Loader(yaml.SafeLoader):
        pass

    Loader.add_constructor(
        '!function', lambda loader, node: loader.construct_scalar(node)
    )
    with open(path, 'r', encoding='utf-8') as handle:
        data = yaml.load(handle, Loader=Loader)

    if not isinstance(data, dict):
        raise ValueError(f'Task YAML file must contain a mapping: {path}')

    return data


def looks_like_local_path(path: str) -> bool:
    """Return whether a model argument points to a local project path.

    Args:
        path: Model argument value.

    Returns:
        True when the value should exist on the local filesystem.
    """
    return path.startswith(('/', './', '../', 'outputs/'))


def iter_data_files(value: Any) -> list[str]:
    """Return dataset file paths from an lm-eval data_files value.

    Args:
        value: data_files config value.

    Returns:
        Flat list of configured dataset file paths.
    """
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        paths = []
        for item in value:
            paths.extend(iter_data_files(item))
        return paths
    if isinstance(value, dict):
        paths = []
        for item in value.values():
            paths.extend(iter_data_files(item))
        return paths

    return []


def missing_local_json_files(task_name: str, include_path: Any) -> list[str]:
    """Return missing local JSON files required by a task.

    Args:
        task_name: lm-eval task name.
        include_path: Local task include directory from the evaluation config.

    Returns:
        Missing local data file paths. Empty when the task is not a local JSON task
        or all required files exist.
    """
    if not include_path:
        return []

    task_path = os.path.join(str(include_path), f'{task_name}.yaml')
    if not os.path.isfile(task_path):
        return []

    task_config = load_lm_eval_task_yaml(task_path)
    if task_config.get('dataset_path') != 'json':
        return []

    dataset_kwargs = task_config.get('dataset_kwargs', {})
    if not isinstance(dataset_kwargs, dict):
        return []

    return [
        path
        for path in iter_data_files(dataset_kwargs.get('data_files'))
        if not os.path.exists(path)
    ]


def available_tasks(config: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    """Filter tasks whose required private local data is unavailable.

    Args:
        config: Evaluation config mapping.

    Returns:
        Task names that can be passed to lm-evaluation-harness and structured
        records for skipped tasks.
    """
    tasks = config.get('tasks', [])
    if not isinstance(tasks, list):
        raise ValueError('tasks must be a list.')

    available = []
    skipped = []
    for task in tasks:
        task_name = str(task)
        missing = missing_local_json_files(task_name, config.get('include_path'))
        if missing:
            if task_name in HUGGING_FACE_EVALUATION_FALLBACKS:
                print(
                    f'[fallback] {task_name}: local evaluation data is missing; '
                    f'loading {HUGGING_FACE_EVALUATION_FALLBACKS[task_name]} from Hugging Face',
                    flush=True,
                )
                available.append(task_name)
                continue
            missing_text = ', '.join(missing)
            print(
                f'[skip] {task_name}: missing local evaluation data: {missing_text}',
                flush=True,
            )
            skipped.append(
                {
                    'task': task_name,
                    'reason': 'missing_local_evaluation_data',
                    'paths': missing,
                }
            )
            continue

        available.append(task_name)

    return available, skipped


def require_lm_eval() -> None:
    """Validate that lm-evaluation-harness is importable.

    Args:
        None.

    Returns:
        None.

    Raises:
        ModuleNotFoundError: If lm-evaluation-harness is not installed.
    """
    if lm_eval is None or TaskManager is None or handle_non_serializable is None:
        raise ModuleNotFoundError(
            'lm-evaluation-harness is not installed. Install it on the GPU VM with:\n'
            '  pip install "lm_eval[hf]"'
        )


def require_evaluation_inputs(config_path: str) -> None:
    """Validate files required before launching evaluation.

    Args:
        config_path: Evaluation config path.

    Returns:
        None.

    Raises:
        FileNotFoundError: If a required file or directory is missing.
    """
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f'Evaluation config not found: {config_path}')

    config = load_yaml(config_path)
    include_path = config.get('include_path')
    if include_path and not os.path.isdir(str(include_path)):
        raise FileNotFoundError(f'lm-eval include_path not found: {include_path}')

    output_path = config.get('output_path')
    if output_path:
        os.makedirs(str(output_path), exist_ok=True)

    model_args = config.get('model_args', {})
    if not isinstance(model_args, dict):
        raise ValueError(f'model_args must be a mapping: {config_path}')

    for key in ('pretrained', 'tokenizer', 'peft'):
        value = model_args.get(key)
        if isinstance(value, str) and looks_like_local_path(value) and not os.path.exists(value):
            raise FileNotFoundError(f'Model argument {key} does not exist: {value}')


def prepare_environment(config: dict[str, Any]) -> None:
    """Prepare environment variables for an evaluation run.

    Args:
        config: Evaluation config mapping.

    Returns:
        None.
    """
    env_file = str(config.get('env_file') or DEFAULT_SECRET_ENV_FILE)
    env = os.environ.copy()
    if os.path.isfile(env_file):
        load_env_file(env_file, env)

    normalize_hf_token_env(env)
    env.setdefault(
        'LM_HARNESS_CACHE_PATH',
        str(config.get('cache_path') or 'outputs/evaluation/cache/requests'),
    )
    env.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.makedirs(env['LM_HARNESS_CACHE_PATH'], exist_ok=True)
    os.environ.update(env)


def serializable_results(results: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of lm-eval results without per-sample records.

    Args:
        results: Raw lm-eval result dictionary.

    Returns:
        Result dictionary suitable for summary storage.
    """
    return {key: value for key, value in results.items() if key != 'samples'}


TASK_RESULT_FIELDS = (
    'results',
    'groups',
    'group_subtasks',
    'configs',
    'versions',
    'higher_is_better',
    'n-shot',
    'n-samples',
)

LANGUAGE_BENCHMARK_SUITES = {
    'english_benchmarks': 'en',
    'spanish_benchmarks': 'es',
    'guarani_benchmarks': 'gn',
}
MULTILINGUAL_BENCHMARK_SUITES = {
    'global_mmlu_lite',
    'belebele',
    'multiwikiqa',
    'include_2_0',
    'flores_plus',
}


def task_result_output_path(config: dict[str, Any], task_name: str) -> str:
    """Return the canonical result directory for one benchmark task."""
    suite_name = str((config.get('metadata') or {}).get('suite') or '')
    output_path = os.path.normpath(str(config['output_path']))
    benchmark_suites = set(LANGUAGE_BENCHMARK_SUITES) | MULTILINGUAL_BENCHMARK_SUITES
    if suite_name not in benchmark_suites:
        return output_path

    # Benchmark-only configs may already point at their canonical task folder.
    if os.path.basename(output_path) == task_name:
        parent_name = os.path.basename(os.path.dirname(output_path))
        if parent_name in LANGUAGE_BENCHMARK_SUITES or suite_name == 'flores_plus':
            return output_path

    variant_path = os.path.dirname(output_path)
    if suite_name == 'flores_plus':
        return os.path.join(variant_path, task_name)

    language = LANGUAGE_BENCHMARK_SUITES.get(suite_name)
    if language is None:
        name = task_name.lower()
        if name.startswith(('guarani_', 'gn_')) or any(
            marker in name for marker in ('_grn', '_gn', 'grn_to_', 'gn_to_')
        ):
            language = 'gn'
        elif name.startswith(('spanish_', 'es_', 'spa_')) or any(
            marker in name for marker in ('_es', '_spa', 'spa_latn', 'spa_to_')
        ):
            language = 'es'
        elif name.startswith(('english_', 'en_', 'eng_')) or any(
            marker in name for marker in ('_en', '_eng', 'eng_latn', 'eng_to_')
        ):
            language = 'en'
        else:
            raise ValueError(
                f'Cannot infer benchmark language for task {task_name!r} '
                f'in suite {suite_name!r}.'
            )
    language_dir = {
        'en': 'english_benchmarks',
        'es': 'spanish_benchmarks',
        'gn': 'guarani_benchmarks',
    }[language]
    return os.path.join(variant_path, language_dir, task_name)


def _task_related_keys(
    task_names: set[str], *group_subtask_maps: Any
) -> tuple[set[str], set[str]]:
    """Expand task keys to include group results and subtasks affected by a rerun."""
    result_keys = set(task_names)
    group_keys = set(task_names)
    for mapping in group_subtask_maps:
        if not isinstance(mapping, dict):
            continue
        for group_name, subtasks in mapping.items():
            if not isinstance(subtasks, list):
                continue
            if str(group_name) in task_names or task_names.intersection(map(str, subtasks)):
                group_keys.add(str(group_name))
                result_keys.update(map(str, subtasks))
    return result_keys, group_keys


def _atomic_write_json(path: str, value: Any) -> None:
    """Atomically replace a JSON artifact after it has been fully serialized."""
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w',
            encoding='utf-8',
            dir=directory,
            prefix=f'.{os.path.basename(path)}.',
            suffix='.tmp',
            delete=False,
        ) as handle:
            temporary_path = handle.name
            json.dump(
                value,
                handle,
                default=handle_non_serializable,
                ensure_ascii=False,
                indent=2,
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def _read_json_file(path: str) -> Any:
    """Read one JSON artifact used by the task-level result merger."""
    with open(path, 'r', encoding='utf-8') as handle:
        return json.load(handle)


def _merge_task_artifacts(
    previous: dict[str, Any],
    current: dict[str, Any],
    *,
    executed_tasks: list[str],
    skipped_tasks: list[dict[str, Any]],
    completed_at: str,
    expected_tasks: list[str] | None = None,
    config_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Merge the latest evaluation into an existing result file by task."""
    previous_groups = previous.get('group_subtasks', {})
    current_groups = current.get('group_subtasks', {})
    current_results = current.get('results', {})
    current_group_results = current.get('groups', {})
    task_names = set(map(str, executed_tasks))
    if isinstance(current_results, dict):
        task_names.update(map(str, current_results))
    if isinstance(current_group_results, dict):
        task_names.update(map(str, current_group_results))

    replace_result_keys, replace_group_keys = _task_related_keys(
        task_names, previous_groups, current_groups
    )
    # Replacing one member also invalidates an aggregate group unless the current
    # evaluation computed a fresh aggregate for that group.
    affected_group_keys = set(replace_group_keys)
    if isinstance(previous_groups, dict):
        for group_name, subtasks in previous_groups.items():
            if isinstance(subtasks, list) and task_names.intersection(map(str, subtasks)):
                affected_group_keys.add(str(group_name))

    merged = dict(previous)
    for field in TASK_RESULT_FIELDS:
        old_value = previous.get(field, {})
        new_value = current.get(field, {})
        old_map = dict(old_value) if isinstance(old_value, dict) else {}
        new_map = dict(new_value) if isinstance(new_value, dict) else {}
        affected_keys = affected_group_keys if field in ('groups', 'group_subtasks') else replace_result_keys
        for key in affected_keys:
            old_map.pop(key, None)
        old_map.update(new_map)
        merged[field] = old_map

    # The top-level run metadata describes the latest invocation; task_runs holds
    # completion history for results that were retained from earlier runs.
    merged.update(
        {
            key: value
            for key, value in current.items()
            if key not in TASK_RESULT_FIELDS and key not in ('samples', 'guarania_evaluation')
        }
    )
    old_evaluation = previous.get('guarania_evaluation', {})
    if not isinstance(old_evaluation, dict):
        old_evaluation = {}
    if config_fingerprint and old_evaluation.get('config_fingerprint') != config_fingerprint:
        task_runs = {}
    else:
        prior_task_runs = old_evaluation.get('task_runs', {})
        task_runs = dict(prior_task_runs) if isinstance(prior_task_runs, dict) else {}
    skipped_by_name = {
        str(item.get('task')): item
        for item in skipped_tasks
        if isinstance(item, dict) and item.get('task')
    }
    for task_name in executed_tasks:
        task_runs[str(task_name)] = {
            'status': 'complete',
            'completed_at': completed_at,
            'last_attempt_at': completed_at,
        }
    for task_name in task_names.difference(set(map(str, executed_tasks))):
        task_runs[task_name] = {
            'status': 'complete',
            'completed_at': completed_at,
            'last_attempt_at': completed_at,
        }
    for task_name, skipped in skipped_by_name.items():
        prior_state = task_runs.get(task_name, {})
        prior = dict(prior_state) if isinstance(prior_state, dict) else {}
        if prior.get('status') == 'complete' and expected_tasks is not None:
            continue
        prior.update(
            {
                'status': 'skipped',
                'last_attempt_at': completed_at,
                'skip_reason': skipped.get('reason'),
            }
        )
        task_runs[task_name] = prior
    ordered_expected_tasks = list(expected_tasks or old_evaluation.get('expected_tasks', []))
    if ordered_expected_tasks:
        complete_tasks = [
            task_name
            for task_name in ordered_expected_tasks
            if isinstance(task_runs.get(task_name), dict)
            and task_runs[task_name].get('status') == 'complete'
        ]
        current_skips = [
            skipped_by_name[task_name]
            for task_name in ordered_expected_tasks
            if task_name in skipped_by_name
            and isinstance(task_runs.get(task_name), dict)
            and task_runs[task_name].get('status') == 'skipped'
        ]
        evaluation_status = (
            'complete'
            if len(complete_tasks) == len(ordered_expected_tasks)
            else 'incomplete'
        )
    else:
        complete_tasks = executed_tasks
        current_skips = skipped_tasks
        evaluation_status = 'incomplete' if skipped_tasks or not executed_tasks else 'complete'
    merged['guarania_evaluation'] = {
        'status': evaluation_status,
        'executed_tasks': complete_tasks,
        'skipped_tasks': current_skips,
        'task_runs': task_runs,
    }
    if config_fingerprint:
        merged['guarania_evaluation'].update(
            {
                'resume_version': 1,
                'config_fingerprint': config_fingerprint,
                'expected_tasks': ordered_expected_tasks,
            }
        )
    merged['date'] = completed_at
    return merged


def _record_mgsm_lengths(results: dict, task_name: str, model: Any) -> None:
    """Flag possible truncation using re-tokenized completions when samples exist."""
    samples = (results.get('samples') or {}).get(task_name, [])
    tokenizer = getattr(model, 'tokenizer', None)
    if not samples or tokenizer is None:
        return
    limit = results['configs'][task_name]['generation_kwargs']['max_gen_toks']
    for sample in samples:
        text = sample['resps'][0][0]
        size = len(tokenizer.encode(text, add_special_tokens=False))
        sample['response_tokens_estimate'] = size
        sample['possible_truncation'] = size >= limit


def write_results(
    output_path: str,
    results: dict[str, Any],
    *,
    executed_tasks: list[str],
    skipped_tasks: list[dict[str, Any]],
    expected_tasks: list[str] | None = None,
    config_fingerprint: str | None = None,
) -> None:
    """Write lm-eval results under the configured output directory.

    Args:
        output_path: Directory where evaluation artifacts are stored.
        results: Raw lm-eval result dictionary.
        executed_tasks: Tasks submitted to lm-evaluation-harness.
        skipped_tasks: Tasks skipped before evaluation with their reasons.

    Returns:
        None.
    """
    os.makedirs(output_path, exist_ok=True)
    summary_path = os.path.join(output_path, 'results.json')
    previous = _read_json_file(summary_path) if os.path.isfile(summary_path) else {}
    if not isinstance(previous, dict):
        previous = {}
    current = serializable_results(results)
    completed_at = datetime.now(timezone.utc).isoformat()
    summary = _merge_task_artifacts(
        previous,
        current,
        executed_tasks=executed_tasks,
        skipped_tasks=skipped_tasks,
        completed_at=completed_at,
        expected_tasks=expected_tasks,
        config_fingerprint=config_fingerprint,
    )
    _atomic_write_json(summary_path, summary)

    samples_path = os.path.join(output_path, 'samples.json')
    previous_samples = _read_json_file(samples_path) if os.path.isfile(samples_path) else {}
    if not isinstance(previous_samples, dict):
        previous_samples = {}
    current_samples = results.get('samples', {})
    if not isinstance(current_samples, dict):
        current_samples = {}
    replace_result_keys, _ = _task_related_keys(
        set(map(str, executed_tasks)),
        previous.get('group_subtasks', {}),
        current.get('group_subtasks', {}),
    )
    merged_samples = {
        key: value for key, value in previous_samples.items() if key not in replace_result_keys
    }
    merged_samples.update(current_samples)
    if merged_samples or os.path.isfile(samples_path):
        _atomic_write_json(samples_path, merged_samples)


def evaluation_config_fingerprint(config: dict[str, Any]) -> str:
    """Hash the normalized evaluation config to prevent resuming stale results."""
    serialized = json.dumps(
        config, sort_keys=True, ensure_ascii=False, default=str, separators=(',', ':')
    )
    return hashlib.sha256(serialized.encode('utf-8')).hexdigest()


def _read_results_summary(output_path: str) -> dict[str, Any]:
    summary_path = os.path.join(output_path, 'results.json')
    if not os.path.isfile(summary_path):
        return {}
    summary = _read_json_file(summary_path)
    return summary if isinstance(summary, dict) else {}


def _clear_result_artifacts(output_path: str) -> None:
    """Remove prior result payloads before a forced or incompatible rerun."""
    summary = _read_results_summary(output_path)
    for field in (*TASK_RESULT_FIELDS, 'config', 'date', 'samples'):
        summary.pop(field, None)
    summary_path = os.path.join(output_path, 'results.json')
    if summary:
        _atomic_write_json(summary_path, summary)
    elif os.path.isfile(summary_path):
        os.unlink(summary_path)
    samples_path = os.path.join(output_path, 'samples.json')
    if os.path.isfile(samples_path):
        os.unlink(samples_path)


def _has_task_result(summary: dict[str, Any], task_name: str) -> bool:
    """Check that a completed marker still has its persisted task result."""
    for field in ('results', 'groups'):
        values = summary.get(field, {})
        if isinstance(values, dict) and task_name in values:
            return True
    group_subtasks = summary.get('group_subtasks', {})
    return isinstance(group_subtasks, dict) and any(
        isinstance(subtasks, list) and task_name in map(str, subtasks)
        for subtasks in group_subtasks.values()
    )


def _write_resume_state(
    output_path: str,
    expected_tasks: list[str],
    config_fingerprint: str,
    *,
    reset: bool = False,
    updates: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Atomically persist task-level resume metadata in the results summary."""
    os.makedirs(output_path, exist_ok=True)
    summary = _read_results_summary(output_path)
    previous = summary.get('guarania_evaluation', {})
    if not isinstance(previous, dict):
        previous = {}

    same_run = (
        not reset
        and previous.get('resume_version') == 1
        and previous.get('config_fingerprint') == config_fingerprint
        and previous.get('expected_tasks') == expected_tasks
    )
    prior_runs = previous.get('task_runs', {})
    task_runs = dict(prior_runs) if same_run and isinstance(prior_runs, dict) else {}
    if not same_run:
        task_runs = {
            task_name: {'status': 'pending'} for task_name in expected_tasks
        }

    timestamp = datetime.now(timezone.utc).isoformat()
    for task_name, update in (updates or {}).items():
        if task_name not in expected_tasks:
            continue
        prior_state = task_runs.get(task_name, {})
        prior = dict(prior_state) if isinstance(prior_state, dict) else {}
        new_status = update.get('status')
        if prior.get('status') == 'complete' and new_status in ('running', 'skipped'):
            continue
        if new_status == 'failed':
            prior.pop('completed_at', None)
        prior.update(update)
        prior['last_attempt_at'] = timestamp
        if new_status == 'complete':
            prior['completed_at'] = timestamp
        task_runs[task_name] = prior

    # A completion marker is valid only while the corresponding result remains.
    for task_name in expected_tasks:
        state = task_runs.get(task_name, {})
        if (
            isinstance(state, dict)
            and state.get('status') == 'complete'
            and not _has_task_result(summary, task_name)
        ):
            task_runs[task_name] = {'status': 'pending'}

    complete_tasks = [
        task_name
        for task_name in expected_tasks
        if isinstance(task_runs.get(task_name), dict)
        and task_runs[task_name].get('status') == 'complete'
    ]
    skipped_tasks = [
        {
            'task': task_name,
            'reason': task_runs[task_name].get('skip_reason', 'unavailable'),
            **(
                {'paths': task_runs[task_name]['paths']}
                if 'paths' in task_runs[task_name]
                else {}
            ),
        }
        for task_name in expected_tasks
        if isinstance(task_runs.get(task_name), dict)
        and task_runs[task_name].get('status') == 'skipped'
    ]
    status = (
        'complete'
        if expected_tasks and len(complete_tasks) == len(expected_tasks)
        else 'incomplete'
    )
    summary['guarania_evaluation'] = {
        'status': status,
        'executed_tasks': complete_tasks,
        'skipped_tasks': skipped_tasks,
        'task_runs': task_runs,
        'resume_version': 1,
        'config_fingerprint': config_fingerprint,
        'expected_tasks': expected_tasks,
    }
    summary_path = os.path.join(output_path, 'results.json')
    _atomic_write_json(summary_path, summary)
    return task_runs


def _legacy_completed_tasks(
    summary: dict[str, Any], config: dict[str, Any], expected_tasks: list[str]
) -> list[str]:
    """Recognize complete legacy suite outputs that predate resume fingerprints."""
    evaluation = summary.get('guarania_evaluation', {})
    model_config = summary.get('config', {})
    if not isinstance(evaluation, dict) or not isinstance(model_config, dict):
        return []
    if evaluation.get('resume_version') is not None:
        return []
    if evaluation.get('status') != 'complete':
        return []
    if evaluation.get('executed_tasks') != expected_tasks or evaluation.get('skipped_tasks'):
        return []
    if model_config.get('model_args') != config.get('model_args', {}):
        return []
    if config.get('seed') is not None and model_config.get('random_seed') != config.get('seed'):
        return []
    if not all(_has_task_result(summary, task_name) for task_name in expected_tasks):
        return []
    return list(expected_tasks)


def prepare_resume_state(
    config: dict[str, Any], expected_tasks: list[str], *, resume: bool = False
) -> set[str]:
    """Load or initialize checkpoints and return tasks safe to skip."""
    output_path = str(config['output_path'])
    fingerprint = evaluation_config_fingerprint(config)
    summary = _read_results_summary(output_path)
    evaluation = summary.get('guarania_evaluation', {})
    if not isinstance(evaluation, dict):
        evaluation = {}

    if resume:
        if (
            evaluation.get('resume_version') == 1
            and evaluation.get('config_fingerprint') == fingerprint
            and evaluation.get('expected_tasks') == expected_tasks
        ):
            task_runs = evaluation.get('task_runs', {})
            completed = {
                task_name
                for task_name in expected_tasks
                if isinstance(task_runs, dict)
                and isinstance(task_runs.get(task_name), dict)
                and task_runs[task_name].get('status') == 'complete'
                and _has_task_result(summary, task_name)
            }
            _write_resume_state(
                output_path,
                expected_tasks,
                fingerprint,
                updates={
                    task_name: {'status': 'pending'}
                    for task_name in expected_tasks
                    if task_name not in completed
                    and isinstance(task_runs, dict)
                    and isinstance(task_runs.get(task_name), dict)
                    and task_runs[task_name].get('status') == 'complete'
                },
            )
            return completed

        legacy_completed = _legacy_completed_tasks(summary, config, expected_tasks)
        if legacy_completed:
            _write_resume_state(
                output_path,
                expected_tasks,
                fingerprint,
                reset=True,
                updates={task_name: {'status': 'complete'} for task_name in legacy_completed},
            )
            return set(legacy_completed)

    _clear_result_artifacts(output_path)
    _write_resume_state(
        output_path,
        expected_tasks,
        fingerprint,
        reset=True,
    )
    return set()


def task_specs_for_evaluation(
    tasks: list[str], task_overrides: Any
) -> list[str | dict[str, Any]]:
    """Attach per-task settings to the task specs passed to lm-eval."""
    if task_overrides is None:
        task_overrides = {}
    if not isinstance(task_overrides, dict):
        raise ValueError("task_overrides must be a mapping.")

    specs: list[str | dict[str, Any]] = []
    for task_name in tasks:
        overrides = task_overrides.get(task_name)
        if overrides is None:
            specs.append(task_name)
            continue
        if not isinstance(overrides, dict):
            raise ValueError(f"task_overrides for {task_name} must be a mapping.")
        invalid = set(overrides) - {
            "num_fewshot",
            "fewshot_split",
            "test_split",
            "metrics",
        }
        if invalid:
            raise ValueError(
                f"Unsupported task overrides for {task_name}: {', '.join(sorted(invalid))}"
            )
        num_fewshot = overrides.get("num_fewshot")
        if num_fewshot is not None and (
            not isinstance(num_fewshot, int)
            or isinstance(num_fewshot, bool)
            or num_fewshot < 0
        ):
            raise ValueError(
                f"num_fewshot for {task_name} must be a non-negative integer."
            )
        metrics = overrides.get("metrics")
        if metrics is not None and (
            not isinstance(metrics, list)
            or not metrics
            or any(not isinstance(metric, str) or not metric for metric in metrics)
            or len(set(metrics)) != len(metrics)
        ):
            raise ValueError(
                f"metrics for {task_name} must be a non-empty list of unique names."
            )
        specs.append({"task": task_name, **overrides})
    return specs


def _load_task_with_overrides(
    task_manager: Any, task_name: str, overrides: dict[str, Any] | None = None
) -> Any:
    """Load a registered task YAML and merge runtime overrides into it.

    ``TaskManager.load({"task": name, ...})`` interprets the mapping as a
    standalone inline task, so it does not inherit the registered YAML fields.
    Building from the registered entry preserves its prompt and processors.
    """
    if not overrides:
        return task_manager.load(task_name)['tasks'][task_name]

    entry = task_manager.task_index.get(task_name)
    if entry is None:
        raise KeyError(f'lm-eval task is not registered: {task_name}')
    task = task_manager._factory.build(
        entry,
        overrides={'task': task_name, **overrides},
        registry=task_manager.task_index,
    )
    return task_manager.load(task)['tasks'][task_name]


def _row_fingerprint(row: Any) -> str:
    """Return a stable digest for one dataset row."""
    payload = json.dumps(
        row, ensure_ascii=False, sort_keys=True, separators=(',', ':'), default=str
    )
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _split_fingerprint(split: Any) -> str:
    """Fingerprint an ordered dataset split by its row contents."""
    digest = hashlib.sha256()
    for row in split:
        digest.update(_row_fingerprint(row).encode('ascii'))
        digest.update(b'\n')
    return digest.hexdigest()


def _select_dataset_rows(dataset: Any, indices: list[int]) -> Any:
    """Select rows from a Hugging Face Dataset or a lightweight list fixture."""
    if callable(getattr(dataset, 'select', None)):
        return dataset.select(indices)
    return [dataset[index] for index in indices]


def _concatenate_dataset_rows(left: Any, right: Any) -> Any:
    """Concatenate two row collections while retaining Dataset features."""
    if len(left) == 0:
        return right
    if isinstance(left, list) and isinstance(right, list):
        return left + right
    datasets = importlib.import_module('datasets')
    return datasets.concatenate_datasets([left, right])


def prepare_guarani_truthfulqa_dataset(
    dataset: Any,
    manifest_path: str,
    *,
    sample_indices: Any = None,
) -> Any:
    """Persist one random fallback sample and exclude it from scored validation.

    The dataset's ``train`` split is used when it already contains six rows. If
    it is absent or short, the missing examples are sampled from ``validation``
    once and recorded in a shared manifest. Later runs reuse the recorded row
    indices after validating that the source splits have not changed.
    """
    validation_split_name = 'validation'
    train_split_name = 'train'
    if validation_split_name not in dataset:
        raise ValueError(
            f'{GUARANI_TRUTHFULQA_DATASET} must provide a validation split.'
        )

    validation = dataset[validation_split_name]
    train = dataset[train_split_name] if train_split_name in dataset else []
    train_count = len(train)
    fallback_count = max(0, GUARANI_TRUTHFULQA_FEWSHOT_COUNT - train_count)
    if fallback_count == 0:
        return dataset

    validation_count = len(validation)
    if validation_count <= fallback_count:
        raise ValueError(
            f'{GUARANI_TRUTHFULQA_DATASET} has {validation_count} validation rows, '
            f'but needs at least {fallback_count + 1} distinct rows to fill six '
            'few-shot examples and leave at least one row for scoring.'
        )

    seen_row_fingerprints = {
        _row_fingerprint(row) for row in train
    } if train_count else set()
    candidate_indices = []
    for index, row in enumerate(validation):
        row_fingerprint = _row_fingerprint(row)
        if row_fingerprint not in seen_row_fingerprints:
            candidate_indices.append(index)
            seen_row_fingerprints.add(row_fingerprint)
    if len(candidate_indices) < fallback_count:
        raise ValueError(
            f'{GUARANI_TRUTHFULQA_DATASET} does not have enough distinct '
            'validation examples to complete six few-shot examples.'
        )

    train_fingerprint = _split_fingerprint(train) if train_count else None
    validation_fingerprint = _split_fingerprint(validation)
    manifest = {
        'version': 1,
        'dataset': GUARANI_TRUTHFULQA_DATASET,
        'train_split': train_split_name,
        'validation_split': validation_split_name,
        'fewshot_count': GUARANI_TRUTHFULQA_FEWSHOT_COUNT,
        'train_fingerprint': train_fingerprint,
        'validation_fingerprint': validation_fingerprint,
        'fallback_count': fallback_count,
    }

    selection_lock_path = f'{manifest_path}.lock'
    os.makedirs(os.path.dirname(manifest_path) or '.', exist_ok=True)
    with open(selection_lock_path, 'a', encoding='utf-8') as lock_file:
        try:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        except ImportError:
            # The evaluation VM runs on POSIX; this fallback keeps unit tests
            # and other platforms usable while the atomic manifest replace
            # still prevents partially written JSON.
            pass

        try:
            if os.path.isfile(manifest_path):
                try:
                    with open(manifest_path, 'r', encoding='utf-8') as handle:
                        saved_manifest = json.load(handle)
                except (OSError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        f'Cannot read Guarani TruthfulQA few-shot manifest '
                        f'{manifest_path}; remove it to draw a new sample.'
                    ) from exc
                if not isinstance(saved_manifest, dict):
                    raise ValueError(
                        f'Guarani TruthfulQA few-shot manifest {manifest_path} '
                        'is invalid; remove it to draw a new sample.'
                    )
                if any(saved_manifest.get(key) != value for key, value in manifest.items()):
                    raise ValueError(
                        f'Guarani TruthfulQA few-shot manifest {manifest_path} '
                        'does not match the current dataset or split sizes; '
                        'remove it to draw a new random sample.'
                    )
                selected_indices = saved_manifest.get('fallback_indices')
                if (
                    not isinstance(selected_indices, list)
                    or len(selected_indices) != fallback_count
                    or any(
                        not isinstance(index, int)
                        or isinstance(index, bool)
                        or index < 0
                        or index not in candidate_indices
                        for index in selected_indices
                    )
                    or len(set(selected_indices)) != fallback_count
                ):
                    raise ValueError(
                        f'Guarani TruthfulQA few-shot manifest {manifest_path} '
                        'contains an invalid sample; remove it to draw a new sample.'
                    )
                saved_hashes = saved_manifest.get('fallback_row_fingerprints')
                actual_hashes = [
                    _row_fingerprint(validation[index]) for index in selected_indices
                ]
                if saved_hashes != actual_hashes:
                    raise ValueError(
                        f'Guarani TruthfulQA few-shot manifest {manifest_path} '
                        'does not identify the same validation rows; remove it '
                        'to draw a new random sample.'
                    )
            else:
                rng = sample_indices or random.SystemRandom()
                selected_indices = rng.sample(candidate_indices, fallback_count)
                saved_manifest = {
                    **manifest,
                    'fallback_indices': selected_indices,
                    'fallback_row_fingerprints': [
                        _row_fingerprint(validation[index]) for index in selected_indices
                    ],
                }
                file_descriptor, temporary_path = tempfile.mkstemp(
                    prefix='.truthfulqa-fewshot-',
                    suffix='.tmp',
                    dir=os.path.dirname(manifest_path) or '.',
                )
                try:
                    with os.fdopen(file_descriptor, 'w', encoding='utf-8') as handle:
                        json.dump(saved_manifest, handle, ensure_ascii=False, indent=2)
                        handle.write('\n')
                    os.replace(temporary_path, manifest_path)
                finally:
                    if os.path.exists(temporary_path):
                        os.unlink(temporary_path)
        finally:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            except (ImportError, NameError):
                pass

    selected_set = set(selected_indices)
    selected_validation_rows = _select_dataset_rows(validation, selected_indices)
    remaining_validation_rows = _select_dataset_rows(
        validation,
        [index for index in range(validation_count) if index not in selected_set],
    )
    dataset[train_split_name] = _concatenate_dataset_rows(
        train, selected_validation_rows
    )
    dataset[validation_split_name] = remaining_validation_rows
    print(
        f'[fewshot] Guarani TruthfulQA: reused {len(selected_indices)} '
        f'persisted validation examples; scoring {len(remaining_validation_rows)} '
        'remaining validation examples',
        flush=True,
    )
    return dataset


def _load_guarani_truthfulqa_task(
    task_manager: Any,
    task_name: str,
    overrides: dict[str, Any],
    cache_path: str | None,
) -> Any:
    """Load TruthfulQA with its persisted few-shot fallback prepared first."""
    datasets = importlib.import_module('datasets')
    original_load_dataset = datasets.load_dataset
    cache_root = os.path.dirname(
        os.path.abspath(cache_path or 'outputs/evaluation/cache/requests')
    )
    manifest_path = os.path.join(
        cache_root, 'fewshot_selections', 'guarani_truthfulqa_mc1.json'
    )

    def load_dataset_with_fewshot_fallback(*args: Any, **kwargs: Any) -> Any:
        dataset_path = kwargs.get('path')
        if dataset_path is None and args:
            dataset_path = args[0]
        dataset = original_load_dataset(*args, **kwargs)
        if dataset_path == GUARANI_TRUTHFULQA_DATASET:
            return prepare_guarani_truthfulqa_dataset(dataset, manifest_path)
        return dataset

    datasets.load_dataset = load_dataset_with_fewshot_fallback
    try:
        if overrides:
            return _load_task_with_overrides(task_manager, task_name, overrides)
        return task_manager.load(task_name)['tasks'][task_name]
    finally:
        datasets.load_dataset = original_load_dataset


def _filter_spanish_include_task(task: Any) -> int:
    """Apply the Paraguay-only Spanish INCLUDE filter before request building."""
    utils = importlib.import_module('evaluation.lm_eval_tasks.utils')
    split = task.config.test_split
    if not split or split not in task.dataset:
        raise ValueError(
            'Spanish INCLUDE 2.0 requires an available test split before filtering.'
        )

    source_count = len(task.dataset[split])
    filtered = utils.process_spanish_include_docs(task.dataset[split])
    task.dataset[split] = filtered
    # The task YAML hook may already have run, or may not have been resolved by
    # the installed lm-eval loader. Store the normalized subset as the split and
    # clear the hook so only this explicit filter controls scored documents.
    task.set_config('process_docs', None)
    task.task_docs = filtered
    features = getattr(filtered, 'features', None)
    task.features = (
        list(features.keys())
        if features is not None
        else list(filtered.column_names)
    )
    task._training_docs = None
    task._fewshot_docs = None
    _disable_request_cache_for_task_data(task)
    print(
        f'[filter] Spanish INCLUDE 2.0: {len(filtered)} Paraguay documents '
        f'from {source_count} test documents',
        flush=True,
    )
    return len(filtered)


def resolve_task_specs_for_evaluation(
    tasks: list[str], task_overrides: Any, task_manager: Any,
    include_path: Any = None, cache_path: str | None = None,
) -> list[Any]:
    """Load named tasks and apply matrix overrides to their task objects."""
    task_specs = task_specs_for_evaluation(tasks, task_overrides)
    resolved = []
    for spec in task_specs:
        if isinstance(spec, str):
            task_name = spec
            overrides = {}
        else:
            task_name = str(spec['task'])
            overrides = spec

        missing = missing_local_json_files(task_name, include_path)
        remote_dataset = HUGGING_FACE_EVALUATION_FALLBACKS.get(task_name)
        if missing and remote_dataset:
            # Apply the fallback before ConfigurableTask construction: its
            # constructor immediately loads the dataset from its config.
            task_yaml_path = os.path.join(str(include_path), f'{task_name}.yaml')
            task_yaml = (
                load_lm_eval_task_yaml(task_yaml_path)
                if os.path.isfile(task_yaml_path)
                else {}
            )
            task_spec = {
                'task': task_name,
                'dataset_path': remote_dataset,
                'dataset_name': None,
                'dataset_kwargs': {},
                # ConfigurableTask validates its test docs during construction,
                # so keep the evaluation split explicit in this override.
                'test_split': overrides.get('test_split')
                or task_yaml.get('test_split')
                or HUGGING_FACE_EVALUATION_FALLBACK_TEST_SPLITS.get(task_name),
            }
        else:
            task_spec = task_name

        if task_name == GUARANI_TRUTHFULQA_TASK:
            truthfulqa_overrides = (
                {
                    key: value
                    for key, value in task_spec.items()
                    if key not in {'task', 'metrics'}
                }
                if isinstance(task_spec, dict)
                else {
                    key: value
                    for key, value in overrides.items()
                    if key != 'metrics'
                }
            )
            task = _load_guarani_truthfulqa_task(
                task_manager,
                task_name,
                truthfulqa_overrides,
                cache_path,
            )
        elif isinstance(task_spec, dict):
            fallback_overrides = {
                key: value for key, value in task_spec.items() if key != 'task'
            }
            task = _load_task_with_overrides(
                task_manager, task_name, fallback_overrides
            )
        else:
            task = task_manager.load(task_spec)['tasks'][task_name]
        if task_name in MGSM_COT_TASKS:
            # The HF backend otherwise truncates worked solutions at 256 tokens.
            generation = dict(task.config.generation_kwargs)
            generation.setdefault('max_gen_toks', 2048)
            task.set_config('generation_kwargs', generation)
        if 'num_fewshot' in overrides:
            task.set_config('num_fewshot', overrides['num_fewshot'])
        if 'test_split' in overrides:
            task.set_config('test_split', overrides['test_split'])
        if 'fewshot_split' in overrides:
            task.set_config('fewshot_split', overrides['fewshot_split'])
            task.fewshot_cfg.split = overrides['fewshot_split']
        if 'metrics' in overrides:
            _restrict_task_metrics(task, overrides['metrics'])
        if task_name == 'spanish_include_2_0':
            _filter_spanish_include_task(task)
        if 'test_split' in overrides or 'fewshot_split' in overrides:
            _disable_request_cache_for_task_data(task)
        _log_benchmark_start(task)
        _add_process_results_context(task)
        resolved.append(task)
    return resolved


def _disable_request_cache_for_task_data(task: Any) -> None:
    """Avoid stale request caches when task data or selected splits change."""
    build_all_requests = getattr(task, 'build_all_requests', None)
    if not callable(build_all_requests):
        return
    if getattr(build_all_requests, '_task_data_cache_disabled', False):
        return

    @wraps(build_all_requests)
    def build_requests_without_stale_cache(*args: Any, **kwargs: Any) -> Any:
        kwargs['cache_requests'] = False
        kwargs['rewrite_requests_cache'] = False
        return build_all_requests(*args, **kwargs)

    build_requests_without_stale_cache._task_data_cache_disabled = True
    task.build_all_requests = build_requests_without_stale_cache


def _log_benchmark_start(task: Any) -> None:
    """Log task identity, selected metrics, and few-shot count before inference."""
    if not hasattr(getattr(task, 'config', None), 'task'):
        return
    benchmark, language, metrics = _benchmark_log_details(task)
    shots = getattr(task.config, 'num_fewshot', None)
    if shots is None:
        shots = 0
    print(
        f'[benchmark] {benchmark} | language: {language} | metric: {metrics} | shots: {shots}',
        flush=True,
    )


def _add_process_results_context(task: Any) -> None:
    """Add task and choice-count details when lm-eval scoring fails."""
    process_results = getattr(task, 'process_results', None)
    if not callable(process_results):
        return
    if getattr(process_results, '_includes_task_context', False):
        return

    @wraps(process_results)
    def process_results_with_context(doc: Any, results: Any) -> Any:
        try:
            return process_results(doc, results)
        except Exception as exc:
            choice_count = None
            if getattr(task.config, 'doc_to_choice', None) is not None:
                try:
                    choice_count = len(task.doc_to_choice(doc))
                except Exception:
                    pass
            try:
                result_count = len(results)
            except (TypeError, AttributeError):
                result_count = 'unknown'
            doc_id = doc.get('idx', doc.get('id')) if isinstance(doc, dict) else None
            raise RuntimeError(
                f"LM-Eval failed processing task {task.config.task!r} "
                f"(doc_id={doc_id!r}, choices={choice_count}, "
                f"results={result_count}, metrics="
                f"{sorted(getattr(task, '_metric_fn_list', {}))}): {exc}"
            ) from exc

    process_results_with_context._includes_task_context = True
    task.process_results = process_results_with_context


def _benchmark_log_details(task: Any) -> tuple[str, str, str]:
    """Format the benchmark identity and selected metrics for run logs."""
    task_name = str(task.config.task).lower()
    if 'grn_to_spa' in task_name:
        language = 'Guarani → Spanish'
        name = task_name
    elif 'spa_to_grn' in task_name:
        language = 'Spanish → Guarani'
        name = task_name
    elif 'grn_to_eng' in task_name:
        language = 'Guarani → English'
        name = task_name
    elif 'eng_to_grn' in task_name:
        language = 'English → Guarani'
        name = task_name
    elif task_name.startswith('guarani_'):
        language = 'Guarani'
        name = task_name.removeprefix('guarani_')
    elif task_name.startswith('spanish_') or any(
        marker in task_name for marker in ('_es', 'spa_latn', 'spa_to_', 'grn_to_spa')
    ):
        language = 'Spanish'
        name = task_name.removeprefix('spanish_')
    elif task_name.startswith('english_') or any(
        marker in task_name for marker in ('_en', 'eng_latn', 'eng_to_', 'grn_to_eng')
    ):
        language = 'English'
        name = task_name.removeprefix('english_')
    else:
        language = 'English'
        name = task_name

    if 'global_mmlu_lite' in name:
        benchmark = 'Global MMLU Lite'
    elif 'belebele' in name:
        benchmark = 'Belebele'
    elif 'flores' in name:
        benchmark = 'FLORES+'
    elif 'multiwikiqa' in name:
        benchmark = 'MultiWikiQA'
    elif 'mgsm' in name:
        benchmark = 'MGSM'
    elif 'arc_easy' in name:
        benchmark = 'ARC Easy'
    elif 'arc_challenge' in name:
        benchmark = 'ARC Challenge'
    elif 'piqa' in name:
        benchmark = 'PIQA'
    elif 'hellaswag' in name:
        benchmark = 'HellaSwag'
    elif 'xstorycloze' in name:
        benchmark = 'XStoryCloze'
    elif 'gpqa' in name:
        benchmark = 'GPQA'
    elif 'wnli' in name:
        benchmark = 'WNLI'
    elif 'truthfulqa' in name:
        benchmark = 'TruthfulQA-MC1'
    elif 'copa' in name:
        benchmark = 'COPA'
    elif 'coreguapa_perplexity' in name:
        benchmark = 'CoreGuapa perplexity'
    elif 'ifeval' in name:
        benchmark = 'IFEval'
    else:
        benchmark = name.replace('_', ' ').title()

    metric_labels = {
        'acc': 'Accuracy (acc)',
        'acc_norm': 'Normalized accuracy (acc_norm)',
        'exact_match': 'Exact match',
        'f1': 'F1',
        'bleu': 'BLEU',
        'chrf_plus_plus': 'chrF++',
        'pass@1': 'Pass@1',
        'word_perplexity': 'Word perplexity',
        'byte_perplexity': 'Byte perplexity',
        'bits_per_byte': 'Bits per byte',
    }
    metrics = ', '.join(
        metric_labels.get(metric, metric) for metric in sorted(task._metric_fn_list)
    ) or 'unspecified'
    return benchmark, language, metrics


def _restrict_task_metrics(task: Any, selected_metrics: list[str]) -> None:
    """Keep only the configured metrics on an already loaded lm-eval task."""
    metric_maps = (
        '_metric_fn_list',
        '_metric_fn_kwargs',
        '_aggregation_list',
        '_higher_is_better',
    )
    available = set(getattr(task, '_metric_fn_list', {}))
    missing = set(selected_metrics) - available
    if missing:
        raise ValueError(
            f"Configured metrics for {task.config.task} are unavailable: "
            f"{', '.join(sorted(missing))}. Available metrics: "
            f"{', '.join(sorted(available))}."
        )

    for attribute in metric_maps:
        values = getattr(task, attribute)
        setattr(
            task,
            attribute,
            {name: values[name] for name in selected_metrics if name in values},
        )

    configured_metrics = task.config.metric_list
    if configured_metrics is None:
        task.set_config(
            'metric_list', [{'metric': metric} for metric in selected_metrics]
        )
    else:
        def metric_config_name(config: dict[str, Any]) -> str:
            name = config['metric']
            return name if isinstance(name, str) else name.__name__

        task.set_config(
            'metric_list',
            [
                config
                for config in configured_metrics
                if metric_config_name(config) in selected_metrics
            ],
        )



def create_lm_instance(config: dict[str, Any]) -> Any:
    """Construct one lm-eval model instance for reuse across suite tasks."""
    registry = importlib.import_module('lm_eval.api.registry')
    model_class = registry.get_model(config['model'])
    return model_class.create_from_arg_obj(
        config.get('model_args') or {},
        {
            'batch_size': config.get('batch_size'),
            'max_batch_size': config.get('max_batch_size'),
            'device': config.get('device'),
        },
    )


def do_run_evaluation(config: dict[str, Any], *, resume: bool = False) -> None:
    """Run one lm-evaluation-harness config through the Python API.

    Args:
        config: Evaluation config mapping.

    Returns:
        None.
    """
    suite_name = str((config.get('metadata') or {}).get('suite') or '')
    if suite_name in set(LANGUAGE_BENCHMARK_SUITES) | MULTILINGUAL_BENCHMARK_SUITES:
        _do_run_benchmark_tasks(config, resume=resume)
        return

    task_manager = TaskManager(include_path=config.get('include_path'))
    seed = config.get('seed')
    configured_tasks = [str(task) for task in config.get('tasks', [])]
    fingerprint = evaluation_config_fingerprint(config)
    output_path = str(config['output_path'])
    completed_tasks = prepare_resume_state(config, configured_tasks, resume=resume)
    tasks, skipped_tasks = available_tasks(config)
    skip_updates = {
        str(item['task']): {
            'status': 'skipped',
            'skip_reason': item.get('reason'),
            'paths': item.get('paths', []),
        }
        for item in skipped_tasks
    }
    _write_resume_state(
        output_path, configured_tasks, fingerprint, updates=skip_updates
    )

    model_instance = None
    task_overrides = config.get('task_overrides') or {}
    for task_name in tasks:
        if task_name in completed_tasks:
            print(f'[resume] {task_name}: already complete', flush=True)
            continue
        _write_resume_state(
            output_path, configured_tasks, fingerprint,
            updates={task_name: {'status': 'running'}},
        )
        try:
            task_spec = resolve_task_specs_for_evaluation(
                [task_name],
                {task_name: task_overrides[task_name]}
                if task_name in task_overrides else None,
                task_manager,
                include_path=config.get('include_path'),
                cache_path=config.get('cache_path'),
            )[0]
            if model_instance is None:
                model_instance = create_lm_instance(config)
            results = lm_eval.simple_evaluate(
                model=model_instance,
                model_args=config.get('model_args'),
                tasks=[task_spec],
                num_fewshot=None,
                batch_size=config.get('batch_size'),
                max_batch_size=config.get('max_batch_size'),
                device=config.get('device'),
                cache_requests=bool(config.get('cache_requests', False)),
                rewrite_requests_cache=bool(config.get('rewrite_requests_cache', False)),
                delete_requests_cache=bool(config.get('delete_requests_cache', False)),
                limit=config.get('limit'),
                bootstrap_iters=int(config.get('bootstrap_iters', 100000)),
                check_integrity=bool(config.get('check_integrity', False)),
                write_out=bool(config.get('write_out', False)),
                log_samples=bool(config.get('log_samples', False)),
                system_instruction=config.get('system_instruction'),
                apply_chat_template=config.get('apply_chat_template', False),
                fewshot_as_multiturn=bool(config.get('fewshot_as_multiturn', True)),
                gen_kwargs=config.get('gen_kwargs'),
                task_manager=task_manager,
                predict_only=bool(config.get('predict_only', False)),
                random_seed=seed,
                numpy_random_seed=seed,
                torch_random_seed=seed,
                fewshot_random_seed=seed,
                confirm_run_unsafe_code=bool(config.get('confirm_run_unsafe_code', False)),
                metadata=config.get('metadata'),
            )
            if results is not None:
                if task_name in MGSM_COT_TASKS:
                    _record_mgsm_lengths(results, task_name, model_instance)
                write_results(
                    output_path,
                    results,
                    executed_tasks=[task_name],
                    skipped_tasks=skipped_tasks,
                    expected_tasks=configured_tasks,
                    config_fingerprint=fingerprint,
                )
                completed_tasks.add(task_name)
        except Exception as exc:
            _write_resume_state(
                output_path, configured_tasks, fingerprint,
                updates={task_name: {
                    'status': 'failed', 'last_error': str(exc)[:1000],
                }},
            )
            raise

    # Re-evaluate skip states so a suite becomes complete only if every task ran.
    _write_resume_state(
        output_path, configured_tasks, fingerprint, updates=skip_updates
    )
    if not configured_tasks:
        print('[skip] no evaluation tasks configured', flush=True)


def _do_run_benchmark_tasks(config: dict[str, Any], *, resume: bool) -> None:
    """Write benchmark tasks independently while reusing one suite model."""
    task_manager = TaskManager(include_path=config.get('include_path'))
    configured_tasks = [str(task) for task in config.get('tasks', [])]
    _, skipped_tasks = available_tasks(config)
    skipped_by_name = {str(item['task']): item for item in skipped_tasks}
    task_overrides = config.get('task_overrides') or {}
    model_instance = None

    for task_name in configured_tasks:
        task_config = dict(config)
        task_output_path = task_result_output_path(config, task_name)
        task_config['output_path'] = task_output_path
        task_config['tasks'] = [task_name]
        task_config['task_overrides'] = (
            {task_name: task_overrides[task_name]}
            if task_name in task_overrides else {}
        )
        fingerprint = evaluation_config_fingerprint(task_config)
        skipped = skipped_by_name.get(task_name)

        if skipped is not None:
            _write_resume_state(
                task_output_path,
                [task_name],
                fingerprint,
                reset=not resume,
                updates={task_name: {
                    'status': 'skipped',
                    'skip_reason': skipped.get('reason'),
                    'paths': skipped.get('paths', []),
                }},
            )
            continue

        completed = prepare_resume_state(task_config, [task_name], resume=resume)
        if task_name in completed:
            print(f'[resume] {task_name}: already complete', flush=True)
            continue
        _write_resume_state(
            task_output_path,
            [task_name],
            fingerprint,
            updates={task_name: {'status': 'running'}},
        )
        try:
            task_spec = resolve_task_specs_for_evaluation(
                [task_name],
                task_config['task_overrides'] or None,
                task_manager,
                include_path=config.get('include_path'),
                cache_path=config.get('cache_path'),
            )[0]
            if model_instance is None:
                model_instance = create_lm_instance(config)
            results = lm_eval.simple_evaluate(
                model=model_instance,
                model_args=config.get('model_args'),
                tasks=[task_spec],
                num_fewshot=None,
                batch_size=config.get('batch_size'),
                max_batch_size=config.get('max_batch_size'),
                device=config.get('device'),
                cache_requests=bool(config.get('cache_requests', False)),
                rewrite_requests_cache=bool(config.get('rewrite_requests_cache', False)),
                delete_requests_cache=bool(config.get('delete_requests_cache', False)),
                limit=config.get('limit'),
                bootstrap_iters=int(config.get('bootstrap_iters', 100000)),
                check_integrity=bool(config.get('check_integrity', False)),
                write_out=bool(config.get('write_out', False)),
                log_samples=bool(config.get('log_samples', False)),
                system_instruction=config.get('system_instruction'),
                apply_chat_template=config.get('apply_chat_template', False),
                fewshot_as_multiturn=bool(config.get('fewshot_as_multiturn', True)),
                gen_kwargs=config.get('gen_kwargs'),
                task_manager=task_manager,
                predict_only=bool(config.get('predict_only', False)),
                random_seed=config.get('seed'),
                numpy_random_seed=config.get('seed'),
                torch_random_seed=config.get('seed'),
                fewshot_random_seed=config.get('seed'),
                confirm_run_unsafe_code=bool(config.get('confirm_run_unsafe_code', False)),
                metadata=config.get('metadata'),
            )
            if results is not None:
                if task_name in MGSM_COT_TASKS:
                    _record_mgsm_lengths(results, task_name, model_instance)
                write_results(
                    task_output_path,
                    results,
                    executed_tasks=[task_name],
                    skipped_tasks=[],
                    expected_tasks=[task_name],
                    config_fingerprint=fingerprint,
                )
        except Exception as exc:
            _write_resume_state(
                task_output_path,
                [task_name],
                fingerprint,
                updates={task_name: {
                    'status': 'failed', 'last_error': str(exc)[:1000],
                }},
            )
            raise

    if not configured_tasks:
        print('[skip] no evaluation tasks configured', flush=True)


def run_evaluation(config_path: str, *, resume: bool = False) -> None:
    """Run one lm-evaluation-harness config through the Python API.

    Args:
        config_path: Path to the evaluation config file.
    """
    require_lm_eval()
    require_evaluation_inputs(config_path)
    config = load_yaml(config_path)
    prepare_environment(config)
    do_run_evaluation(config, resume=resume)


@click.command(
    context_settings={'show_default': True},
    help='Run one generated lm-evaluation-harness config.',
)
@click.argument('config_path', type=click.Path(exists=True, dir_okay=False))
@click.option('--resume', is_flag=True, default=False, help='Resume completed tasks from prior runs.')
def main(config_path: str, resume: bool) -> None:
    """Run one evaluation config through lm-evaluation-harness.

    Args:
        config_path: Generated lm-evaluation-harness config path.

    Returns:
        None.
    """
    try:
        require_lm_eval()
        require_evaluation_inputs(config_path)
        config = load_yaml(config_path)
        prepare_environment(config)
        do_run_evaluation(config, resume=resume)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc


if __name__ == '__main__':
    main()
