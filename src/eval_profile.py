#!/usr/bin/env python3
"""Run a generated lm-evaluation-harness evaluation profile."""

from __future__ import annotations

import click
import fnmatch
import os
import tempfile
import yaml

from src.eval_config import run_evaluation
from src import generate_eval_configs
from typing import Any


LANGUAGE_ALIASES = {
    'english': 'en',
    'en': 'en',
    'eng': 'en',
    'spanish': 'es',
    'es': 'es',
    'spa': 'es',
    'guarani': 'gn',
    'guaraní': 'gn',
    'gn': 'gn',
    'grn': 'gn',
}


def normalize_language(language: str) -> str:
    """Normalize a language name or code to the evaluation language ID."""
    normalized = language.strip().lower()
    try:
        return LANGUAGE_ALIASES[normalized]
    except KeyError as exc:
        raise ValueError(
            f'Unsupported language {language!r}. Use English (en), '
            'Spanish (es), or Guarani (gn).'
        ) from exc


def task_matches_language(task_name: str, suite_name: str, language: str) -> bool:
    """Return whether a configured task is relevant to the selected language."""
    name = task_name.lower()
    if suite_name == 'flores_plus':
        direction_markers = {
            'en': ('eng_to_', 'to_eng'),
            'es': ('spa_to_', 'to_spa'),
            'gn': ('_to_grn', '_to_gn', 'grn_to_', 'gn_to_'),
        }
        return any(marker in name for marker in direction_markers[language])

    # Prefer an explicit language prefix over language markers elsewhere in the
    # name. Corpus identifiers can contain language-like suffixes (for example,
    # ``_es20``) without changing the task's language.
    language_prefixes = {
        'en': ('english_', 'en_', 'eng_'),
        'es': ('spanish_', 'es_', 'spa_'),
        'gn': ('guarani_', 'gn_', 'grn_'),
    }
    for task_language, prefixes in language_prefixes.items():
        if name.startswith(prefixes):
            return task_language == language

    language_markers = {
        'en': ('english_', '_en', 'eng_latn', '_eng'),
        'es': ('spanish_', '_es', 'spa_latn', '_spa', 'spa_to_'),
        'gn': ('guarani_', 'gn_', '_grn', '_gn', 'grn_to_'),
    }
    if any(marker in name for marker in language_markers[language]):
        return True
    if any(
        marker in name
        for other_language, markers in language_markers.items()
        if other_language != language
        for marker in markers
    ):
        return False

    suite_languages = {
        'english_benchmarks': 'en',
        'spanish_benchmarks': 'es',
        'guarani_benchmarks': 'gn',
        'instruction': 'en',
    }
    return suite_languages.get(suite_name) == language


def filter_config_for_language(
    config: dict[str, Any], language: str
) -> dict[str, Any] | None:
    """Keep the selected language's tasks and isolate their result artifacts."""
    suite = str((config.get('metadata') or {}).get('suite') or '')
    tasks = [str(task) for task in config.get('tasks', [])]
    selected_tasks = [
        task for task in tasks if task_matches_language(task, suite, language)
    ]
    if not selected_tasks:
        return None

    filtered = dict(config)
    filtered['tasks'] = selected_tasks
    overrides = config.get('task_overrides')
    if isinstance(overrides, dict):
        filtered['task_overrides'] = {
            task: value for task, value in overrides.items() if task in selected_tasks
        }
    filtered['output_path'] = os.path.join(
        str(config['output_path']), 'single_language', language
    )
    return filtered


def list_yaml_files(config_dir: str) -> list[str]:
    """List YAML files below one generated config directory.

    Args:
        config_dir: Directory to scan recursively.

    Returns:
        Sorted YAML file paths.
    """
    paths = []
    for root, _, filenames in os.walk(config_dir):
        for filename in filenames:
            if filename.endswith('.yaml'):
                paths.append(os.path.join(root, filename))

    return sorted(paths)


def model_config_dirs(profile_dir: str) -> list[str]:
    """List model-scoped generated config directories.

    Args:
        profile_dir: Generated profile directory.

    Returns:
        Sorted model directory names.
    """
    models = []
    for name in os.listdir(profile_dir):
        path = os.path.join(profile_dir, name)
        if os.path.isdir(path) and list_yaml_files(path):
            models.append(name)

    return sorted(models)


def registered_models_for_profile(profile: str) -> list[str]:
    """Return model keys whose evaluation matrices define the profile."""
    matrix_dir = 'configs/evaluation'
    matrix_paths = sorted(
        os.path.join(matrix_dir, name)
        for name in os.listdir(matrix_dir)
        if name.endswith('_eval_matrix.yaml')
    )
    model_keys = set()
    for path in matrix_paths:
        matrix = generate_eval_configs.load_yaml(path)
        model = matrix.get('model')
        if (
            isinstance(model, dict)
            and model.get('key')
            and profile in matrix.get('profiles', {})
        ):
            model_keys.add(str(model['key']))

    return sorted(model_keys)



def refresh_profile_configs(
    profile: str, model: str | None, language: str | None = None
) -> int:
    """Regenerate selected run configs from the current evaluation matrix."""
    profile_dir = os.path.join('configs', 'evaluation', 'generated', profile)
    available_models = registered_models_for_profile(profile)
    existing_models = (
        [
            model_key
            for model_key in model_config_dirs(profile_dir)
            if model_key in available_models
        ]
        if os.path.isdir(profile_dir)
        else []
    )

    matrix_paths = [
        os.path.join('configs', 'evaluation', name)
        for name in os.listdir('configs/evaluation')
        if name.endswith('_eval_matrix.yaml')
    ]
    matrices = [generate_eval_configs.load_yaml(path) for path in sorted(matrix_paths)]
    if model is not None:
        selected_models = [model]
    elif language is not None:
        selected_models = available_models
    elif len(existing_models) == 1:
        selected_models = existing_models
    elif len(existing_models) > 1:
        raise ValueError(
            f'Profile {profile} contains multiple model config sets. Specify --model '
            'or --language to run all registered models for one language.'
        )
    else:
        selected_models = available_models
        if len(selected_models) > 1:
            raise ValueError(
                f'Profile {profile} has matrices for multiple models. Specify --model '
                'or --language to run all registered models for one language.'
            )
    if not selected_models:
        raise FileNotFoundError(f'No evaluation matrix defines profile {profile}.')

    written = 0
    for model_key in selected_models:
        matches = [
            (path, matrix)
            for path, matrix in zip(sorted(matrix_paths), matrices)
            if str(matrix.get('model', {}).get('key')) == model_key
        ]
        if not matches:
            raise FileNotFoundError(f'No evaluation matrix found for model {model_key}.')
        matrix_path, matrix = matches[0]
        if profile not in matrix.get('profiles', {}):
            raise ValueError(f'Matrix {matrix_path} does not define profile {profile}.')
        for config_path, config in generate_eval_configs.iter_configs(matrix, profile):
            generate_eval_configs.write_yaml(config_path, config, overwrite=True)
            written += 1
    return written

def generated_configs(profile: str, model: str | None) -> list[str]:
    """List generated configs for one profile.

    Args:
        profile: Generated profile name.
        model: Optional model key used to select a model-scoped profile.

    Returns:
        Sorted list of YAML config paths.

    Raises:
        FileNotFoundError: If the generated profile directory is missing.
    """
    profile_dir = os.path.join('configs', 'evaluation', 'generated', profile)
    if not os.path.isdir(profile_dir):
        raise FileNotFoundError(
            f'Generated evaluation profile not found: {profile_dir}\n'
            'Generate configs with:\n'
            '  python -m src.generate_eval_configs --matrix configs/evaluation/gemma4-12_eval_matrix.yaml --overwrite'
        )

    if model is not None:
        config_dir = os.path.join(profile_dir, model)
        if not os.path.isdir(config_dir):
            raise FileNotFoundError(f'Generated evaluation model profile not found: {config_dir}')

        return list_yaml_files(config_dir)

    root_configs = [
        os.path.join(profile_dir, filename)
        for filename in os.listdir(profile_dir)
        if filename.endswith('.yaml')
    ]
    models = model_config_dirs(profile_dir)
    if len(models) == 1 and not root_configs:
        return list_yaml_files(os.path.join(profile_dir, models[0]))
    if root_configs and not models:
        return sorted(root_configs)

    available = ', '.join(models) if models else 'none'
    raise ValueError(
        f'Profile {profile} contains multiple or mixed model config sets. '
        f'Specify --model. Available model directories: {available}'
    )


def is_excluded(config_path: str, exclude_patterns: tuple[str, ...]) -> bool:
    """Check whether a config path matches any exclusion pattern.

    Args:
        config_path: Generated config path.
        exclude_patterns: Filename, stem, path, or glob patterns to exclude.

    Returns:
        True when the config should be skipped.
    """
    if not exclude_patterns:
        return False

    normalized = os.path.normpath(config_path)
    basename = os.path.basename(normalized)
    stem = os.path.splitext(basename)[0]
    candidates = (normalized, basename, stem)
    for pattern in exclude_patterns:
        normalized_pattern = os.path.normpath(pattern)
        for candidate in candidates:
            if candidate == normalized_pattern or fnmatch.fnmatch(candidate, normalized_pattern):
                return True

    return False


def apply_exclusions(configs: list[str], exclude_patterns: tuple[str, ...]) -> list[str]:
    """Filter generated config paths using exclusion patterns.

    Args:
        configs: Generated config paths.
        exclude_patterns: Filename, stem, path, or glob patterns to exclude.

    Returns:
        Config paths that do not match the exclusion patterns.
    """
    return [
        config_path
        for config_path in configs
        if not is_excluded(config_path, exclude_patterns)
    ]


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


def exist_trained_variant(config_path: str) -> bool | None:
    """Check whether trained variant exist.

    Base model evaluations do not require local training outputs. LoRA
    evaluations require a PEFT adapter directory containing adapter_config.json,
    and full CPT evaluations require the local checkpoint directory.

    Args:
        config_path: Generated evaluation config path.

    Returns:
        True if variant exist, False if variant is missing, or None if variant is not applicable.
    """
    config = load_yaml(config_path)
    metadata = config.get('metadata', {})
    if not isinstance(metadata, dict):
        metadata = {}

    model_args = config.get('model_args', {})
    if not isinstance(model_args, dict):
        return None

    peft_path = model_args.get('peft')
    if peft_path:
        adapter_config = os.path.join(str(peft_path), 'adapter_config.json')
        if not os.path.isfile(adapter_config):
            print(f'[skip] {config_path}: missing LoRA adapter: {adapter_config}', flush=True)
            return False
        else:
            return True

    variant = str(metadata.get('variant') or '')
    if variant.startswith('full_'):
        pretrained_path = model_args.get('pretrained')
        if not pretrained_path or not os.path.isdir(str(pretrained_path)):
            print(f'[skip] {config_path}: missing full CPT checkpoint directory: {pretrained_path}', flush=True)
            return False
        else:
            return True

    return None


@click.command(
    context_settings={'show_default': True},
    help='Run every generated evaluation config in one profile.',
)
@click.argument('profile', required=False, default='experiments')
@click.option(
    '--model',
    'model_key',
    help='Model key to run inside the generated profile, for example gemma4_12b.',
)
@click.option(
    '--language',
    help='Run only one language across the profile: English (en), Spanish (es), or Guarani (gn).',
)
@click.option(
    '--exclude',
    'exclude_patterns',
    multiple=True,
    help='Config filename, stem, path, or glob pattern to skip. Repeat for multiple exclusions.',
)
@click.option('--resume', is_flag=True, default=False, help='Resume completed tasks from prior runs.')
def main(
    profile: str,
    model_key: str | None,
    language: str | None,
    exclude_patterns: tuple[str, ...],
    resume: bool,
) -> None:
    """Run all evaluation configs in one profile.

    Args:
        profile: Generated profile name.
        model_key: Optional model key to run.
        language: Optional evaluation language to run across registered models.
        exclude_patterns: Config exclusion patterns.

    Returns:
        None.
    """
    try:
        language_code = normalize_language(language) if language is not None else None
        refreshed = refresh_profile_configs(profile, model_key, language_code)
        print(f'[done] refreshed {refreshed} config files from the evaluation matrix', flush=True)
        if language_code is not None and model_key is None:
            profile_dir = os.path.join(
                'configs', 'evaluation', 'generated', profile
            )
            configs = [
                config_path
                for registered_model in registered_models_for_profile(profile)
                if os.path.isdir(os.path.join(profile_dir, registered_model))
                for config_path in generated_configs(profile, registered_model)
            ]
        else:
            configs = generated_configs(profile, model_key)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc

    filtered_configs = apply_exclusions(configs, exclude_patterns)
    skipped = len(configs) - len(filtered_configs)
    if skipped:
        print(f'[skip] excluded {skipped} config(s)', flush=True)

    configs_to_run = filtered_configs
    with tempfile.TemporaryDirectory(prefix='eval-profile-language-') as temporary_dir:
        if language_code is not None:
            configs_to_run = []
            for index, config_path in enumerate(filtered_configs):
                try:
                    config = load_yaml(config_path)
                    language_config = filter_config_for_language(config, language_code)
                except Exception as exc:
                    raise click.ClickException(str(exc)) from exc
                if language_config is None:
                    continue
                language_config_path = os.path.join(
                    temporary_dir, f'config-{index}.yaml'
                )
                with open(language_config_path, 'w', encoding='utf-8') as handle:
                    yaml.safe_dump(
                        language_config,
                        handle,
                        sort_keys=False,
                        allow_unicode=True,
                    )
                configs_to_run.append(language_config_path)
            if not configs_to_run:
                raise click.ClickException(
                    f'No evaluation tasks are configured for language {language_code} '
                    f'in profile {profile}.'
                )
            print(
                f'[filter] {language_code}: selected {len(configs_to_run)} '
                'model-suite configs',
                flush=True,
            )

        for config_path in configs_to_run:
            try:
                exist_train_model = exist_trained_variant(config_path)
            except Exception as exc:
                raise click.ClickException(str(exc)) from exc

            if exist_train_model is not False:
                print(f'[run] {config_path}', flush=True)
                run_evaluation(config_path, resume=resume)


if __name__ == '__main__':
    main()
