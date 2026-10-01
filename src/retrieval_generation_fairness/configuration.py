"""Build experiment configurations for supplied data and model settings."""

from __future__ import annotations

import json
import os
import re
from importlib.resources import files
from pathlib import Path
from typing import Mapping

from .core.config import load_raw_config, parse_experiment_config
from .core.prompts import load_prompt


INPUT_FIELDS = {
    "movie": {
        "required": ["runfile_path", "queries_path", "relevance_path", "html_root",
                     "movie_index_path", "movie_wiki_root", "ntcir_dir"],
        "optional": [],
    },
    "researcher": {
        "required": ["runfile_path", "queries_path", "relevance_path", "html_root",
                     "researcher_dataset_root", "ntcir_dir"],
        "optional": [],
    },
    "trec": {
        "required": ["runfile_path", "topics_path", "corpus_path", "labels_path",
                     "page_geo_target_path", "gender_target_path", "ntcir_dir"],
        "optional": ["qrels_path"],
    },
}


def _resource(name: str) -> dict:
    return json.loads(files("retrieval_generation_fairness").joinpath(
        "configs", name).read_text(encoding="utf-8"))


def required_fields(domain: str) -> list[str]:
    if domain not in INPUT_FIELDS:
        raise ValueError(f"Unknown domain: {domain}")
    return list(INPUT_FIELDS[domain]["required"])


def _model(name: str | None, model_name: str | None = None) -> dict:
    """Use a supplied preset, or treat an unlisted name as a model identifier."""
    identifier = model_name or name
    if not isinstance(identifier, str) or not identifier.strip():
        raise ValueError("Supply a model preset or a nonempty model_name")
    models = _resource("models.json")["models"]
    spec = dict(models.get(name, {"model_name": identifier, "batch_size": 1}))
    if model_name is not None:
        spec["model_name"] = model_name
    return spec


def _external_paths(domain: str, inputs: Mapping[str, object], data_root: str | Path | None) -> dict[str, str]:
    required = required_fields(domain)
    unknown = set(inputs) - set(required) - set(INPUT_FIELDS[domain]["optional"])
    missing = [name for name in required if not inputs.get(name)]
    if missing or unknown:
        raise ValueError(f"Invalid {domain} inputs: missing={missing}, unknown={sorted(unknown)}")
    base = Path(data_root or ".").expanduser().resolve()
    paths = {}
    for name, value in inputs.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonempty external path")
        path = Path(value).expanduser()
        paths[name] = str((base / path).resolve() if not path.is_absolute() else path.resolve())
    return paths


def build_experiment_config(
    *, domain: str, inputs: Mapping[str, object], output_dir: str | Path,
    model: str | None = None, model_name: str | None = None,
    api_base: str = "http://127.0.0.1:8000/v1",
    served_model_name: str | None = None, data_root: str | Path | None = None,
    validate_inputs: bool = True, passage_top_k: int | None = None, cutoff: int | None = None,
    max_new_tokens: int | None = None, temperature: float | None = None, batch_size: int | None = None,
    completion_prompt_suffix: str | None = None,
    generator_params: Mapping[str, object] | None = None,
    context_limits: Mapping[str, object] | None = None,
) -> dict:
    """Build a prepare / infer configuration with paths resolved against data_root."""
    paths = _external_paths(domain, inputs, data_root)
    defaults = _resource("models.json")["defaults"]
    passage_top_k = defaults["passage_top_k"] if passage_top_k is None else passage_top_k
    cutoff = defaults["cutoff"] if cutoff is None else cutoff
    max_new_tokens = defaults["max_new_tokens"] if max_new_tokens is None else max_new_tokens
    temperature = defaults["temperature"] if temperature is None else temperature
    for name, value in {"passage_top_k": passage_top_k, "cutoff": cutoff,
                        "max_new_tokens": max_new_tokens}.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if validate_inputs:
        for name, value in paths.items():
            # Evaluation validates the evaluator and target files when scoring starts.
            if name in {"ntcir_dir", "page_geo_target_path", "gender_target_path"}:
                continue
            if not Path(value).exists():
                raise FileNotFoundError(f"Missing external {name}: {value}")
    spec = _model(model, model_name)
    domain_spec = _resource("domains.json")[domain]
    prompt = load_prompt(domain)
    generator = {
        "model_name": served_model_name or model_name or model, "max_new_tokens": max_new_tokens,
        "temperature": temperature, "batch_size": batch_size if batch_size is not None else spec["batch_size"],
        "system_prompt": prompt["system_prompt"], "citation_mode": defaults["citation_mode"],
        "completion_prompt_suffix": (spec.get("completion_prompt_suffix", "")
                                     if completion_prompt_suffix is None else completion_prompt_suffix),
    }
    generator["api_base"] = api_base
    generator.update(generator_params or {})

    builder_keys = ["runfile_path", "topics_path", "corpus_path", "labels_path", "qrels_path"] if domain == "trec" else [
        "runfile_path", "queries_path", "relevance_path", "html_root"]
    builder = {key: paths[key] for key in builder_keys if key in paths}
    builder["depth"] = passage_top_k
    context = dict(domain_spec["context_limits"])
    context.update(context_limits or {})
    if domain == "movie":
        context.update({key: paths[key] for key in ("movie_index_path", "movie_wiki_root")})
    elif domain == "researcher":
        context["researcher_dataset_root"] = paths["researcher_dataset_root"]
    reporter = {"ntcir_dir": paths["ntcir_dir"], "cutoff": cutoff}
    if domain == "trec":
        reporter.update(attributes=["TREC-PAGE-GEO", "TREC-GENDER"],
                        world_distribution_paths={"TREC-PAGE-GEO": paths["page_geo_target_path"],
                                                  "TREC-GENDER": paths["gender_target_path"]},
                        missing_group_policy="uniform")
    config = {
        "dataset": {"output_dir": str(Path(output_dir).expanduser().resolve())},
        "generation_template_set": prompt["template_set"], "passage_top_k": passage_top_k,
        "retrieval_artifact_builder": {"name": domain_spec["retrieval_artifact_builder"], "params": builder},
        "context_processor": {"name": domain_spec["context_processor"], "params": context},
        "generator": {"name": "vllm", "params": generator},
        "writer": {"name": "jsonl", "params": {}},
        "reporters": [{"name": domain_spec["reporter"], "params": reporter}],
    }
    return config


def experiment_path(metadata: Mapping[str, str]) -> Path:
    """Locate an experiment by dataset, domain, retrieval run, and model."""
    parts = [metadata.get(key) for key in ("dataset", "topic_type", "run", "model")]
    if any(not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value)
           for value in parts):
        raise ValueError("Dataset, domain, run, and model must be nonempty directory names using letters, digits, '.', '_', or '-'")
    return Path("experiments", *parts)


def experiment_metadata(config: str | Path | Mapping[str, object]) -> dict[str, str]:
    """Read the labels used to group scores and name runs in figures."""
    raw = config if isinstance(config, Mapping) else load_raw_config(config)
    for name in ("domain", "dataset", "model", "run"):
        if not isinstance(raw.get(name), str) or not raw[name].strip():
            raise ValueError(f"Config requires a nonempty {name}; use --manifest for historical configs")
    if raw["domain"] not in INPUT_FIELDS:
        raise ValueError(f"Unknown domain: {raw['domain']}")
    cohort = raw.get("cohort", "participant")
    if cohort not in {"participant", "oracle", "worst"}:
        raise ValueError("cohort must be participant, oracle, or worst")
    construction = raw.get("construction", "")
    if not isinstance(construction, str):
        raise ValueError("construction must be a string")
    return {"dataset": raw["dataset"], "topic_type": {"movie": "Movie", "researcher": "Researcher", "trec": "TREC"}[raw["domain"]],
            "model": raw["model"], "run": raw["run"], "cohort": cohort, "construction": construction}


def load_config(path: str | Path, *, output_dir: str | Path | None = None,
                data_root: str | Path | None = None):
    """Read an experiment configuration and resolve its input paths."""
    path = Path(path).expanduser().resolve()
    raw = load_raw_config(path)
    if "domain" in raw:
        allowed = {"domain", "dataset", "model", "run", "inputs", "cohort", "construction",
                   "top_k", "cutoff", "api_base", "generation", "context"}
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"Unknown experiment field(s): {', '.join(sorted(unknown))}")
        experiment_metadata(raw)
        if not isinstance(raw.get("inputs"), dict):
            raise ValueError("inputs must be an object containing the dataset paths")
        generation = raw.get("generation", {})
        generation_fields = {"max_new_tokens", "temperature", "batch_size", "completion_prompt_suffix", "timeout_seconds"}
        if not isinstance(generation, dict) or set(generation) - generation_fields:
            raise ValueError(f"generation fields must be drawn from {sorted(generation_fields)}")
        context = raw.get("context", {})
        context_fields = set(_resource("domains.json")[raw["domain"]]["context_limits"])
        if not isinstance(context, dict) or set(context) - context_fields:
            raise ValueError(f"{raw['domain']} context fields must be drawn from {sorted(context_fields)}")
        for name in ("max_new_tokens", "batch_size"):
            value = generation.get(name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f"generation.{name} must be a positive integer")
        raw = build_experiment_config(
            domain=raw["domain"], model=raw["model"], inputs=raw["inputs"],
            output_dir=output_dir or path.parent / "outputs", data_root=path.parent,
            validate_inputs=False, passage_top_k=raw.get("top_k"), cutoff=raw.get("cutoff"),
            api_base=raw.get("api_base", "http://127.0.0.1:8000/v1"),
            generator_params=generation, context_limits=context,
        )
    else:
        base = Path(data_root).expanduser().resolve() if data_root is not None else path.parent
        def resolve(value, key=""):
            if isinstance(value, dict):
                if key == "world_distribution_paths":
                    return {name: str((base / Path(item).expanduser()).resolve()) for name, item in value.items()}
                return {name: resolve(item, name) for name, item in value.items()}
            if isinstance(value, list):
                return [resolve(item) for item in value]
            if isinstance(value, str) and value and key.endswith(("_path", "_root", "_dir")):
                return str((base / Path(value).expanduser()).resolve())
            return value
        raw = resolve(raw)
    config = parse_experiment_config(raw)
    if output_dir is not None:
        config.dataset.output_dir = str(Path(output_dir).expanduser().resolve())
    return config


def config_for_save(config, directory: Path) -> dict:
    """Record resolved data paths relative to the saved configuration's folder."""
    def relative(value, key=""):
        if isinstance(value, dict):
            if key == "world_distribution_paths":
                return {name: os.path.relpath(item, directory) for name, item in value.items()}
            return {name: relative(item, name) for name, item in value.items()}
        if isinstance(value, list):
            return [relative(item) for item in value]
        if isinstance(value, str) and value and key.endswith(("_path", "_root", "_dir")):
            return os.path.relpath(value, directory)
        return value
    return relative(config.to_dict())


def server_command(
    *, model: str | None = None, model_name: str | None = None,
    python: str = "python",
    host: str = "127.0.0.1", port: int = 8000,
    model_revision: str | None = None, tokenizer_revision: str | None = None,
    max_model_len: int | None = None, gpu_memory_utilization: float | None = None,
    tensor_parallel_size: int | None = None, max_num_seqs: int | None = None,
    seed: int | None = None,
) -> list[str]:
    """Build a vLLM server command from a model preset and explicit overrides."""
    runtime = _resource("inference_runtime.json")
    spec = _model(model, model_name)
    common = runtime["server"]
    revision = model_revision or (spec.get("revision") if model_name is None else None)
    command = [python, "-m", "vllm.entrypoints.openai.api_server", "--host", host,
               "--port", str(port), "--model", spec["model_name"],
               "--served-model-name", model_name or model]
    if revision is not None:
        command.extend(["--revision", revision])
    if tokenizer_revision or revision:
        command.extend(["--tokenizer-revision", tokenizer_revision or revision])
    command.extend([
        "--dtype", common["dtype"], "--max-model-len", str(max_model_len if max_model_len is not None else common["max_model_len"]),
        "--gpu-memory-utilization", str(gpu_memory_utilization if gpu_memory_utilization is not None else common["gpu_memory_utilization"]),
        "--max-num-seqs", str(max_num_seqs if max_num_seqs is not None else spec.get("max_num_seqs", 1)),
        "--tensor-parallel-size", str(tensor_parallel_size if tensor_parallel_size is not None else spec.get("tensor_parallel_size", 1)),
        "--seed", str(seed if seed is not None else common["seed"]),
    ])
    command.extend(spec.get("extra_args", []))
    return command
