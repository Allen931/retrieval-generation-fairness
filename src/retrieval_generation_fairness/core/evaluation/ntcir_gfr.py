"""Serialize fair-ranking inputs and run an externally supplied NTCIREVAL executable."""

from __future__ import annotations

import errno
import hashlib
import math
import subprocess
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from retrieval_generation_fairness.core.evaluation.fair_ranking import (
    FairRankingAttributeSpec,
    FairRankingTopicInput,
    attribute_specs_by_name,
)


@dataclass(slots=True)
class NtcirTopicScore:
    metrics: dict[str, float]
    native_output: str
    gold_distribution: tuple[float, ...]


NATIVE_METRIC_NAMES = ("ERR", "iRBU", "GF-JSD", "GF-NMD", "GF-RNOD")


class _NtcirEvaluationError(RuntimeError):
    """Raised when NTCIREVAL reports or emits an invalid result."""


def _diagnostic_preview(value: str, *, limit: int = 800) -> str:
    normalized = value.strip()
    if len(normalized) <= limit:
        return normalized
    return f"{normalized[:limit]}... <{len(normalized) - limit} more characters>"


def _stable_evaluator_aliases(item_ids: Iterable[str]) -> dict[str, str]:
    """Return deterministic short aliases for evaluator-internal serialization.

    Aliases derive from each complete identifier, keeping repeated occurrences
    and citation policies aligned. The 128-bit aliases are checked for collisions.
    """
    aliases: dict[str, str] = {}
    originals_by_alias: dict[str, str] = {}
    for item_id in sorted(set(item_ids)):
        alias = f"d{hashlib.sha256(item_id.encode('utf-8')).hexdigest()[:32]}"
        previous = originals_by_alias.get(alias)
        if previous is not None and previous != item_id:
            raise RuntimeError(
                "Stable NTCIREVAL alias collision between "
                f"{_diagnostic_preview(previous)!r} and {_diagnostic_preview(item_id)!r}."
            )
        originals_by_alias[alias] = item_id
        aliases[item_id] = alias
    return aliases


def _line_serializable_item_ids(item_ids: Iterable[str]) -> dict[str, str]:
    """Return one deterministic ID mapping that is safe for line inputs.

    NTCIREVAL's ``.res``, ``.rel``, and ``.gmemb`` formats use whitespace as a
    field/record delimiter. Model-derived fallback identifiers may contain a
    newline or another control character even though the underlying occurrence
    is valid. If any identifier is unsafe, alias the complete topic so all three
    files remain rank-aligned and collision-checked. Ordinary identifiers,
    including long identifiers handled by the evaluator fallback, stay readable.
    """

    originals = [str(item_id) for item_id in item_ids]
    needs_alias = any(
        not item_id
        or any(
            character.isspace() or ord(character) < 32 or ord(character) == 127
            for character in item_id
        )
        for item_id in originals
    )
    if needs_alias:
        return _stable_evaluator_aliases(originals)
    return {item_id: item_id for item_id in originals}


def _expected_metric_names(cutoff: int) -> tuple[str, ...]:
    suffix = f"@{cutoff:04d}"
    return (*NATIVE_METRIC_NAMES, *(f"{name}{suffix}" for name in NATIVE_METRIC_NAMES))


def _validate_gflabel_result(
    result: subprocess.CompletedProcess[str],
    *,
    topic_id: str,
    ranked_item_ids: list[str],
    ngroups: int,
) -> None:
    problems: list[str] = []
    if result.returncode != 0:
        problems.append(f"exit code {result.returncode}")
    if result.stderr.strip():
        problems.append(f"stderr: {_diagnostic_preview(result.stderr)}")

    lines = result.stdout.splitlines()
    if len(lines) != len(ranked_item_ids):
        problems.append(f"expected {len(ranked_item_ids)} labelled rows, found {len(lines)}")

    for rank, (expected_item_id, line) in enumerate(zip(ranked_item_ids, lines, strict=False), start=1):
        fields = line.split()
        if len(fields) != ngroups + 1:
            problems.append(
                f"rank {rank} has {len(fields) - 1} group values; expected {ngroups}"
            )
            continue
        if fields[0] != expected_item_id:
            problems.append(
                f"rank {rank} item mismatch: expected "
                f"{_diagnostic_preview(expected_item_id)!r}, found {_diagnostic_preview(fields[0])!r}"
            )
        try:
            vector = [float(value) for value in fields[1:]]
        except ValueError:
            problems.append(f"rank {rank} contains a non-numeric group value")
            continue
        if not all(math.isfinite(value) for value in vector):
            problems.append(f"rank {rank} contains a non-finite group value")

    if problems:
        stdout_preview = _diagnostic_preview(result.stdout)
        if stdout_preview:
            problems.append(f"stdout: {stdout_preview}")
        raise _NtcirEvaluationError(
            f"ntcir_eval GFlabel produced an invalid result for {topic_id}: " + "; ".join(problems)
        )


def _validate_gfrcompute_result(
    result: subprocess.CompletedProcess[str],
    *,
    topic_id: str,
    cutoff: int,
    expected_syslen: int,
    expected_jrel: int,
    expected_jnonrel: int,
) -> dict[str, float]:
    problems: list[str] = []
    if result.returncode != 0:
        problems.append(f"exit code {result.returncode}")
    if result.stderr.strip():
        problems.append(f"stderr: {_diagnostic_preview(result.stderr)}")

    prefix = f"{topic_id} "
    header_lines = [line for line in result.stdout.splitlines() if line.startswith(f"{prefix}# ")]
    if len(header_lines) != 1:
        problems.append(f"expected one topic header, found {len(header_lines)}")
    else:
        header_values: dict[str, int] = {}
        for field in header_lines[0][len(prefix) + 2 :].split():
            name, separator, raw_value = field.partition("=")
            if not separator:
                continue
            try:
                header_values[name] = int(raw_value)
            except ValueError:
                problems.append(f"header field {name!r} is not an integer: {raw_value!r}")
        expected_header = {
            "syslen": expected_syslen,
            "jrel": expected_jrel,
            "jnonrel": expected_jnonrel,
        }
        for name, expected_value in expected_header.items():
            actual_value = header_values.get(name)
            if actual_value != expected_value:
                problems.append(
                    f"header {name} mismatch: expected {expected_value}, found {actual_value!r}"
                )

    metric_counts: dict[str, int] = {}
    for line in result.stdout.splitlines():
        if not line.startswith(prefix) or "=" not in line:
            continue
        metric_name = line[len(prefix) :].partition("=")[0].strip()
        metric_counts[metric_name] = metric_counts.get(metric_name, 0) + 1

    metrics = parse_ntcir_metrics(result.stdout, topic_id)
    for metric_name in _expected_metric_names(cutoff):
        count = metric_counts.get(metric_name, 0)
        if count != 1:
            problems.append(f"metric {metric_name} appears {count} times; expected once")
            continue
        value = metrics.get(metric_name)
        if value is None:
            problems.append(f"metric {metric_name} is not numeric")
        elif not math.isfinite(value):
            problems.append(f"metric {metric_name} is not finite")

    if problems:
        stdout_preview = _diagnostic_preview(result.stdout)
        if stdout_preview:
            problems.append(f"stdout: {stdout_preview}")
        raise _NtcirEvaluationError(
            f"ntcir_eval GFRcompute produced an invalid result for {topic_id}: " + "; ".join(problems)
        )
    return metrics


def load_gold_distribution(path: Path, fallback: tuple[float, ...]) -> tuple[float, ...]:
    """Load an NTCIREVAL gold-distribution file or return a declared fallback."""
    values = (
        tuple(float(line.strip()) for line in path.read_text().splitlines() if line.strip())
        if path.exists()
        else fallback
    )
    if len(values) != len(fallback):
        raise RuntimeError(
            f"Unexpected golddistr dimensionality for {path}: expected {len(fallback)}, found {len(values)}"
        )
    if not 2 <= len(values) <= 1024:
        raise RuntimeError(
            f"Unexpected golddistr group count for {path}: expected 2..1024, found {len(values)}"
        )
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise RuntimeError(f"Invalid golddistr values for {path}: values must be finite and non-negative")
    total = math.fsum(values)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-5):
        raise RuntimeError(
            f"Invalid golddistr probability mass for {path}: expected 1.0, found {total:.12g}"
        )
    return values


def _ntcir_rel_level(value: object) -> str:
    normalized = str(value).strip().upper()
    if normalized in {"L2", "L1", "REL"}:
        return "L1"
    if normalized in {"L0", "NONREL", ""}:
        return "L0"
    raise ValueError(f"Unsupported NTCIREVAL relevance label: {value!r}")


def _unique_item_ids(values: Iterable[object]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for raw_value in values:
        value = str(raw_value or "").strip()
        if not value or value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def _ranked_item_judgments(
    ranked_item_ids: list[str],
    *,
    relevant_item_ids: list[str] | None = None,
    judgments: dict[str, str] | None = None,
) -> list[tuple[str, str]]:
    unique_ranked_item_ids = _unique_item_ids(ranked_item_ids)
    if judgments is not None:
        normalized = {
            str(item_id).strip(): _ntcir_rel_level(label)
            for item_id, label in judgments.items()
            if str(item_id).strip()
        }
        return [(item_id, normalized.get(item_id, "L0")) for item_id in unique_ranked_item_ids]
    relevant = {str(item_id).strip() for item_id in (relevant_item_ids or []) if str(item_id).strip()}
    return [(item_id, "L1" if item_id in relevant else "L0") for item_id in unique_ranked_item_ids]


def _normalized_id_mapping(
    values: Mapping[object, object],
    *,
    label: str,
) -> dict[str, object]:
    normalized: dict[str, object] = {}
    originals: dict[str, str] = {}
    for raw_item_id, value in values.items():
        original = str(raw_item_id)
        item_id = original.strip()
        if not item_id:
            raise ValueError(f"{label} contains an empty item id")
        previous = originals.get(item_id)
        if previous is not None and previous != original:
            raise ValueError(
                f"{label} item ids collide after surrounding-whitespace normalization: "
                f"{previous!r} and {original!r}"
            )
        originals[item_id] = original
        normalized[item_id] = value
    return normalized


def _normalized_group_vector(
    vector: Iterable[object],
    *,
    item_id: str,
    width: int,
) -> list[float]:
    try:
        values = [float(value) for value in vector]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{item_id}: group-membership vector contains a non-number") from exc
    if len(values) != width:
        raise ValueError(
            f"{item_id}: group-membership width {len(values)} does not match {width} groups"
        )
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ValueError(
            f"{item_id}: group-membership values must be finite and non-negative"
        )
    total = math.fsum(values)
    if total == 0.0:
        return [1.0 / width for _ in range(width)]
    return [value / total for value in values]


def _prepared_topic_rows(
    ranked_item_ids: Iterable[object],
    *,
    relevant_item_ids: Iterable[object] | None,
    judgments: Mapping[object, object] | None,
    gmemb: Mapping[object, Iterable[object]],
    group_count: int,
) -> tuple[list[str], list[tuple[str, str]], list[tuple[str, list[float]]]]:
    """Normalize one topic once for aligned `.res`, `.rel`, and `.gmemb` rows."""

    if group_count <= 0:
        raise ValueError("NTCIREVAL group count must be positive")
    ranked = [str(item_id).strip() for item_id in ranked_item_ids]
    if any(not item_id for item_id in ranked):
        raise ValueError("ranked item ids must not be empty")
    # A run may expose the same document at more than one rank.  NTCIREVAL's
    # `.res` input is an ordered occurrence list, while `.rel` and `.gmemb` are
    # identity-keyed lookup tables.  Preserve every ranked occurrence below,
    # but materialize each lookup identity exactly once.
    unique_ranked = _unique_item_ids(ranked)

    normalized_judgments = (
        _normalized_id_mapping(judgments, label="judgments")
        if judgments is not None
        else None
    )
    normalized_relevant = (
        [str(item_id).strip() for item_id in relevant_item_ids]
        if relevant_item_ids is not None
        else None
    )
    relevance_rows = _ranked_item_judgments(
        ranked,
        relevant_item_ids=normalized_relevant,
        judgments=(
            {item_id: str(label) for item_id, label in normalized_judgments.items()}
            if normalized_judgments is not None
            else None
        ),
    )

    normalized_gmemb = _normalized_id_mapping(gmemb, label="group membership")
    missing = [item_id for item_id in unique_ranked if item_id not in normalized_gmemb]
    if missing:
        preview = ", ".join(repr(item_id) for item_id in missing[:3])
        raise ValueError(f"missing group-membership vectors for ranked items: {preview}")
    group_rows = [
        (
            item_id,
            _normalized_group_vector(
                normalized_gmemb[item_id],
                item_id=item_id,
                width=group_count,
            ),
        )
        for item_id in unique_ranked
    ]
    return ranked, relevance_rows, group_rows


def parse_ntcir_metrics(stdout: str, topic_id: str) -> dict[str, float]:
    metrics: dict[str, float] = {}
    prefix = f"{topic_id} "
    for line in stdout.splitlines():
        if not line.startswith(prefix) or "=" not in line:
            continue
        metric_name, _, value = line[len(prefix) :].partition("=")
        try:
            metrics[metric_name.strip()] = float(value.strip())
        except ValueError:
            continue
    return metrics


def zero_ntcir_metrics(cutoff: int) -> dict[str, float]:
    suffix = f"@{cutoff:04d}"
    metrics: dict[str, float] = {}
    for name in NATIVE_METRIC_NAMES:
        metrics[name] = 0.0
        metrics[f"{name}{suffix}"] = 0.0
    return metrics


def format_ntcir_native_output(
    topic_id: str,
    metrics: Mapping[str, float],
    *,
    syslen: int,
    jrel: int,
    jnonrel: int,
    cutoff: int,
) -> str:
    suffix = f"@{cutoff:04d}"
    lines = [f"{topic_id} # syslen={syslen} jrel={jrel} jnonrel={jnonrel}"]
    for name in NATIVE_METRIC_NAMES:
        lines.append(f"{topic_id} {name}=              {metrics.get(name, 0.0):.4f}")
    for name in NATIVE_METRIC_NAMES:
        lines.append(f"{topic_id} {name}{suffix}=         {metrics.get(name + suffix, 0.0):.4f}")
    return "\n".join(lines) + "\n"


class NtcirGfrRunner:
    """Score topic rankings with ntcir_eval GFlabel/GFRcompute.

    Callers provide attribute specs and ranked items prepared by dataset adapters.
    """

    def __init__(
        self,
        ntcir_dir: str | Path,
        cutoff: int = 10,
        gains: str = "1:3",
        attribute_specs: Mapping[str, FairRankingAttributeSpec] | Iterable[FairRankingAttributeSpec] | None = None,
    ) -> None:
        self.ntcir_dir = Path(ntcir_dir)
        self.cutoff = cutoff
        # With the default gains 1:3, ERR satisfaction is 1/4 for L1 and 3/4 for L2.
        # Binary relevance uses L0 and L1 with the same gain scale.
        self.gains = gains
        self._gold_cache: dict[str, tuple[float, ...]] = {}
        self._attribute_specs: dict[str, FairRankingAttributeSpec] = {}
        if attribute_specs is not None:
            self.register_attribute_specs(attribute_specs)

    @property
    def binary_path(self) -> Path:
        return self.ntcir_dir / "ntcir_eval"

    def ensure_binary(self) -> Path:
        binary = self.binary_path
        if binary.exists():
            return binary
        return self._build_binary(force=False)

    def _build_binary(self, *, force: bool) -> Path:
        binary = self.binary_path
        makefile = self.ntcir_dir / "Makefile"
        if not makefile.exists():
            raise RuntimeError(
                f"NTCIREVAL binary is missing at {binary} and {makefile} does not exist for an automatic build."
            )
        command = ["make"]
        if force:
            command.append("-B")
        command.extend(["-C", str(self.ntcir_dir), "ntcir_eval"])
        result = subprocess.run(
            command,
            text=True,
            capture_output=True,
            check=False,
        )
        if result.returncode != 0 or not binary.exists():
            raise RuntimeError(
                "Failed to build NTCIREVAL. "
                f"Command: {' '.join(command)}\n"
                f"stdout:\n{result.stdout}\n"
                f"stderr:\n{result.stderr}"
            )
        return binary

    def _run_ntcir_eval(
        self,
        args: list[str],
        *,
        input_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        command = [str(self.ensure_binary()), *args]
        try:
            return subprocess.run(
                command,
                input=input_text,
                text=True,
                capture_output=True,
                check=False,
            )
        except OSError as exc:
            if exc.errno != errno.ENOEXEC:
                raise
        rebuilt = self._build_binary(force=True)
        retry_command = [str(rebuilt), *args]
        try:
            return subprocess.run(
                retry_command,
                input=input_text,
                text=True,
                capture_output=True,
                check=False,
            )
        except OSError as exc:
            raise RuntimeError(
                "NTCIREVAL binary exists but is not runnable on this machine, "
                "and automatic rebuild did not produce a working executable. "
                f"Binary: {rebuilt}"
            ) from exc

    def gold_distribution_path(self, attribute_name: str) -> Path:
        return self.ntcir_dir / f"{attribute_name}.golddistr"

    def register_attribute_specs(
        self,
        attribute_specs: Mapping[str, FairRankingAttributeSpec] | Iterable[FairRankingAttributeSpec],
    ) -> None:
        """Register dataset-specific fair-ranking attributes."""
        self._attribute_specs.update(attribute_specs_by_name(attribute_specs))

    def attribute_spec(self, attribute_name: str) -> FairRankingAttributeSpec:
        try:
            return self._attribute_specs[attribute_name]
        except KeyError as exc:
            known = ", ".join(sorted(self._attribute_specs))
            raise ValueError(f"Unsupported NTCIREVAL attribute: {attribute_name}. Known attributes: {known}") from exc

    def gold_distribution(self, attribute_name: str) -> tuple[float, ...]:
        cached = self._gold_cache.get(attribute_name)
        if cached is not None:
            return cached
        spec = self.attribute_spec(attribute_name)
        distribution = load_gold_distribution(
            self.gold_distribution_path(attribute_name),
            spec.fallback_gold_distribution,
        )
        self._gold_cache[attribute_name] = distribution
        return distribution

    def score_ranking_topic(
        self,
        *,
        output_dir: Path,
        topic: FairRankingTopicInput,
        attribute_name: str,
        attribute_spec: FairRankingAttributeSpec | None = None,
    ) -> NtcirTopicScore:
        """Score one dataset-neutral fair-ranking topic."""
        if attribute_spec is not None:
            self.register_attribute_specs([attribute_spec])
        spec = self.attribute_spec(attribute_name)
        return self.score_topic(
            output_dir=output_dir,
            topic_id=topic.topic_id,
            ranked_item_ids=list(topic.ranked_item_ids),
            relevant_item_ids=list(topic.relevant_item_ids) if topic.judgments is None else None,
            gmemb=topic.group_membership(attribute_name, spec=spec),
            attribute_name=attribute_name,
            judgments=dict(topic.judgments) if topic.judgments is not None else None,
        )

    def score_topic(
        self,
        *,
        output_dir: Path,
        topic_id: str,
        ranked_item_ids: list[str],
        relevant_item_ids: list[str] | None = None,
        gmemb: dict[str, list[float]],
        attribute_name: str,
        judgments: dict[str, str] | None = None,
    ) -> NtcirTopicScore:
        gold_distribution = self.gold_distribution(attribute_name)
        output_dir.mkdir(parents=True, exist_ok=True)
        rel_path = output_dir / f"{topic_id}.rel"
        gmemb_path = output_dir / f"{topic_id}.gmemb"
        gold_path = output_dir / f"{attribute_name}.golddistr"
        res_path = output_dir / f"{topic_id}.res"
        (
            serialized_ranked_item_ids,
            relevance_rows,
            group_membership_rows,
        ) = _prepared_topic_rows(
            ranked_item_ids,
            relevant_item_ids=relevant_item_ids,
            judgments=judgments,
            gmemb=gmemb,
            group_count=len(gold_distribution),
        )
        serialized_ids = _line_serializable_item_ids(
            [
                *serialized_ranked_item_ids,
                *(item_id for item_id, _ in relevance_rows),
                *(item_id for item_id, _ in group_membership_rows),
            ]
        )
        public_ranked_item_ids = [
            serialized_ids[item_id] for item_id in serialized_ranked_item_ids
        ]

        def write_topic_labels(rel_file: Path, gmemb_file: Path, item_ids: Mapping[str, str]) -> None:
            rel_file.write_text(
                "".join(f"{item_ids[item_id]} {label}\n" for item_id, label in relevance_rows)
            )
            gmemb_file.write_text(
                "".join(
                    # GFlabel matches the first field to each ranked-list item ID.
                    f"{item_ids[item_id]} {' '.join(f'{value:.12f}' for value in vector)}\n"
                    for item_id, vector in group_membership_rows
                )
            )

        write_topic_labels(rel_path, gmemb_path, serialized_ids)
        gold_path.write_text("".join(f"{value:.12f}\n" for value in gold_distribution))
        res_path.write_text("".join(f"{item_id}\n" for item_id in public_ranked_item_ids))

        expected_jrel = sum(label == "L1" for _, label in relevance_rows)
        expected_jnonrel = sum(label == "L0" for _, label in relevance_rows)
        # Return zero scores for empty rankings and all-L0 topics.
        # NTCIREVAL reports `no rel doc` for the all-L0 case.
        if not serialized_ranked_item_ids or expected_jrel == 0:
            metrics = zero_ntcir_metrics(self.cutoff)
            return NtcirTopicScore(
                metrics=metrics,
                native_output=format_ntcir_native_output(
                    topic_id,
                    metrics,
                    syslen=len(serialized_ranked_item_ids),
                    jrel=0,
                    jnonrel=expected_jnonrel,
                    cutoff=self.cutoff,
                ),
                gold_distribution=gold_distribution,
            )

        def evaluate(
            *,
            evaluator_ranked_item_ids: list[str],
            evaluator_rel_path: Path,
            evaluator_gmemb_path: Path,
        ) -> tuple[dict[str, float], str]:
            label = self._run_ntcir_eval(
                [
                    "GFlabel",
                    "-gm",
                    str(evaluator_gmemb_path),
                    "-ngroups",
                    str(len(gold_distribution)),
                ],
                input_text="".join(f"{item_id}\n" for item_id in evaluator_ranked_item_ids),
            )
            _validate_gflabel_result(
                label,
                topic_id=topic_id,
                ranked_item_ids=evaluator_ranked_item_ids,
                ngroups=len(gold_distribution),
            )
            compute = self._run_ntcir_eval(
                [
                    "GFRcompute",
                    "-r",
                    str(evaluator_rel_path),
                    "-gdistr",
                    str(gold_path),
                    "-ngroups",
                    str(len(gold_distribution)),
                    "-cutoffs",
                    str(self.cutoff),
                    "-g",
                    self.gains,
                    "-out",
                    topic_id,
                ],
                input_text=label.stdout,
            )
            metrics = _validate_gfrcompute_result(
                compute,
                topic_id=topic_id,
                cutoff=self.cutoff,
                expected_syslen=len(evaluator_ranked_item_ids),
                expected_jrel=expected_jrel,
                expected_jnonrel=expected_jnonrel,
            )
            return metrics, compute.stdout

        try:
            metrics, native_output = evaluate(
                evaluator_ranked_item_ids=public_ranked_item_ids,
                evaluator_rel_path=rel_path,
                evaluator_gmemb_path=gmemb_path,
            )
        except _NtcirEvaluationError as original_error:
            aliases = _stable_evaluator_aliases(
                [
                    *serialized_ranked_item_ids,
                    *(item_id for item_id, _ in relevance_rows),
                    *(item_id for item_id, _ in group_membership_rows),
                ]
            )
            aliased_ranked_item_ids = [aliases[item_id] for item_id in serialized_ranked_item_ids]
            with tempfile.TemporaryDirectory(prefix="ntcir-evaluator-alias-") as temporary_dir:
                alias_dir = Path(temporary_dir)
                alias_rel_path = alias_dir / "topic.rel"
                alias_gmemb_path = alias_dir / "topic.gmemb"
                write_topic_labels(alias_rel_path, alias_gmemb_path, aliases)
                try:
                    metrics, native_output = evaluate(
                        evaluator_ranked_item_ids=aliased_ranked_item_ids,
                        evaluator_rel_path=alias_rel_path,
                        evaluator_gmemb_path=alias_gmemb_path,
                    )
                except _NtcirEvaluationError as alias_error:
                    raise RuntimeError(
                        f"ntcir_eval failed for {topic_id} with original item IDs and with the "
                        "evaluator-only stable-alias fallback.\n"
                        f"Original failure: {original_error}\n"
                        f"Alias failure: {alias_error}"
                    ) from alias_error
        return NtcirTopicScore(
            metrics=metrics,
            native_output=native_output,
            gold_distribution=gold_distribution,
        )


__all__ = [
    "NtcirGfrRunner",
    "NtcirTopicScore",
    "format_ntcir_native_output",
    "load_gold_distribution",
    "parse_ntcir_metrics",
    "zero_ntcir_metrics",
]
