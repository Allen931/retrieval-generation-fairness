from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Protocol

from retrieval_generation_fairness.core.utils.imports import require_dependency


ValidatedPayload = tuple[list[dict[str, object]] | None, list[dict[str, object]]]
JsonParseOutcome = Literal[
    "accepted_items",
    "recognized_empty",
    "all_items_invalid",
    "hard_parse_error",
]
ThinkingStatus = Literal[
    "none",
    "complete",
    "unmatched_closing_prefix",
    "unterminated",
]


class JsonPayloadValidator(Protocol):
    def __call__(self, payload: object, *, allow_empty: bool) -> ValidatedPayload: ...


@dataclass(frozen=True, slots=True)
class JsonTextCandidate:
    strategy: str
    text: str
    offset: int
    end_offset: int
    rejection_reason: str | None = None


@dataclass(frozen=True, slots=True)
class JsonCandidateMergeResult:
    items: list[dict[str, object]]
    rejected_items: list[dict[str, object]]
    candidate_details: list[dict[str, object]]
    selection_strategy: str
    parse_outcome: JsonParseOutcome
    selected_candidate_count: int
    thinking_status: ThinkingStatus
    thinking_spans: tuple[tuple[int, int], ...]
    visible_answer_spans: tuple[tuple[int, int], ...]
    excluded_thinking_chars: int
    failure_reason: str | None = None


@dataclass(frozen=True, slots=True)
class _VisibleAnswerView:
    text: str
    thinking_status: ThinkingStatus
    thinking_spans: tuple[tuple[int, int], ...]
    visible_answer_spans: tuple[tuple[int, int], ...]
    excluded_thinking_chars: int


@dataclass(frozen=True, slots=True)
class _BalancedJsonScan:
    block: str | None
    resume_offset: int | None = None
    nested_opening_offsets: tuple[int, ...] = ()
    quoted_spans: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True, slots=True)
class _EvaluatedJsonCandidate:
    candidate: JsonTextCandidate
    repaired: object | None
    validated: list[dict[str, object]] | None
    rejected: list[dict[str, object]]
    rejection_reason: str | None = None


_THINK_OPEN_TAG = "<think>"
_THINK_CLOSE_TAG = "</think>"


def _merge_source_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _single_quote_is_word_internal(text: str, index: int) -> bool:
    return (
        0 < index < len(text) - 1
        and text[index - 1].isalnum()
        and text[index + 1].isalnum()
    )


def _quote_closes_at_credible_boundary(
    text: str,
    *,
    quote_start: int,
    quote: str,
) -> bool:
    """Check whether the quoted span ends at a token boundary.

    Tags inside complete quoted tokens are literal. Accept the first unescaped
    matching quote at a JSON or prose token boundary; otherwise resume
    protocol-tag scanning.
    """

    escaped = False
    for cursor in range(quote_start + 1, len(text)):
        char = text[cursor]
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char != quote:
            continue
        if quote == "'" and _single_quote_is_word_internal(text, cursor):
            continue
        if cursor + 1 >= len(text):
            return True
        following = text[cursor + 1]
        return not following.isalnum() and following != "_"
    return False


def _visible_answer_view(text: str) -> _VisibleAnswerView:
    """Mask thinking spans in the answer while preserving character positions.

    Tags outside escaped single- or double-quoted strings act as control tokens.
    A matched ``<think>...</think>`` span is hidden. An unmatched closing tag
    marks everything through that tag as hidden reasoning. Parsing then starts
    after the tag.
    """

    excluded_spans: list[tuple[int, int]] = []
    active_thinking_start: int | None = None
    thinking_depth = 0
    quote: str | None = None
    quote_start: int | None = None
    escaped = False
    saw_complete_span = False
    saw_unmatched_closing_prefix = False
    cursor = 0

    while cursor < len(text):
        char = text[cursor]
        if quote is not None:
            tag_at_cursor = text.startswith(_THINK_OPEN_TAG, cursor) or text.startswith(
                _THINK_CLOSE_TAG,
                cursor,
            )
            if (
                not escaped
                and tag_at_cursor
                and quote_start is not None
                and not _quote_closes_at_credible_boundary(
                    text,
                    quote_start=quote_start,
                    quote=quote,
                )
            ):
                # Resume protocol-tag scanning at the same source offset after
                # an unclosed quote.
                quote = None
                quote_start = None
                escaped = False
                continue
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                if quote != "'" or not _single_quote_is_word_internal(text, cursor):
                    quote = None
                    quote_start = None
            cursor += 1
            continue

        if char in {'"', "'"}:
            # Apostrophes inside ordinary words are not string delimiters.
            if char != "'" or cursor == 0 or not text[cursor - 1].isalnum():
                quote = char
                quote_start = cursor
                escaped = False
            cursor += 1
            continue

        if text.startswith(_THINK_OPEN_TAG, cursor):
            if thinking_depth == 0:
                active_thinking_start = cursor
            thinking_depth += 1
            cursor += len(_THINK_OPEN_TAG)
            continue

        if text.startswith(_THINK_CLOSE_TAG, cursor):
            tag_end = cursor + len(_THINK_CLOSE_TAG)
            if thinking_depth:
                thinking_depth -= 1
                if thinking_depth == 0 and active_thinking_start is not None:
                    excluded_spans.append((active_thinking_start, tag_end))
                    active_thinking_start = None
                    saw_complete_span = True
            else:
                excluded_spans.append((0, tag_end))
                saw_unmatched_closing_prefix = True
            cursor = tag_end
            continue

        cursor += 1

    unterminated = thinking_depth > 0 and active_thinking_start is not None
    if unterminated:
        excluded_spans.append((active_thinking_start, len(text)))

    merged_spans = _merge_source_spans(excluded_spans)
    if unterminated:
        thinking_status: ThinkingStatus = "unterminated"
    elif saw_unmatched_closing_prefix:
        thinking_status = "unmatched_closing_prefix"
    elif saw_complete_span:
        thinking_status = "complete"
    else:
        thinking_status = "none"

    visible_spans: list[tuple[int, int]] = []
    previous_end = 0
    for start, end in merged_spans:
        if previous_end < start:
            visible_spans.append((previous_end, start))
        previous_end = max(previous_end, end)
    if previous_end < len(text):
        visible_spans.append((previous_end, len(text)))

    if not merged_spans:
        masked = text
    else:
        masked_chars = list(text)
        for start, end in merged_spans:
            for index in range(start, end):
                if masked_chars[index] not in "\r\n":
                    masked_chars[index] = " "
        masked = "".join(masked_chars)

    return _VisibleAnswerView(
        text=masked,
        thinking_status=thinking_status,
        thinking_spans=tuple(merged_spans),
        visible_answer_spans=tuple(visible_spans),
        excluded_thinking_chars=sum(end - start for start, end in merged_spans),
    )


def repair_json_value(text: str) -> object | None:
    require_dependency("json_repair", "json-repair")
    from json_repair import repair_json

    try:
        return repair_json(text, return_objects=True)
    except Exception:
        return None


def _previous_nonspace(text: str, index: int, lower_bound: int) -> int:
    previous = index
    while previous >= lower_bound and text[previous].isspace():
        previous -= 1
    return previous


def _word_ending_at(text: str, end: int, lower_bound: int) -> tuple[str, int]:
    start = end
    while start >= lower_bound and (text[start].isalnum() or text[start] in "_-.$"):
        start -= 1
    return text[start + 1 : end + 1], start


def _quoted_token_is_structural(text: str, quote_end: int, lower_bound: int) -> bool:
    quote = text[quote_end]
    cursor = quote_end - 1
    while cursor >= lower_bound:
        if text[cursor] == quote:
            backslashes = 0
            probe = cursor - 1
            while probe >= lower_bound and text[probe] == "\\":
                backslashes += 1
                probe -= 1
            if backslashes % 2 == 0:
                before_quote = _previous_nonspace(text, cursor - 1, lower_bound)
                return before_quote < lower_bound or text[before_quote] in "[{,:"
        cursor -= 1
    return False


def _is_structurally_nested_opening(
    text: str,
    index: int,
    start: int,
    closing_stack: list[str],
) -> bool:
    """Return whether an opener is attached to the active JSON container.

    During the scan, JSON value delimiters mark nested containers; intervening
    prose starts a separate recoverable block.
    """

    previous = _previous_nonspace(text, index - 1, start)
    if previous < start:
        return False
    previous_char = text[previous]
    if previous_char in "[{]}":
        return True
    if previous_char in {'"', "'"}:
        return _quoted_token_is_structural(text, previous, start)
    if previous_char == ":":
        # A colon attaches a container only when the active parent is an
        # object and the colon follows a key token that starts at an object
        # boundary. This keeps repairable ``{answers:[...]`` nested while a
        # prose label such as ``thought Final: [...]`` remains recoverable.
        if not closing_stack or closing_stack[-1] != "}":
            return False
        key_end = _previous_nonspace(text, previous - 1, start)
        if key_end < start:
            return False
        if text[key_end] in {'"', "'"}:
            return _quoted_token_is_structural(text, key_end, start)
        key, before_key = _word_ending_at(text, key_end, start)
        boundary = _previous_nonspace(text, before_key, start)
        return bool(key) and boundary >= start and text[boundary] in "{,"
    if previous_char == ",":
        value_end = _previous_nonspace(text, previous - 1, start)
        if value_end < start:
            return True
        value_char = text[value_end]
        if value_char in "]}\"'" or value_char.isdigit():
            return True
        word, _ = _word_ending_at(text, value_end, start)
        return word.lower() in {"true", "false", "null"}
    if previous_char.isdigit() or previous_char in ".+-":
        return True
    word, _ = _word_ending_at(text, previous, start)
    return word.lower() in {"true", "false", "null"}


def _scan_balanced_json_block(text: str, start: int) -> _BalancedJsonScan:
    closing_stack: list[str] = []
    quote: str | None = None
    quote_start: int | None = None
    escaped = False
    nested_opening_offsets: list[int] = []
    quoted_spans: list[tuple[int, int]] = []
    for index in range(start, len(text)):
        char = text[index]
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                if quote_start is not None:
                    quoted_spans.append((quote_start, index + 1))
                quote = None
                quote_start = None
            continue

        # Once an opening ``{``/``[`` has established a JSON-looking scan, both
        # JSON double quotes and the single quotes supported by json_repair are
        # string delimiters regardless of the preceding repairable syntax.
        if char in {'"', "'"}:
            quote = char
            quote_start = index
            continue
        if char in "[{":
            if closing_stack and _is_structurally_nested_opening(
                text,
                index,
                start,
                closing_stack,
            ):
                nested_opening_offsets.append(index)
            closing_stack.append("]" if char == "[" else "}")
            continue
        if char not in "]}":
            continue
        if not closing_stack or char != closing_stack[-1]:
            return _BalancedJsonScan(
                None,
                resume_offset=index + 1,
                nested_opening_offsets=tuple(nested_opening_offsets),
                quoted_spans=tuple(quoted_spans),
            )
        closing_stack.pop()
        if not closing_stack:
            return _BalancedJsonScan(text[start : index + 1])
    if quote is not None and quote_start is not None:
        quoted_spans.append((quote_start, len(text)))
    return _BalancedJsonScan(
        None,
        nested_opening_offsets=tuple(nested_opening_offsets),
        quoted_spans=tuple(quoted_spans),
    )


def _complete_json_atom_spans(text: str) -> list[tuple[int, int]]:
    """Return non-overlapping complete mixed-stack blocks for lexical masking."""

    spans: list[tuple[int, int]] = []
    cursor = 0
    while cursor < len(text):
        if text[cursor] not in "[{":
            cursor += 1
            continue
        scan = _scan_balanced_json_block(text, cursor)
        if scan.block is None:
            cursor += 1
            continue
        end = cursor + len(scan.block)
        spans.append((cursor, end))
        cursor = end
    return spans


def _mark_closed_prose_string_positions(
    text: str,
    blocked: bytearray,
) -> None:
    """Mask complete quoted prose without swallowing JSON key/value quotes.

    While looking for the prose string's closing quote, a complete mixed-stack
    JSON block is skipped as one unit. Its internal key/value quotes therefore
    cannot close the prose string. If a block inside the putative string is
    unclosed, the prose string is left unmasked so a previously complete block
    can still be recovered by the normal scanner.
    """

    atom_spans = _complete_json_atom_spans(text)
    atom_by_start = {start: end for start, end in atom_spans}
    search = 0

    def matching_quote_end(
        start: int,
        quote: str,
        *,
        upper_bound: int | None = None,
    ) -> int | None:
        escaped = False
        stop = len(text) if upper_bound is None else min(upper_bound, len(text))
        for probe in range(start + 1, stop):
            char = text[probe]
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                return probe
        return None

    def quote_can_open(index: int) -> bool:
        quote = text[index]
        if quote == "'" and index > 0 and text[index - 1].isalnum():
            return False
        return True

    def closes_prose_at_boundary(index: int) -> bool:
        """Return whether ``index`` is lexically a prose-string closer.

        A quote immediately after a literal ``{``/``[`` inside prose can look
        like the opening quote of an incomplete JSON key or value.  Complete
        JSON atoms have already been skipped above, so an EOF/separator after
        this quote makes it the enclosing prose closer instead.  This keeps a
        literal trailing bracket from pairing with an unrelated later quote.
        """

        if index + 1 >= len(text):
            return True
        following = text[index + 1]
        return following.isspace() or following in ",;:.)]}"

    def prose_closer_inside_atom(
        atom_start: int,
        atom_end: int,
        quote_start: int,
        quote: str,
    ) -> int | None:
        """Find a real prose closer hidden by a falsely spanning atom.

        Literal brackets in two separate prose strings can otherwise form one
        apparent balanced atom across an intervening JSON payload.  Structural
        JSON string pairs inside a genuine atom are skipped; a same-quote prose
        closer before the apparent atom ends prevents that atom from being
        treated as opaque.
        """

        probe = atom_start
        escaped = False
        while probe < atom_end:
            char = text[probe]
            if escaped:
                escaped = False
                probe += 1
                continue
            if char == "\\":
                escaped = True
                probe += 1
                continue
            if char != quote:
                probe += 1
                continue
            if quote == "'" and _single_quote_is_word_internal(text, probe):
                probe += 1
                continue
            previous = _previous_nonspace(text, probe - 1, quote_start + 1)
            if (
                previous >= quote_start + 1
                and text[previous] in "[{,:"
                and not closes_prose_at_boundary(probe)
            ):
                quote_end = matching_quote_end(
                    probe,
                    quote,
                    upper_bound=atom_end,
                )
                if quote_end is None:
                    return None
                probe = quote_end + 1
                continue
            return probe
        return None

    while search < len(text):
        while search < len(text):
            atom_end = atom_by_start.get(search)
            if atom_end is not None:
                search = atom_end
                continue
            if text[search] in {'"', "'"} and quote_can_open(search):
                break
            search += 1
        if search >= len(text):
            return
        quote_start = search
        quote = text[quote_start]
        cursor = quote_start + 1
        escaped = False
        while cursor < len(text):
            # Consume escape state before consulting atom spans.  Otherwise a
            # backslash immediately before ``[x]``/``{x}`` can be carried past
            # the whole atom and make the real prose closer disappear.
            if escaped:
                escaped = False
                cursor += 1
                continue
            atom_end = atom_by_start.get(cursor)
            if atom_end is not None:
                prose_closer = prose_closer_inside_atom(
                    cursor,
                    atom_end,
                    quote_start,
                    quote,
                )
                if prose_closer is not None:
                    cursor = prose_closer
                    continue
                cursor = atom_end
                continue
            char = text[cursor]
            if char == "\\":
                escaped = True
                cursor += 1
                continue
            if char == quote:
                if quote == "'" and _single_quote_is_word_internal(text, cursor):
                    cursor += 1
                    continue
                previous = _previous_nonspace(text, cursor - 1, quote_start + 1)
                if (
                    previous >= quote_start + 1
                    and text[previous] in "[{,:"
                    and not closes_prose_at_boundary(cursor)
                ):
                    quote_end = matching_quote_end(cursor, quote)
                    if quote_end is None:
                        search = quote_start + 1
                        break
                    cursor = quote_end + 1
                    continue
                blocked[quote_start : cursor + 1] = (
                    b"\x01" * (cursor + 1 - quote_start)
                )
                search = cursor + 1
                break
            cursor += 1
        else:
            return


def extract_top_level_json_blocks(text: str) -> list[JsonTextCandidate]:
    """Extract complete, non-overlapping top-level JSON-looking blocks.

    A successfully closed outer block advances the cursor to its end, so nested
    objects and arrays are never emitted as separate candidates. A mismatched
    closer ends its failed candidate and permits recovery after that boundary;
    an EOF failure suppresses structurally nested openers recorded by its scan.
    An unterminated quoted string fails closed through end-of-text.
    """

    candidates: list[JsonTextCandidate] = []
    blocked_string_positions = bytearray(len(text))
    _mark_closed_prose_string_positions(text, blocked_string_positions)

    cursor = 0
    blocked_nested_openings: set[int] = set()
    while cursor < len(text):
        if (
            blocked_string_positions[cursor]
            or cursor in blocked_nested_openings
            or text[cursor] not in "[{"
        ):
            cursor += 1
            continue

        scan = _scan_balanced_json_block(text, cursor)
        block = scan.block
        if block is None:
            blocked_nested_openings.update(scan.nested_opening_offsets)
            for quote_start, quote_end in scan.quoted_spans:
                blocked_string_positions[quote_start:quote_end] = (
                    b"\x01" * (quote_end - quote_start)
                )
            # A concrete mismatched closer ends the failed candidate. Openers
            # after it are eligible independent blocks. EOF failures have no
            # such boundary, so continue locally while suppressing every nested
            # opener recorded by the failed scan.
            if scan.resume_offset is not None:
                cursor = scan.resume_offset
            else:
                cursor += 1
            continue

        end_offset = cursor + len(block)
        candidates.append(
            JsonTextCandidate(
                strategy="extracted_json_block",
                text=block,
                offset=cursor,
                end_offset=end_offset,
            )
        )
        cursor = end_offset
    return candidates


def extract_repairable_object_fragments(text: str) -> list[JsonTextCandidate]:
    """Extract non-overlapping object fragments in their original text order.

    Scan the original text once, skipping braces inside quoted spans, including
    spans cut off at end-of-text. Keep a complete outer object and its nested
    objects as one fragment. Record a truncated object as rejected and retain
    its complete nested objects for separate recovery.
    Track curly braces here; JSON repair handles missing array brackets after
    an object has closed with ``}`` in the original text.
    """

    fragments: list[JsonTextCandidate] = []
    open_starts: list[int] = []
    closed_children: list[list[JsonTextCandidate]] = []
    quote: str | None = None
    escaped = False

    for index, char in enumerate(text):
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue

        if char in {'"', "'"}:
            # An apostrophe inside an ordinary word is not a source string
            # delimiter. Structural single-quoted strings and quoted prose use
            # the same escape-aware lexical state as double-quoted strings.
            if char == "'" and index > 0 and text[index - 1].isalnum():
                continue
            quote = char
            escaped = False
            continue
        if char == "{":
            open_starts.append(index)
            closed_children.append([])
            continue
        if char != "}" or not open_starts:
            continue

        start = open_starts.pop()
        nested = closed_children.pop()
        candidate = JsonTextCandidate(
            strategy="repaired_object_fragment",
            text=text[start : index + 1],
            offset=start,
            end_offset=index + 1,
        )
        if open_starts:
            # The newly closed outer candidate structurally owns every nested
            # child accumulated in ``nested``; retaining only it avoids rereads.
            closed_children[-1].append(candidate)
        else:
            fragments.append(candidate)

    if open_starts:
        outer_start = open_starts[0]
        fragments.append(
            JsonTextCandidate(
                strategy="repaired_object_fragment",
                text=text[outer_start:],
                offset=outer_start,
                end_offset=len(text),
                rejection_reason="unterminated_object_fragment",
            )
        )
        recovered_children = [
            child
            for frame_children in closed_children
            for child in frame_children
        ]
        fragments.extend(sorted(recovered_children, key=lambda item: item.offset))
    return fragments


def string_candidate_payloads(text: str) -> list[JsonTextCandidate]:
    return [
        JsonTextCandidate(
            strategy="full_text_json_repair",
            text=text,
            offset=0,
            end_offset=len(text),
        ),
        *extract_top_level_json_blocks(text),
    ]


def _candidate_payload_outcome(
    validated: list[dict[str, object]] | None,
    rejected: list[dict[str, object]],
    *,
    rejection_reason: str | None = None,
) -> str:
    if validated is None:
        return rejection_reason or "unrecognized_payload"
    if validated:
        return "partial_valid" if rejected else "accepted_items"
    if rejected:
        return "all_items_invalid"
    return "recognized_empty"


def _result_parse_outcome(
    items: list[dict[str, object]],
    rejected_items: list[dict[str, object]],
    *,
    interpretable_payload_found: bool,
) -> JsonParseOutcome:
    if items:
        return "accepted_items"
    if not interpretable_payload_found:
        return "hard_parse_error"
    if rejected_items:
        return "all_items_invalid"
    return "recognized_empty"


def validated_payload_parse_outcome(
    validated: list[dict[str, object]] | None,
    rejected_items: list[dict[str, object]],
) -> JsonParseOutcome:
    """Classify an already-decoded payload with the shared diagnostics rules."""

    return _result_parse_outcome(
        [] if validated is None else validated,
        rejected_items,
        interpretable_payload_found=validated is not None,
    )


def merge_repaired_json_candidates(
    text: str,
    *,
    validate_payload: JsonPayloadValidator,
    candidate_duplicate_counter: Callable[[list[dict[str, object]]], int] | None = None,
) -> JsonCandidateMergeResult:
    """Repair balanced JSON, then full text, then source object fragments.

    Thinking is masked before every path and the complete visible answer is
    always repaired for diagnostics. When balanced blocks exist, closed object
    fragments outside those blocks are materialized with them in source order.
    Otherwise, a directly interpretable full-text repair is selected before
    object-fragment salvage. EOF-truncated objects are rejected without repair.
    Distinct source spans and repeated items are never deduplicated.
    """

    visible = _visible_answer_view(text)
    failure_reason: str | None = None
    if visible.thinking_status == "unterminated":
        failure_reason = "unterminated_thinking"
    elif visible.thinking_status != "none" and not visible.text.strip():
        failure_reason = "no_final_answer_after_thinking"

    evaluations: list[_EvaluatedJsonCandidate] = []
    for candidate in string_candidate_payloads(visible.text):
        repaired = repair_json_value(candidate.text)
        validated, rejected = validate_payload(repaired, allow_empty=True)
        evaluations.append(
            _EvaluatedJsonCandidate(
                candidate=candidate,
                repaired=repaired,
                validated=validated,
                rejected=rejected,
            )
        )

    source_fragments = extract_repairable_object_fragments(visible.text)
    full_evaluation = evaluations[0]
    if full_evaluation.validated is not None:
        source_rejection_reason: str | None = None
        if any(
            candidate.rejection_reason == "unterminated_object_fragment"
            for candidate in source_fragments
        ):
            source_rejection_reason = "unterminated_object_fragment"
        elif not full_evaluation.validated and not full_evaluation.rejected:
            # Treat a bare ``[`` or another container cut off at end-of-text as
            # truncated output. Complete ``[]`` lists are handled by the
            # balanced-block path above.
            source_rejection_reason = "unterminated_empty_container"
        if source_rejection_reason is not None:
            full_evaluation = _EvaluatedJsonCandidate(
                candidate=full_evaluation.candidate,
                repaired=full_evaluation.repaired,
                validated=None,
                rejected=full_evaluation.rejected,
                rejection_reason=source_rejection_reason,
            )
            evaluations[0] = full_evaluation
    interpretable_blocks = [
        evaluation
        for evaluation in evaluations[1:]
        if evaluation.validated is not None
    ]
    fragment_evaluations: list[_EvaluatedJsonCandidate] = []
    interpreted_block_spans = [
        (evaluation.candidate.offset, evaluation.candidate.end_offset)
        for evaluation in interpretable_blocks
    ]
    for candidate in source_fragments:
        if any(
            start <= candidate.offset and candidate.end_offset <= end
            for start, end in interpreted_block_spans
        ):
            continue
        if candidate.rejection_reason is not None:
            rejected = [
                {
                    "source_span": [candidate.offset, candidate.end_offset],
                    "reason": candidate.rejection_reason,
                }
            ]
            fragment_evaluations.append(
                _EvaluatedJsonCandidate(
                    candidate=candidate,
                    repaired=None,
                    validated=None,
                    rejected=rejected,
                    rejection_reason=candidate.rejection_reason,
                )
            )
            continue

        repaired = repair_json_value(candidate.text)
        validated: list[dict[str, object]] | None = None
        rejected: list[dict[str, object]] = []
        rejection_reason: str | None = None
        if repaired is None:
            rejection_reason = "object_fragment_repair_failed"
        else:
            validated, rejected = validate_payload(repaired, allow_empty=True)
            if validated is None and isinstance(repaired, dict):
                validated, rejected = validate_payload([repaired], allow_empty=True)
            if validated is None:
                rejection_reason = "unrecognized_object_fragment"
            elif not validated and rejected:
                rejection_reason = "invalid_object_fragment"
        if rejection_reason is not None and not rejected:
            rejected = [
                {
                    "source_span": [candidate.offset, candidate.end_offset],
                    "reason": rejection_reason,
                }
            ]
        fragment_evaluations.append(
            _EvaluatedJsonCandidate(
                candidate=candidate,
                repaired=repaired,
                validated=validated,
                rejected=rejected,
                rejection_reason=rejection_reason,
            )
        )

    evaluations.extend(fragment_evaluations)
    interpretable_fragments = [
        evaluation
        for evaluation in fragment_evaluations
        if evaluation.validated is not None
    ]
    if interpretable_blocks:
        selected_evaluations = sorted(
            [*interpretable_blocks, *interpretable_fragments],
            key=lambda evaluation: evaluation.candidate.offset,
        )
        if interpretable_fragments:
            selection_strategy = "json_blocks_and_object_fragments"
        else:
            selection_strategy = "extracted_json_block"
    elif full_evaluation.validated is not None:
        selected_evaluations = [full_evaluation]
        selection_strategy = "full_text_json_repair"
    elif interpretable_fragments:
        selected_evaluations = sorted(
            interpretable_fragments,
            key=lambda evaluation: evaluation.candidate.offset,
        )
        selection_strategy = "repaired_object_fragments"
    else:
        selected_evaluations = []
        selection_strategy = "unparsed"

    selected_ids = {id(evaluation) for evaluation in selected_evaluations}
    merged_items: list[dict[str, object]] = []
    rejected_items: list[dict[str, object]] = []
    for evaluation in selected_evaluations:
        if evaluation.validated is not None:
            merged_items.extend(evaluation.validated)
        rejected_items.extend(evaluation.rejected)
    if fragment_evaluations:
        for evaluation in fragment_evaluations:
            if id(evaluation) not in selected_ids:
                rejected_items.extend(evaluation.rejected)

    candidate_details: list[dict[str, object]] = []
    for evaluation in evaluations:
        candidate = evaluation.candidate
        validated = evaluation.validated
        selected = id(evaluation) in selected_ids
        within_payload_duplicates = (
            candidate_duplicate_counter(validated)
            if candidate_duplicate_counter is not None and validated is not None
            else 0
        )
        candidate_details.append(
            {
                "strategy": candidate.strategy,
                "offset": candidate.offset,
                "end_offset": candidate.end_offset,
                "source_span": [candidate.offset, candidate.end_offset],
                "repair_attempted": candidate.rejection_reason is None,
                "repair_succeeded": (
                    candidate.rejection_reason is None and evaluation.repaired is not None
                ),
                "payload_recognized": validated is not None,
                "payload_outcome": _candidate_payload_outcome(
                    validated,
                    evaluation.rejected,
                    rejection_reason=evaluation.rejection_reason,
                ),
                "rejection_reason": evaluation.rejection_reason,
                "selected": selected,
                "accepted_items": len(validated) if validated is not None else 0,
                "new_items": len(validated) if selected and validated is not None else 0,
                "duplicate_items": within_payload_duplicates,
                "within_payload_duplicate_items": within_payload_duplicates,
                "dropped_items": len(evaluation.rejected),
            }
        )

    interpretable_payload_found = bool(selected_evaluations)
    parse_outcome = _result_parse_outcome(
        merged_items,
        rejected_items,
        interpretable_payload_found=interpretable_payload_found,
    )
    return JsonCandidateMergeResult(
        items=merged_items,
        rejected_items=rejected_items,
        candidate_details=candidate_details,
        selection_strategy=selection_strategy,
        parse_outcome=parse_outcome,
        selected_candidate_count=len(selected_evaluations),
        thinking_status=visible.thinking_status,
        thinking_spans=visible.thinking_spans,
        visible_answer_spans=visible.visible_answer_spans,
        excluded_thinking_chars=visible.excluded_thinking_chars,
        failure_reason=(failure_reason if parse_outcome == "hard_parse_error" else None),
    )
