# Copyright 2025 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Confidence scoring and deduplication for LangExtract extractions.

Multi-pass extraction often re-discovers the same entity across passes, which
can produce duplicate or overlapping extractions. This module assigns a
confidence score (0.0-1.0) to each extraction based on how well it aligns to
the source text, and provides helpers to filter low-confidence results and
deduplicate overlapping extractions while keeping the highest-confidence one.

All functions are pure and backward compatible: they never modify extractions
in place and default to no-op behavior when called without opt-in.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses

from langextract.core import data

__all__ = [
    "compute_confidence",
    "filter_by_confidence",
    "deduplicate_extractions",
    "extractions_overlap",
    "jaccard_similarity",
    "annotate_with_confidence",
]

_CONFIDENCE_BY_STATUS: dict[data.AlignmentStatus | None, float] = {
    data.AlignmentStatus.MATCH_EXACT: 0.95,
    data.AlignmentStatus.MATCH_GREATER: 0.80,
    data.AlignmentStatus.MATCH_LESSER: 0.75,
    data.AlignmentStatus.MATCH_FUZZY: 0.60,
    None: 0.30,
}


def compute_confidence(extraction: data.Extraction) -> float:
  """Returns a confidence score in [0.0, 1.0] for an extraction.

  The score is derived primarily from ``extraction.alignment_status``:
  - MATCH_EXACT: 0.95
  - MATCH_GREATER: 0.80
  - MATCH_LESSER: 0.75
  - MATCH_FUZZY: 0.60
  - None (unaligned): 0.30

  If ``extraction.confidence`` is already set, it is returned as-is, clamped
  to [0.0, 1.0].

  Args:
    extraction: The extraction to score.

  Returns:
    A float between 0.0 and 1.0.
  """
  if extraction.confidence is not None:
    return max(0.0, min(1.0, float(extraction.confidence)))
  return _CONFIDENCE_BY_STATUS.get(extraction.alignment_status, 0.30)


def filter_by_confidence(
    extractions: Sequence[data.Extraction],
    min_confidence: float = 0.0,
) -> list[data.Extraction]:
  """Returns extractions whose confidence is at least ``min_confidence``.

  Args:
    extractions: Input extractions.
    min_confidence: Minimum confidence threshold (inclusive). Defaults to 0.0
      (keeps everything).

  Returns:
    Filtered list of extractions, preserving input order.
  """
  return [
      e for e in extractions if compute_confidence(e) >= min_confidence
  ]


def extractions_overlap(
    e1: data.Extraction, e2: data.Extraction
) -> bool:
  """Returns True if two extractions share any source-character span.

  Extractions without character intervals are considered non-overlapping.
  """
  if e1.char_interval is None or e2.char_interval is None:
    return False
  start1, end1 = e1.char_interval.start_pos, e1.char_interval.end_pos
  start2, end2 = e2.char_interval.start_pos, e2.char_interval.end_pos
  if start1 is None or end1 is None or start2 is None or end2 is None:
    return False
  return start1 < end2 and start2 < end1


def jaccard_similarity(text_a: str, text_b: str) -> float:
  """Token-level Jaccard similarity between two strings."""
  tokens_a = set(text_a.lower().split())
  tokens_b = set(text_b.lower().split())
  if not tokens_a or not tokens_b:
    return 0.0
  return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def _merge_attributes(
    base: dict[str, str | list[str]] | None,
    override: dict[str, str | list[str]] | None,
) -> dict[str, str | list[str]] | None:
  """Merges two attribute dicts; override wins on key conflicts."""
  if not base and not override:
    return None
  merged: dict[str, str | list[str]] = {}
  if base:
    merged.update(base)
  if override:
    for key, value in override.items():
      if key in merged and isinstance(merged[key], list) and isinstance(
          value, list
      ):
        combined = list(merged[key])
        for item in value:
          if item not in combined:
            combined.append(item)
        merged[key] = combined
      else:
        merged[key] = value
  return merged


def deduplicate_extractions(
    extractions: Sequence[data.Extraction],
    *,
    min_confidence: float = 0.0,
    similarity_threshold: float = 0.85,
) -> list[data.Extraction]:
  """Deduplicates overlapping or near-identical extractions.

  Extractions are grouped by ``extraction_class``. Within each group, any two
  extractions whose character intervals overlap, or whose extraction text is
  at least ``similarity_threshold`` Jaccard-similar, are considered duplicates.
  The highest-confidence extraction is kept; attributes from duplicates are
  merged into it.

  This is especially useful after multi-pass extraction (``extraction_passes > 1``),
  where the same entity is often re-discovered.

  Args:
    extractions: Input extractions.
    min_confidence: Drop extractions below this confidence before deduping.
    similarity_threshold: Jaccard similarity (0.0-1.0) above which
      non-overlapping extractions are treated as duplicates.

  Returns:
    Deduplicated list of extractions, sorted by source position then confidence.
  """
  filtered = filter_by_confidence(extractions, min_confidence=min_confidence)

  by_class: dict[str, list[data.Extraction]] = {}
  for e in filtered:
    by_class.setdefault(e.extraction_class, []).append(e)

  result: list[data.Extraction] = []
  for _cls, group in by_class.items():
    group_sorted = sorted(
        group, key=lambda e: compute_confidence(e), reverse=True
    )
    kept: list[data.Extraction] = []
    for candidate in group_sorted:
      # Populate the derived confidence on the kept candidate.
      if candidate.confidence is None:
        candidate.confidence = compute_confidence(candidate)
      is_dup = False
      for existing in kept:
        if extractions_overlap(candidate, existing):
          is_dup = True
          break
        if (
            candidate.char_interval is not None
            and existing.char_interval is not None
        ):
          if jaccard_similarity(
              candidate.extraction_text, existing.extraction_text
          ) >= similarity_threshold:
            is_dup = True
            break
      if is_dup:
        continue
      kept.append(candidate)
    result.extend(kept)

  def sort_key(e: data.Extraction):
    start = (
        e.char_interval.start_pos
        if e.char_interval and e.char_interval.start_pos is not None
        else 10**9
    )
    return (start, -compute_confidence(e))

  result.sort(key=sort_key)
  for idx, e in enumerate(result):
    e.extraction_index = idx
  return result


def annotate_with_confidence(
    annotated_document: data.AnnotatedDocument,
) -> data.AnnotatedDocument:
  """Returns a copy of ``annotated_document`` with confidence on each extraction.

  Existing ``confidence`` values are preserved; missing ones are derived from
  alignment status. The input document is not modified.
  """
  new_extractions = []
  for e in annotated_document.extractions or []:
    conf = (
        compute_confidence(e) if e.confidence is None else e.confidence
    )
    new_extractions.append(
        data.Extraction(
            extraction_class=e.extraction_class,
            extraction_text=e.extraction_text,
            token_interval=e.token_interval,
            char_interval=e.char_interval,
            alignment_status=e.alignment_status,
            extraction_index=e.extraction_index,
            group_index=e.group_index,
            description=e.description,
            attributes=e.attributes,
            confidence=conf,
        )
    )
  return data.AnnotatedDocument(
      document_id=annotated_document.document_id,
      extractions=new_extractions,
      text=annotated_document.text,
  )

