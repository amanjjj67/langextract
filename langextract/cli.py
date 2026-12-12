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

"""Command-line interface for LangExtract.

Example usage:

    # Extract from a file, print JSON to stdout
    langextract extract --input notes.txt --prompt "List medications and dosages"

    # Extract from stdin, save results to JSON
    cat notes.txt | langextract extract --prompt "List medications" \
        --output results.json

    # Extract to CSV with confidence filtering
    langextract extract --input report.txt --prompt "Find entities" \
        --format csv --min-confidence 0.7 --output results.csv

Requires a LangExtract-compatible model (default: Gemini). Set the
appropriate API key environment variable for your provider (e.g.
GOOGLE_API_KEY for Gemini).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from typing import Iterable

from langextract import extraction as extraction_lib
from langextract.core import data


def _read_input(input_path: str | None) -> str:
  """Reads text from a file path or stdin ('-')."""
  if input_path is None or input_path == "-":
    return sys.stdin.read()
  with open(input_path, "r", encoding="utf-8") as fh:
    return fh.read()


def extractions_to_json(
    documents: Iterable[data.AnnotatedDocument],
) -> str:
  """Serializes annotated documents to a JSON string."""
  out = []
  for doc in documents:
    doc_out = {
        "document_id": doc.document_id,
        "text": doc.text,
        "extractions": [],
    }
    for e in doc.extractions or []:
      e_out = {
          "extraction_class": e.extraction_class,
          "extraction_text": e.extraction_text,
          "char_interval": (
              {
                  "start_pos": e.char_interval.start_pos,
                  "end_pos": e.char_interval.end_pos,
              }
              if e.char_interval is not None
              else None
          ),
          "alignment_status": (
              e.alignment_status.value if e.alignment_status else None
          ),
          "confidence": e.confidence,
          "extraction_index": e.extraction_index,
          "group_index": e.group_index,
          "description": e.description,
          "attributes": e.attributes,
      }
      doc_out["extractions"].append(e_out)
    out.append(doc_out)
  return json.dumps(out, indent=2, ensure_ascii=False)


def extractions_to_csv(
    documents: Iterable[data.AnnotatedDocument],
) -> str:
  """Serializes annotated documents to a CSV string (one row per extraction)."""
  buffer = io.StringIO()
  writer = csv.DictWriter(
      buffer,
      fieldnames=[
          "document_id",
          "extraction_index",
          "extraction_class",
          "extraction_text",
          "start_pos",
          "end_pos",
          "alignment_status",
          "confidence",
          "description",
          "attributes",
      ],
  )
  writer.writeheader()
  for doc in documents:
    for e in doc.extractions or []:
      start = end = ""
      if e.char_interval is not None:
        start = e.char_interval.start_pos if e.char_interval.start_pos else ""
        end = e.char_interval.end_pos if e.char_interval.end_pos else ""
      writer.writerow({
          "document_id": doc.document_id,
          "extraction_index": e.extraction_index,
          "extraction_class": e.extraction_class,
          "extraction_text": e.extraction_text,
          "start_pos": start,
          "end_pos": end,
          "alignment_status": (
              e.alignment_status.value if e.alignment_status else ""
          ),
          "confidence": (
              f"{e.confidence:.3f}" if e.confidence is not None else ""
          ),
          "description": e.description or "",
          "attributes": json.dumps(e.attributes, ensure_ascii=False)
          if e.attributes
          else "",
      })
  return buffer.getvalue()


def _build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      prog="langextract",
      description="Extract structured information from unstructured text using LLMs.",
  )
  sub = parser.add_subparsers(dest="command", required=True)

  extract_p = sub.add_parser("extract", help="Run extraction on text.")
  extract_p.add_argument(
      "--input", "-i", default=None,
      help="Input text file. Use '-' or omit to read from stdin.",
  )
  extract_p.add_argument(
      "--prompt", "-p", required=True,
      help="Extraction prompt description (instructions for the model).",
  )
  extract_p.add_argument(
      "--model-id", default="gemini-3.5-flash",
      help="Model ID to use (default: gemini-3.5-flash).",
  )
  extract_p.add_argument(
      "--api-key", default=None,
      help="API key (or set the provider env var, e.g. GOOGLE_API_KEY).",
  )
  extract_p.add_argument(
      "--output", "-o", default=None,
      help="Output file. Use '-' or omit to write to stdout.",
  )
  extract_p.add_argument(
      "--format", choices=["json", "csv"], default="json",
      help="Output format (default: json).",
  )
  extract_p.add_argument(
      "--min-confidence", type=float, default=0.0,
      help="Drop extractions below this confidence (0.0-1.0).",
  )
  extract_p.add_argument(
      "--no-deduplicate", action="store_true",
      help="Disable smart deduplication of overlapping extractions.",
  )
  extract_p.add_argument(
      "--no-confidence", action="store_true",
      help="Disable confidence scoring.",
  )
  extract_p.add_argument(
      "--max-char-buffer", type=int, default=1000,
      help="Max characters per chunk (default: 1000).",
  )
  extract_p.add_argument(
      "--extraction-passes", type=int, default=1,
      help="Number of sequential extraction passes (default: 1).",
  )
  return parser


def main(argv: list[str] | None = None) -> int:
  parser = _build_parser()
  args = parser.parse_args(argv)

  if args.command != "extract":
    parser.error("Unknown command")

  try:
    text = _read_input(args.input)
  except OSError as e:
    print(f"Error reading input: {e}", file=sys.stderr)
    return 1

  try:
    results = extraction_lib.extract(
        text_or_documents=text,
        prompt_description=args.prompt,
        model_id=args.model_id,
        api_key=args.api_key,
        max_char_buffer=args.max_char_buffer,
        extraction_passes=args.extraction_passes,
        compute_confidence=not args.no_confidence,
        min_confidence=args.min_confidence,
        deduplicate=not args.no_deduplicate,
        show_progress=False,
    )
  except Exception as e:  # noqa: BLE001 - surface provider errors clearly
    print(f"Error during extraction: {e}", file=sys.stderr)
    return 1

  if isinstance(results, list):
    documents = results
  else:
    documents = [results]

  if args.format == "json":
    payload = extractions_to_json(documents)
  else:
    payload = extractions_to_csv(documents)

  if args.output is None or args.output == "-":
    sys.stdout.write(payload)
    if not payload.endswith("\n"):
      sys.stdout.write("\n")
  else:
    with open(args.output, "w", encoding="utf-8") as fh:
      fh.write(payload)
      if not payload.endswith("\n"):
        fh.write("\n")
  return 0


if __name__ == "__main__":
  sys.exit(main())

