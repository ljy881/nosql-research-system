from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Iterable

TAG_PATTERN = re.compile(r"^([A-Z][A-Z0-9])(?:\s(.*))?$")


def _clean_text(value: str) -> str:
    return " ".join(value.split())


def _join_field(record: dict[str, list[str]], tag: str) -> str:
    return _clean_text(" ".join(record.get(tag, [])))


def _clean_items(values: Iterable[str]) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for value in values:
        item = _clean_text(value).strip(" ;")
        if not item:
            continue
        key = item.casefold()
        if key not in seen:
            seen.add(key)
            cleaned.append(item)
    return cleaned


def _split_semicolon_field(record: dict[str, list[str]], tag: str) -> list[str]:
    combined = _join_field(record, tag)
    return _clean_items(combined.split(";")) if combined else []


def _to_int(value: str, default: int = 0) -> int:
    try:
        return int(value.strip())
    except (TypeError, ValueError):
        return default


def parse_wos_file(file_path: str | Path) -> list[dict[str, list[str]]]:
    """Parse a Web of Science plain-text export into raw tagged records.

    Every field is represented as a list so that continuation lines and
    repeated tags remain distinguishable. Header fields such as FN/VR and
    batch terminators such as EF are ignored.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Web of Science data file not found: {path}")

    records: list[dict[str, list[str]]] = []
    current_record: dict[str, list[str]] | None = None
    current_tag: str | None = None

    with path.open("r", encoding="utf-8-sig", errors="replace") as source:
        for line_number, raw_line in enumerate(source, start=1):
            line = raw_line.rstrip("\r\n")

            if not line:
                continue

            if line == "ER":
                if current_record:
                    records.append(current_record)
                current_record = None
                current_tag = None
                continue

            if line == "EF":
                current_record = None
                current_tag = None
                continue

            if line.startswith("   "):
                if current_record is not None and current_tag is not None:
                    current_record[current_tag].append(line[3:].strip())
                continue

            match = TAG_PATTERN.match(line)
            if not match:
                # Ignore non-record metadata rather than corrupting the
                # preceding field. Real WOS field tags are two characters.
                continue

            tag, value = match.group(1), (match.group(2) or "").strip()

            if tag in {"FN", "VR"} and current_record is None:
                continue

            if tag == "PT":
                # A new PT starts a record. This also recovers gracefully
                # from an export that omitted the preceding ER marker.
                if current_record:
                    records.append(current_record)
                current_record = {}

            if current_record is None:
                continue

            current_record.setdefault(tag, []).append(value)
            current_tag = tag

    if current_record:
        records.append(current_record)

    return records


def normalize_record(record: dict[str, list[str]]) -> dict[str, object]:
    """Convert one raw WOS tagged record into a project-friendly document."""
    title = _join_field(record, "TI")
    doi = _join_field(record, "DI")
    wos_id = _join_field(record, "UT")

    fallback_source = doi or title or repr(sorted(record.items()))
    fallback_id = hashlib.sha1(fallback_source.encode("utf-8")).hexdigest()[:16]
    paper_id = wos_id or f"LOCAL:{fallback_id}"

    return {
        "paper_id": paper_id,
        "title": title,
        "authors": _clean_items(record.get("AF", [])),
        "author_abbreviations": _clean_items(record.get("AU", [])),
        "journal": _join_field(record, "SO"),
        "abstract": _join_field(record, "AB"),
        "author_keywords": _split_semicolon_field(record, "DE"),
        "keywords_plus": _split_semicolon_field(record, "ID"),
        "addresses": _clean_items(record.get("C1", [])),
        "institutions": _split_semicolon_field(record, "C3"),
        "year": _to_int(_join_field(record, "PY")),
        "citation_count": _to_int(_join_field(record, "TC")),
        "doi": doi,
        "document_type": _join_field(record, "DT"),
        "language": _join_field(record, "LA"),
        "wos_categories": _split_semicolon_field(record, "WC"),
        "research_areas": _split_semicolon_field(record, "SC"),
        "references": _clean_items(record.get("CR", [])),
        "publisher": _join_field(record, "PU"),
        "publication_type": _join_field(record, "PT"),
    }


def load_normalized_papers(file_path: str | Path) -> list[dict[str, object]]:
    """Parse and normalize all records in a WOS text export."""
    return [normalize_record(record) for record in parse_wos_file(file_path)]
