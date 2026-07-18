from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable


def _to_int(value: object, default: int = 0) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return default


def build_yearly_publications(
    papers: Iterable[dict[str, object]],
) -> list[dict[str, int]]:
    counts: Counter[int] = Counter()
    for paper in papers:
        year = _to_int(paper.get("year"))
        if year > 0:
            counts[year] += 1

    if not counts:
        return []

    return [
        {"year": year, "paper_count": counts.get(year, 0)}
        for year in range(min(counts), max(counts) + 1)
    ]


def build_yearly_citations(
    papers: Iterable[dict[str, object]],
) -> list[dict[str, int]]:
    counts: Counter[int] = Counter()
    valid_years: set[int] = set()

    for paper in papers:
        year = _to_int(paper.get("year"))
        if year <= 0:
            continue
        valid_years.add(year)
        counts[year] += max(_to_int(paper.get("citation_count")), 0)

    if not valid_years:
        return []

    return [
        {"year": year, "citation_count": counts.get(year, 0)}
        for year in range(min(valid_years), max(valid_years) + 1)
    ]


def build_top_counts(
    records: Iterable[dict[str, object]],
    field: str,
    top_n: int = 15,
    excluded_values: Iterable[str] = ("", "Unknown"),
) -> list[dict[str, object]]:
    counts: Counter[str] = Counter()
    display_names: dict[str, str] = {}
    excluded = {str(value).strip().casefold() for value in excluded_values}

    for record in records:
        raw_value = record.get(field, [])
        values = raw_value if isinstance(raw_value, list) else [raw_value]
        record_seen: set[str] = set()

        for value in values:
            text = " ".join(str(value or "").split()).strip(" ;")
            key = text.casefold()
            if not text or key in excluded or key in record_seen:
                continue
            record_seen.add(key)
            display_names.setdefault(key, text)
            counts[key] += 1

    ranked = sorted(counts.items(), key=lambda item: (-item[1], display_names[item[0]].casefold()))
    return [
        {"name": display_names[key], "count": count}
        for key, count in ranked[:top_n]
    ]


def build_top_scalar_counts(
    records: Iterable[dict[str, object]],
    field: str,
    top_n: int = 15,
    excluded_values: Iterable[str] = ("", "Unknown"),
) -> list[dict[str, object]]:
    normalized_records: list[dict[str, object]] = []
    for record in records:
        normalized_records.append({field: [record.get(field, "")]})
    return build_top_counts(
        normalized_records,
        field,
        top_n=top_n,
        excluded_values=excluded_values,
    )


def build_academic_age_productivity(
    authors: Iterable[dict[str, object]],
) -> list[dict[str, object]]:
    groups: tuple[tuple[str, int, int | None], ...] = (
        ("1-5", 1, 5),
        ("6-10", 6, 10),
        ("11-15", 11, 15),
        ("16-20", 16, 20),
        ("21+", 21, None),
    )
    paper_counts: dict[str, list[int]] = defaultdict(list)

    for author in authors:
        age = _to_int(author.get("research_age"))
        paper_count = max(_to_int(author.get("paper_count")), 0)
        if age <= 0:
            continue

        for label, minimum, maximum in groups:
            if age >= minimum and (maximum is None or age <= maximum):
                paper_counts[label].append(paper_count)
                break

    result: list[dict[str, object]] = []
    for label, _, _ in groups:
        values = paper_counts.get(label, [])
        average = round(sum(values) / len(values), 2) if values else 0.0
        result.append(
            {
                "age_group": label,
                "author_count": len(values),
                "average_paper_count": average,
            }
        )
    return result


def shorten_label(value: object, max_length: int = 44) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= max_length:
        return text
    return text[: max_length - 1].rstrip() + "…"
