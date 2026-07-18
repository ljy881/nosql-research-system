from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from typing import Iterable

CURRENT_DATA_YEAR = 2026

LIST_FIELDS = {
    "authors",
    "author_abbreviations",
    "author_keywords",
    "keywords_plus",
    "addresses",
    "institutions",
    "wos_categories",
    "research_areas",
    "references",
}

SCHOOL_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "School of Computer Science and Technology",
        (
            r"\bSch Comp Sci & Technol\b",
            r"\bSch Comp Sci\b",
            r"\bDept Comp Sci\b",
            r"\bFac Comp Sci\b",
            r"\bColl Comp\b",
            r"\bSch Comp\b",
            r"\bFac Comp\b",
            r"\bDept Comp\b",
        ),
    ),
    (
        "School of Automation",
        (
            r"\bSch Automation\b",
            r"\bSch Automat\b",
            r"\bColl Automat\b",
            r"\bFac Automat\b",
            r"\bDept Automat\b",
        ),
    ),
    (
        "School of Information Engineering",
        (
            r"\bSch Informat Engn\b",
            r"\bFac Informat Engn\b",
            r"\bDept Informat Engn\b",
            r"\bInformat Engn\b",
        ),
    ),
    (
        "School of Materials and Energy",
        (
            r"\bSch Mat & Energy\b",
            r"\bFac Mat & Energy\b",
            r"\bDept Mat & Energy\b",
        ),
    ),
    (
        "School of Electromechanical Engineering",
        (
            r"\bSch Electromech Engn\b",
            r"\bFac Electromech Engn\b",
            r"\bDept Electromech Engn\b",
            r"\bSch Mech & Elect Engn\b",
        ),
    ),
    (
        "School of Physics and Optoelectronic Engineering",
        (
            r"\bSch Phys & Optoelect Engn\b",
            r"\bDept Phys & Optoelect Engn\b",
            r"\bFac Phys & Optoelect Engn\b",
        ),
    ),
    (
        "School of Management",
        (
            r"\bSch Econ & Management\b",
            r"\bSch Management\b",
            r"\bFac Management\b",
            r"\bDept Management\b",
        ),
    ),
    (
        "School of Integrated Circuits",
        (
            r"\bSch Integrated Circuits\b",
            r"\bSch Integrated Circuit\b",
        ),
    ),
    (
        "School of Mathematics and Statistics",
        (
            r"\bSch Math & Stat\b",
            r"\bSch Appl Math\b",
            r"\bFac Appl Math\b",
            r"\bDept Appl Math\b",
        ),
    ),
    (
        "School of Chemical Engineering and Light Industry",
        (r"\bSch Chem Engn & Light Ind\b",),
    ),
    (
        "School of Art and Design",
        (
            r"\bSch Art & Design\b",
            r"\bDept Ind Design\b",
        ),
    ),
    (
        "School of Environmental Science and Engineering",
        (
            r"\bSch Environm Sci & Engn\b",
            r"\bFac Environm Sci & Engn\b",
        ),
    ),
    (
        "School of Civil and Transportation Engineering",
        (r"\bSch Civil & Transportat Engn\b",),
    ),
    (
        "School of Biomedical and Pharmaceutical Sciences",
        (r"\bSch Biomed & Pharmaceut Sci\b",),
    ),
    (
        "School of Architecture and Urban Planning",
        (r"\bSch Architecture & Urban Planning\b",),
    ),
    (
        "School of Economics",
        (
            r"\bSch Econ & Commerce\b",
            r"\bSch Econ\b",
        ),
    ),
    (
        "School of Advanced Manufacturing",
        (r"\bSch Adv Mfg\b",),
    ),
    (
        "Huali College",
        (r"\bHuali Coll\b",),
    ),
)


def normalize_space(value: object) -> str:
    return " ".join(str(value or "").split())


def unique_items(values: Iterable[object]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = normalize_space(value).strip(" ;")
        if not text:
            continue
        key = text.casefold()
        if key not in seen:
            seen.add(key)
            output.append(text)
    return output


def normalize_author_name(value: object) -> str:
    text = normalize_space(value).strip(" ;")
    if not text:
        return ""
    text = re.sub(r"\s*,\s*", ", ", text)
    text = re.sub(r"\s*-\s*", "-", text)
    return text


def normalize_doi(value: object) -> str:
    text = normalize_space(value).strip().lower()
    text = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi\s*:?)", "", text)
    return text.strip()


def normalize_institution(value: object) -> str:
    text = normalize_space(value).strip(" ;.,")
    key = text.casefold()
    aliases = {
        "guangdong univ technol": "Guangdong University of Technology",
        "guangdong univ technol gdut": "Guangdong University of Technology",
        "guangdong university of technology": "Guangdong University of Technology",
    }
    return aliases.get(key, text)


def extract_schools(addresses: Iterable[object]) -> list[str]:
    schools: list[str] = []
    seen: set[str] = set()
    for address in addresses:
        text = normalize_space(address)
        for school_name, patterns in SCHOOL_PATTERNS:
            if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns):
                if school_name.casefold() not in seen:
                    seen.add(school_name.casefold())
                    schools.append(school_name)
    return schools


def _merge_list_values(records: list[dict[str, object]], field: str) -> list[str]:
    values: list[object] = []
    for record in records:
        value = record.get(field, [])
        if isinstance(value, list):
            values.extend(value)
        elif value:
            values.append(value)
    return unique_items(values)


def _choose_richest_text(records: list[dict[str, object]], field: str) -> str:
    candidates = unique_items(record.get(field, "") for record in records)
    if not candidates:
        return ""
    return max(candidates, key=lambda value: (len(value), value))


def merge_duplicate_records_by_id(
    papers: Iterable[dict[str, object]],
) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    order: list[str] = []

    for index, paper in enumerate(papers):
        paper_id = normalize_space(paper.get("paper_id")) or f"MISSING:{index:08d}"
        if paper_id not in grouped:
            order.append(paper_id)
        grouped[paper_id].append(dict(paper))

    merged_records: list[dict[str, object]] = []
    scalar_fields = {
        key
        for records in grouped.values()
        for record in records
        for key in record
        if key not in LIST_FIELDS
    }

    for paper_id in order:
        records = grouped[paper_id]
        merged: dict[str, object] = {"paper_id": paper_id}

        for field in LIST_FIELDS:
            merged[field] = _merge_list_values(records, field)

        for field in scalar_fields - {"paper_id", "year", "citation_count", "doi"}:
            merged[field] = _choose_richest_text(records, field)

        years = [int(record.get("year", 0) or 0) for record in records]
        citations = [int(record.get("citation_count", 0) or 0) for record in records]
        merged["year"] = max(years, default=0)
        merged["citation_count"] = max(citations, default=0)
        merged["doi"] = normalize_doi(_choose_richest_text(records, "doi"))
        merged_records.append(merged)

    return merged_records


def clean_paper(paper: dict[str, object]) -> dict[str, object]:
    authors = unique_items(normalize_author_name(author) for author in paper.get("authors", []))
    institutions = unique_items(
        normalize_institution(item) for item in paper.get("institutions", [])
    )
    addresses = unique_items(paper.get("addresses", []))
    author_keywords = unique_items(paper.get("author_keywords", []))
    keywords_plus = unique_items(paper.get("keywords_plus", []))
    keywords = unique_items([*author_keywords, *keywords_plus])
    schools = extract_schools(addresses)

    title = normalize_space(paper.get("title"))
    abstract = normalize_space(paper.get("abstract"))
    journal = normalize_space(paper.get("journal"))
    year = int(paper.get("year", 0) or 0)
    citation_count = max(int(paper.get("citation_count", 0) or 0), 0)

    search_parts = [title, abstract, "; ".join(keywords)]
    search_text = " ".join(part for part in search_parts if part)

    return {
        "paper_id": normalize_space(paper.get("paper_id")),
        "title": title,
        "authors": authors,
        "author_abbreviations": unique_items(paper.get("author_abbreviations", [])),
        "journal": journal,
        "abstract": abstract,
        "author_keywords": author_keywords,
        "keywords_plus": keywords_plus,
        "keywords": keywords,
        "addresses": addresses,
        "institutions": institutions,
        "schools": schools,
        "primary_institution": institutions[0] if institutions else "Unknown",
        "primary_school": schools[0] if schools else "Unknown",
        "year": year,
        "citation_count": citation_count,
        "doi": normalize_doi(paper.get("doi")),
        "document_type": normalize_space(paper.get("document_type")),
        "language": normalize_space(paper.get("language")),
        "wos_categories": unique_items(paper.get("wos_categories", [])),
        "research_areas": unique_items(paper.get("research_areas", [])),
        "references": unique_items(paper.get("references", [])),
        "publisher": normalize_space(paper.get("publisher")),
        "publication_type": normalize_space(paper.get("publication_type")),
        "search_text": search_text,
    }


def clean_papers(papers: Iterable[dict[str, object]]) -> list[dict[str, object]]:
    merged = merge_duplicate_records_by_id(papers)
    cleaned = [clean_paper(paper) for paper in merged]
    return sorted(cleaned, key=lambda paper: (int(paper["year"]), str(paper["title"])))


def _author_id(author_name: str) -> str:
    digest = hashlib.sha1(author_name.casefold().encode("utf-8")).hexdigest()[:12]
    return f"AUTHOR:{digest}"


def build_author_profiles(
    papers: Iterable[dict[str, object]],
    current_year: int = CURRENT_DATA_YEAR,
) -> list[dict[str, object]]:
    profiles: dict[str, dict[str, object]] = {}

    for paper in papers:
        for author in paper.get("authors", []):
            author_name = normalize_author_name(author)
            if not author_name:
                continue
            key = author_name.casefold()
            if key not in profiles:
                profiles[key] = {
                    "author_id": _author_id(author_name),
                    "name": author_name,
                    "paper_ids": set(),
                    "years": [],
                    "citation_count": 0,
                    "keyword_counts": Counter(),
                    "institution_counts": Counter(),
                    "school_counts": Counter(),
                    "journal_counts": Counter(),
                }

            profile = profiles[key]
            profile["paper_ids"].add(str(paper.get("paper_id", "")))
            year = int(paper.get("year", 0) or 0)
            if year > 0:
                profile["years"].append(year)
            profile["citation_count"] += int(paper.get("citation_count", 0) or 0)
            profile["keyword_counts"].update(paper.get("keywords", []))
            profile["institution_counts"].update(paper.get("institutions", []))
            profile["school_counts"].update(paper.get("schools", []))
            journal = normalize_space(paper.get("journal"))
            if journal:
                profile["journal_counts"][journal] += 1

    output: list[dict[str, object]] = []
    for profile in profiles.values():
        years = profile.pop("years")
        paper_ids = sorted(profile.pop("paper_ids"))
        keyword_counts = profile.pop("keyword_counts")
        institution_counts = profile.pop("institution_counts")
        school_counts = profile.pop("school_counts")
        journal_counts = profile.pop("journal_counts")
        first_year = min(years) if years else 0
        last_year = max(years) if years else 0

        output.append(
            {
                **profile,
                "paper_ids": paper_ids,
                "paper_count": len(paper_ids),
                "first_publication_year": first_year,
                "last_publication_year": last_year,
                "research_age": current_year - first_year + 1 if first_year else 0,
                "institutions": [name for name, _ in institution_counts.most_common()],
                "schools": [name for name, _ in school_counts.most_common()],
                "top_keywords": [name for name, _ in keyword_counts.most_common(20)],
                "top_journals": [name for name, _ in journal_counts.most_common(10)],
            }
        )

    return sorted(output, key=lambda item: (-int(item["paper_count"]), str(item["name"])))


def build_cleaning_summary(
    raw_papers: list[dict[str, object]],
    clean_records: list[dict[str, object]],
    author_profiles: list[dict[str, object]],
) -> dict[str, object]:
    years = [int(paper["year"]) for paper in clean_records if int(paper["year"]) > 0]
    school_counts = Counter(
        school for paper in clean_records for school in paper.get("schools", [])
    )
    keyword_counts = Counter(
        keyword.casefold()
        for paper in clean_records
        for keyword in paper.get("author_keywords", [])
    )
    journal_counts = Counter(
        str(paper.get("journal", ""))
        for paper in clean_records
        if str(paper.get("journal", ""))
    )

    return {
        "raw_record_count": len(raw_papers),
        "clean_record_count": len(clean_records),
        "duplicate_records_removed": len(raw_papers) - len(clean_records),
        "unique_author_count": len(author_profiles),
        "unique_institution_count": len(
            {
                institution
                for paper in clean_records
                for institution in paper.get("institutions", [])
            }
        ),
        "unique_school_count": len(school_counts),
        "year_min": min(years) if years else None,
        "year_max": max(years) if years else None,
        "missing_title_count": sum(not paper.get("title") for paper in clean_records),
        "missing_author_count": sum(not paper.get("authors") for paper in clean_records),
        "missing_abstract_count": sum(not paper.get("abstract") for paper in clean_records),
        "missing_author_keywords_count": sum(
            not paper.get("author_keywords") for paper in clean_records
        ),
        "missing_doi_count": sum(not paper.get("doi") for paper in clean_records),
        "unidentified_school_count": sum(
            not paper.get("schools") for paper in clean_records
        ),
        "top_schools": school_counts.most_common(15),
        "top_author_keywords": keyword_counts.most_common(20),
        "top_journals": journal_counts.most_common(15),
        "top_authors": [
            [profile["name"], profile["paper_count"]]
            for profile in author_profiles[:15]
        ],
    }
