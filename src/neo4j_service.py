from __future__ import annotations

from collections import defaultdict
from hashlib import sha1
from itertools import combinations
from typing import Any, Iterable, Iterator, Sequence


CONSTRAINT_STATEMENTS = [
    "CREATE CONSTRAINT author_id_unique IF NOT EXISTS FOR (n:Author) REQUIRE n.author_id IS UNIQUE",
    "CREATE CONSTRAINT paper_id_unique IF NOT EXISTS FOR (n:Paper) REQUIRE n.paper_id IS UNIQUE",
    "CREATE CONSTRAINT institution_name_unique IF NOT EXISTS FOR (n:Institution) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT school_name_unique IF NOT EXISTS FOR (n:School) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT keyword_name_unique IF NOT EXISTS FOR (n:Keyword) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT journal_name_unique IF NOT EXISTS FOR (n:Journal) REQUIRE n.name IS UNIQUE",
]

INDEX_STATEMENTS = [
    "CREATE INDEX author_name_index IF NOT EXISTS FOR (n:Author) ON (n.name)",
    "CREATE INDEX author_paper_count_index IF NOT EXISTS FOR (n:Author) ON (n.paper_count)",
    "CREATE INDEX paper_year_index IF NOT EXISTS FOR (n:Paper) ON (n.year)",
    "CREATE INDEX paper_citation_index IF NOT EXISTS FOR (n:Paper) ON (n.citation_count)",
    "CREATE FULLTEXT INDEX paper_content_fulltext IF NOT EXISTS FOR (n:Paper) ON EACH [n.title, n.abstract]",
]


def chunked(items: Sequence[dict[str, Any]], size: int) -> Iterator[list[dict[str, Any]]]:
    if size <= 0:
        raise ValueError("size must be greater than 0")
    for start in range(0, len(items), size):
        yield list(items[start:start + size])


def normalize_name(value: Any) -> str:
    return " ".join(str(value or "").strip().split())


def stable_author_id(name: str) -> str:
    digest = sha1(name.casefold().encode("utf-8")).hexdigest()[:12]
    return f"AUTHOR:{digest}"


def unique_texts(values: Iterable[Any]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values or []:
        text = normalize_name(value)
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return result


def prepare_graph_data(papers: list[dict[str, Any]], authors: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    author_nodes: list[dict[str, Any]] = []
    author_id_by_name: dict[str, str] = {}

    for raw in authors:
        name = normalize_name(raw.get("name"))
        if not name:
            continue
        author_id = normalize_name(raw.get("author_id")) or stable_author_id(name)
        author_id_by_name[name.casefold()] = author_id
        author_nodes.append({
            "author_id": author_id,
            "name": name,
            "paper_count": int(raw.get("paper_count") or 0),
            "citation_count": int(raw.get("citation_count") or 0),
            "first_publication_year": raw.get("first_publication_year"),
            "last_publication_year": raw.get("last_publication_year"),
            "research_age": int(raw.get("research_age") or 0),
            "institutions": unique_texts(raw.get("institutions") or []),
            "schools": unique_texts(raw.get("schools") or []),
            "top_keywords": unique_texts(raw.get("top_keywords") or []),
            "top_journals": unique_texts(raw.get("top_journals") or []),
        })

    paper_nodes: list[dict[str, Any]] = []
    institutions: set[str] = set()
    schools: set[str] = set()
    keywords: set[str] = set()
    journals: set[str] = set()
    wrote: list[dict[str, Any]] = []
    affiliated_with: list[dict[str, Any]] = []
    belongs_to: list[dict[str, Any]] = []
    has_keyword: list[dict[str, Any]] = []
    published_in: list[dict[str, Any]] = []
    missing_authors: dict[str, dict[str, Any]] = {}
    collaborations: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {"paper_count": 0, "first_year": None, "last_year": None}
    )

    for author in author_nodes:
        for institution in author["institutions"]:
            institutions.add(institution)
            affiliated_with.append({"author_id": author["author_id"], "institution": institution})
        for school in author["schools"]:
            schools.add(school)
            belongs_to.append({"author_id": author["author_id"], "school": school})

    for raw in papers:
        paper_id = normalize_name(raw.get("paper_id"))
        title = normalize_name(raw.get("title"))
        if not paper_id or not title:
            continue
        year = raw.get("year")
        year = int(year) if str(year).isdigit() else None
        citation_count = int(raw.get("citation_count") or 0)
        journal = normalize_name(raw.get("journal"))
        paper_keywords = unique_texts(raw.get("keywords") or raw.get("author_keywords") or [])
        paper_authors = unique_texts(raw.get("authors") or [])

        paper_nodes.append({
            "paper_id": paper_id,
            "title": title,
            "year": year,
            "citation_count": citation_count,
            "doi": normalize_name(raw.get("doi")),
            "document_type": normalize_name(raw.get("document_type")),
            "language": normalize_name(raw.get("language")),
            "abstract": str(raw.get("abstract") or "").strip(),
        })

        if journal:
            journals.add(journal)
            published_in.append({"paper_id": paper_id, "journal": journal})
        for keyword in paper_keywords:
            keywords.add(keyword)
            has_keyword.append({"paper_id": paper_id, "keyword": keyword})

        author_ids: list[str] = []
        for order, name in enumerate(paper_authors, start=1):
            key = name.casefold()
            author_id = author_id_by_name.get(key)
            if author_id is None:
                author_id = stable_author_id(name)
                author_id_by_name[key] = author_id
                missing_authors[author_id] = {
                    "author_id": author_id,
                    "name": name,
                    "paper_count": 0,
                    "citation_count": 0,
                    "first_publication_year": year,
                    "last_publication_year": year,
                    "research_age": 1 if year else 0,
                    "institutions": [],
                    "schools": [],
                    "top_keywords": [],
                    "top_journals": [],
                }
            author_ids.append(author_id)
            wrote.append({"author_id": author_id, "paper_id": paper_id, "author_order": order})

        for left, right in combinations(sorted(set(author_ids)), 2):
            item = collaborations[(left, right)]
            item["paper_count"] += 1
            if year is not None:
                item["first_year"] = year if item["first_year"] is None else min(item["first_year"], year)
                item["last_year"] = year if item["last_year"] is None else max(item["last_year"], year)

    if missing_authors:
        author_nodes.extend(missing_authors.values())

    cooperated_with = [
        {
            "author_id_1": left,
            "author_id_2": right,
            "paper_count": values["paper_count"],
            "first_year": values["first_year"],
            "last_year": values["last_year"],
        }
        for (left, right), values in collaborations.items()
    ]

    return {
        "authors": author_nodes,
        "papers": paper_nodes,
        "institutions": [{"name": x} for x in sorted(institutions)],
        "schools": [{"name": x} for x in sorted(schools)],
        "keywords": [{"name": x} for x in sorted(keywords, key=str.casefold)],
        "journals": [{"name": x} for x in sorted(journals, key=str.casefold)],
        "wrote": wrote,
        "affiliated_with": affiliated_with,
        "belongs_to": belongs_to,
        "has_keyword": has_keyword,
        "published_in": published_in,
        "cooperated_with": cooperated_with,
    }


NODE_QUERIES = {
    "authors": """
        UNWIND $rows AS row
        MERGE (n:Author {author_id: row.author_id})
        SET n.name = row.name, n.paper_count = row.paper_count,
            n.citation_count = row.citation_count,
            n.first_publication_year = row.first_publication_year,
            n.last_publication_year = row.last_publication_year,
            n.research_age = row.research_age,
            n.institutions = row.institutions, n.schools = row.schools,
            n.top_keywords = row.top_keywords, n.top_journals = row.top_journals
    """,
    "papers": """
        UNWIND $rows AS row
        MERGE (n:Paper {paper_id: row.paper_id})
        SET n.title = row.title, n.year = row.year,
            n.citation_count = row.citation_count, n.doi = row.doi,
            n.document_type = row.document_type, n.language = row.language,
            n.abstract = row.abstract
    """,
    "institutions": "UNWIND $rows AS row MERGE (:Institution {name: row.name})",
    "schools": "UNWIND $rows AS row MERGE (:School {name: row.name})",
    "keywords": "UNWIND $rows AS row MERGE (:Keyword {name: row.name})",
    "journals": "UNWIND $rows AS row MERGE (:Journal {name: row.name})",
}

RELATIONSHIP_QUERIES = {
    "wrote": """
        UNWIND $rows AS row
        MATCH (a:Author {author_id: row.author_id})
        MATCH (p:Paper {paper_id: row.paper_id})
        MERGE (a)-[r:WROTE]->(p)
        SET r.author_order = row.author_order
    """,
    "affiliated_with": """
        UNWIND $rows AS row
        MATCH (a:Author {author_id: row.author_id})
        MATCH (i:Institution {name: row.institution})
        MERGE (a)-[:AFFILIATED_WITH]->(i)
    """,
    "belongs_to": """
        UNWIND $rows AS row
        MATCH (a:Author {author_id: row.author_id})
        MATCH (s:School {name: row.school})
        MERGE (a)-[:BELONGS_TO]->(s)
    """,
    "has_keyword": """
        UNWIND $rows AS row
        MATCH (p:Paper {paper_id: row.paper_id})
        MATCH (k:Keyword {name: row.keyword})
        MERGE (p)-[:HAS_KEYWORD]->(k)
    """,
    "published_in": """
        UNWIND $rows AS row
        MATCH (p:Paper {paper_id: row.paper_id})
        MATCH (j:Journal {name: row.journal})
        MERGE (p)-[:PUBLISHED_IN]->(j)
    """,
    "cooperated_with": """
        UNWIND $rows AS row
        MATCH (a:Author {author_id: row.author_id_1})
        MATCH (b:Author {author_id: row.author_id_2})
        MERGE (a)-[r:COOPERATED_WITH]->(b)
        SET r.paper_count = row.paper_count,
            r.first_year = row.first_year,
            r.last_year = row.last_year
    """,
}


def _run_batched(session: Any, query: str, rows: list[dict[str, Any]], batch_size: int) -> None:
    for batch in chunked(rows, batch_size):
        session.run(query, rows=batch).consume()


def import_graph_data(driver: Any, database: str, graph_data: dict[str, list[dict[str, Any]]], *, batch_size: int = 500, reset: bool = True) -> dict[str, Any]:
    with driver.session(database=database) as session:
        if reset:
            session.run("MATCH (n) DETACH DELETE n").consume()
        for statement in CONSTRAINT_STATEMENTS:
            session.run(statement).consume()
        for statement in INDEX_STATEMENTS:
            session.run(statement).consume()
        for key in ("authors", "papers", "institutions", "schools", "keywords", "journals"):
            _run_batched(session, NODE_QUERIES[key], graph_data[key], batch_size)
        for key in ("wrote", "affiliated_with", "belongs_to", "has_keyword", "published_in", "cooperated_with"):
            _run_batched(session, RELATIONSHIP_QUERIES[key], graph_data[key], batch_size)

        node_counts = {r["label"]: r["count"] for r in session.run(
            "MATCH (n) UNWIND labels(n) AS label RETURN label, count(*) AS count ORDER BY label"
        )}
        relationship_counts = {r["type"]: r["count"] for r in session.run(
            "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS count ORDER BY type"
        )}
    return {
        "node_counts": node_counts,
        "relationship_counts": relationship_counts,
        "prepared_counts": {k: len(v) for k, v in graph_data.items()},
    }
