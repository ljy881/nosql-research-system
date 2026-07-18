from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from pymongo import ASCENDING, DESCENDING, TEXT
from pymongo.collection import Collection
from pymongo.database import Database


@dataclass(frozen=True)
class MongoSettings:
    uri: str = "mongodb://127.0.0.1:27017"
    database_name: str = "nosql_research"
    papers_collection: str = "papers"
    authors_collection: str = "authors"
    metadata_collection: str = "import_metadata"
    batch_size: int = 1000


PAPER_INDEXES: tuple[dict[str, Any], ...] = (
    {
        "keys": [("paper_id", ASCENDING)],
        "name": "ux_paper_id",
        "unique": True,
    },
    {
        "keys": [("title", TEXT), ("abstract", TEXT), ("keywords", TEXT)],
        "name": "text_paper_content",
        "weights": {"title": 10, "keywords": 5, "abstract": 1},
        "default_language": "english",
        "language_override": "_text_language",
    },
    {
        "keys": [("year", DESCENDING)],
        "name": "ix_year_desc",
    },
    {
        "keys": [("authors", ASCENDING)],
        "name": "ix_authors",
    },
    {
        "keys": [("keywords", ASCENDING)],
        "name": "ix_keywords",
    },
    {
        "keys": [("schools", ASCENDING)],
        "name": "ix_schools",
    },
    {
        "keys": [("citation_count", DESCENDING)],
        "name": "ix_citation_count_desc",
    },
    {
        "keys": [("journal", ASCENDING)],
        "name": "ix_journal",
    },
    {
        "keys": [("doi", ASCENDING)],
        "name": "ix_doi_sparse",
        "sparse": True,
    },
)

AUTHOR_INDEXES: tuple[dict[str, Any], ...] = (
    {
        "keys": [("author_id", ASCENDING)],
        "name": "ux_author_id",
        "unique": True,
    },
    {
        "keys": [("name", ASCENDING)],
        "name": "ix_author_name",
    },
    {
        "keys": [("paper_count", DESCENDING)],
        "name": "ix_author_paper_count_desc",
    },
    {
        "keys": [("citation_count", DESCENDING)],
        "name": "ix_author_citation_count_desc",
    },
    {
        "keys": [("schools", ASCENDING)],
        "name": "ix_author_schools",
    },
    {
        "keys": [("top_keywords", ASCENDING)],
        "name": "ix_author_top_keywords",
    },
)


def chunked(records: Sequence[dict[str, Any]], batch_size: int) -> Iterator[list[dict[str, Any]]]:
    if batch_size <= 0:
        raise ValueError("batch_size必须大于0。")
    for start in range(0, len(records), batch_size):
        yield list(records[start : start + batch_size])


def validate_unique_key(records: Iterable[dict[str, Any]], key: str) -> None:
    seen: set[str] = set()
    for position, record in enumerate(records, start=1):
        value = str(record.get(key, "")).strip()
        if not value:
            raise ValueError(f"第{position}条记录缺少唯一键：{key}")
        if value in seen:
            raise ValueError(f"检测到重复唯一键：{key}={value}")
        seen.add(value)


def replace_collection(
    collection: Collection[dict[str, Any]],
    records: Sequence[dict[str, Any]],
    *,
    unique_key: str,
    batch_size: int = 1000,
) -> int:
    validate_unique_key(records, unique_key)
    collection.delete_many({})

    inserted_count = 0
    for batch in chunked(records, batch_size):
        if not batch:
            continue
        result = collection.insert_many(batch, ordered=True)
        inserted_count += len(result.inserted_ids)

    if inserted_count != len(records):
        raise RuntimeError(
            f"写入数量异常：预期{len(records)}条，实际写入{inserted_count}条。"
        )
    return inserted_count


def create_indexes(
    collection: Collection[dict[str, Any]],
    index_specs: Iterable[dict[str, Any]],
) -> list[str]:
    created: list[str] = []
    for spec in index_specs:
        options = {key: value for key, value in spec.items() if key != "keys"}
        created.append(collection.create_index(spec["keys"], **options))
    return created


def import_research_data(
    database: Database[dict[str, Any]],
    papers: Sequence[dict[str, Any]],
    authors: Sequence[dict[str, Any]],
    *,
    settings: MongoSettings | None = None,
) -> dict[str, Any]:
    settings = settings or MongoSettings()
    papers_collection = database[settings.papers_collection]
    authors_collection = database[settings.authors_collection]
    metadata_collection = database[settings.metadata_collection]

    paper_count = replace_collection(
        papers_collection,
        papers,
        unique_key="paper_id",
        batch_size=settings.batch_size,
    )
    author_count = replace_collection(
        authors_collection,
        authors,
        unique_key="author_id",
        batch_size=settings.batch_size,
    )

    paper_indexes = create_indexes(papers_collection, PAPER_INDEXES)
    author_indexes = create_indexes(authors_collection, AUTHOR_INDEXES)

    metadata_collection.delete_many({})
    metadata_document = {
        "_id": "latest_import",
        "database": settings.database_name,
        "paper_count": paper_count,
        "author_count": author_count,
        "paper_index_count": len(paper_indexes),
        "author_index_count": len(author_indexes),
        "paper_indexes": paper_indexes,
        "author_indexes": author_indexes,
        "imported_at_utc": datetime.now(timezone.utc),
    }
    metadata_collection.insert_one(metadata_document)

    return {
        "paper_count": paper_count,
        "author_count": author_count,
        "paper_indexes": paper_indexes,
        "author_indexes": author_indexes,
    }


def database_status(
    database: Database[dict[str, Any]],
    settings: MongoSettings | None = None,
) -> dict[str, Any]:
    settings = settings or MongoSettings()
    papers_collection = database[settings.papers_collection]
    authors_collection = database[settings.authors_collection]
    return {
        "database": settings.database_name,
        "paper_count": papers_collection.count_documents({}),
        "author_count": authors_collection.count_documents({}),
        "paper_indexes": sorted(papers_collection.index_information().keys()),
        "author_indexes": sorted(authors_collection.index_information().keys()),
    }


def build_yearly_publication_pipeline() -> list[dict[str, Any]]:
    return [
        {"$match": {"year": {"$gt": 0}}},
        {"$group": {"_id": "$year", "paper_count": {"$sum": 1}}},
        {"$sort": {"_id": 1}},
        {"$project": {"_id": 0, "year": "$_id", "paper_count": 1}},
    ]


def build_top_journal_pipeline(limit: int = 10) -> list[dict[str, Any]]:
    if limit <= 0:
        raise ValueError("limit必须大于0。")
    return [
        {"$match": {"journal": {"$nin": ["", None]}}},
        {"$group": {"_id": "$journal", "paper_count": {"$sum": 1}}},
        {"$sort": {"paper_count": -1, "_id": 1}},
        {"$limit": limit},
        {"$project": {"_id": 0, "journal": "$_id", "paper_count": 1}},
    ]
