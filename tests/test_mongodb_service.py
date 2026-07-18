from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.mongodb_service import (
    AUTHOR_INDEXES,
    PAPER_INDEXES,
    build_top_journal_pipeline,
    build_yearly_publication_pipeline,
    chunked,
    replace_collection,
    validate_unique_key,
)


class FakeCollection:
    def __init__(self) -> None:
        self.documents: list[dict[str, object]] = []

    def delete_many(self, query: dict[str, object]) -> SimpleNamespace:
        deleted = len(self.documents)
        self.documents.clear()
        return SimpleNamespace(deleted_count=deleted)

    def insert_many(
        self,
        documents: list[dict[str, object]],
        ordered: bool = True,
    ) -> SimpleNamespace:
        self.documents.extend(documents)
        return SimpleNamespace(inserted_ids=list(range(len(documents))))


def test_chunked_splits_records_without_losing_order() -> None:
    records = [{"paper_id": f"P{index}"} for index in range(5)]

    batches = list(chunked(records, 2))

    assert [[item["paper_id"] for item in batch] for batch in batches] == [
        ["P0", "P1"],
        ["P2", "P3"],
        ["P4"],
    ]


def test_validate_unique_key_rejects_duplicates() -> None:
    records = [{"paper_id": "P1"}, {"paper_id": "P1"}]

    with pytest.raises(ValueError, match="重复唯一键"):
        validate_unique_key(records, "paper_id")


def test_replace_collection_replaces_old_documents_in_batches() -> None:
    collection = FakeCollection()
    collection.documents = [{"paper_id": "OLD"}]
    records = [{"paper_id": f"P{index}"} for index in range(5)]

    inserted = replace_collection(
        collection,
        records,
        unique_key="paper_id",
        batch_size=2,
    )

    assert inserted == 5
    assert collection.documents == records


def test_index_definitions_include_unique_and_text_indexes() -> None:
    paper_names = {spec["name"] for spec in PAPER_INDEXES}
    author_names = {spec["name"] for spec in AUTHOR_INDEXES}

    assert "ux_paper_id" in paper_names
    assert "text_paper_content" in paper_names
    assert "ux_author_id" in author_names
    assert any(spec.get("unique") is True for spec in PAPER_INDEXES)


def test_aggregation_pipelines_have_expected_output_fields() -> None:
    yearly = build_yearly_publication_pipeline()
    journals = build_top_journal_pipeline(5)

    assert yearly[-1]["$project"] == {
        "_id": 0,
        "year": "$_id",
        "paper_count": 1,
    }
    assert journals[-2] == {"$limit": 5}
    assert journals[-1]["$project"]["journal"] == "$_id"
