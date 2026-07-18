from pathlib import Path

import pytest

from src.web_services import (
    build_collaboration_network,
    collect_project_metrics,
    format_author_names,
    load_json_file,
    runtime_file_status,
)


def test_load_json_file_reads_utf8_json(tmp_path: Path):
    path = tmp_path / "data.json"
    path.write_text('{"name": "科研数据", "count": 3}', encoding="utf-8")

    assert load_json_file(path) == {"name": "科研数据", "count": 3}


def test_load_json_file_returns_default_for_missing_file(tmp_path: Path):
    assert load_json_file(tmp_path / "missing.json", default={"ok": False}) == {
        "ok": False
    }


def test_collect_project_metrics_combines_existing_summaries(tmp_path: Path):
    processed = tmp_path / "data" / "processed"
    outputs = tmp_path / "outputs"
    processed.mkdir(parents=True)
    (outputs / "mongodb").mkdir(parents=True)
    (outputs / "neo4j").mkdir(parents=True)
    (outputs / "faiss").mkdir(parents=True)

    (processed / "cleaning_summary.json").write_text(
        '{"clean_record_count": 4916, "unique_author_count": 8404, "unique_school_count": 18}',
        encoding="utf-8",
    )
    (outputs / "mongodb" / "import_summary.json").write_text(
        '{"paper_count": 4916, "author_count": 8404}', encoding="utf-8"
    )
    (outputs / "neo4j" / "graph_import_summary.json").write_text(
        '{"node_counts": {"Keyword": 20480}, "relationship_counts": {"WROTE": 20453}}',
        encoding="utf-8",
    )
    (outputs / "faiss" / "index_summary.json").write_text(
        '{"paper_count": 4916, "vector_dimension": 256, "index_type": "IndexFlatIP"}',
        encoding="utf-8",
    )

    metrics = collect_project_metrics(tmp_path)

    assert metrics["paper_count"] == 4916
    assert metrics["author_count"] == 8404
    assert metrics["school_count"] == 18
    assert metrics["keyword_node_count"] == 20480
    assert metrics["wrote_relationship_count"] == 20453
    assert metrics["vector_dimension"] == 256
    assert metrics["index_type"] == "IndexFlatIP"


def test_format_author_names_handles_list_string_and_empty_values():
    assert format_author_names(["A", "B"]) == "A, B"
    assert format_author_names("A") == "A"
    assert format_author_names([]) == "Unknown"
    assert format_author_names(None) == "Unknown"


def test_build_collaboration_network_deduplicates_nodes_and_uses_weights():
    rows = [
        {"author": "Liu, Bo", "coauthor": "Xiao, Yanshan", "paper_count": 78},
        {"author": "Liu, Bo", "coauthor": "Hao, Zhifeng", "paper_count": 13},
        {"author": "Liu, Bo", "coauthor": "Xiao, Yanshan", "paper_count": 78},
    ]

    graph = build_collaboration_network(rows)

    assert graph["nodes"] == ["Liu, Bo", "Xiao, Yanshan", "Hao, Zhifeng"]
    assert graph["edges"] == [
        {"source": "Liu, Bo", "target": "Xiao, Yanshan", "weight": 78},
        {"source": "Liu, Bo", "target": "Hao, Zhifeng", "weight": 13},
    ]


def test_runtime_file_status_reports_missing_and_ready_files(tmp_path: Path):
    ready = tmp_path / "outputs" / "faiss" / "papers.index"
    ready.parent.mkdir(parents=True)
    ready.write_bytes(b"index")

    status = runtime_file_status(
        tmp_path,
        {
            "FAISS索引": "outputs/faiss/papers.index",
            "论文数据": "data/processed/papers_clean.json",
        },
    )

    assert status[0]["ready"] is True
    assert status[1]["ready"] is False
    assert status[1]["path"].endswith("papers_clean.json")
