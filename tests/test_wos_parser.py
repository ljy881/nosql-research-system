from pathlib import Path

from src.wos_parser import normalize_record, parse_wos_file


def test_parse_record_preserves_continuation_lines(tmp_path: Path) -> None:
    data_file = tmp_path / "one_record.txt"
    data_file.write_text(
        "\n".join(
            [
                "FN Clarivate Analytics Web of Science",
                "VR 1.0",
                "PT J",
                "AU Zhang, S",
                "   Li, M",
                "AF Zhang, San",
                "   Li, Ming",
                "TI A long paper title",
                "   continued on the next line",
                "PY 2024",
                "TC 7",
                "UT WOS:TEST001",
                "ER",
                "EF",
            ]
        ),
        encoding="utf-8",
    )

    records = parse_wos_file(data_file)

    assert len(records) == 1
    assert records[0]["AU"] == ["Zhang, S", "Li, M"]
    assert records[0]["TI"] == [
        "A long paper title",
        "continued on the next line",
    ]


def test_parse_concatenated_exports(tmp_path: Path) -> None:
    data_file = tmp_path / "two_batches.txt"
    data_file.write_text(
        "\n".join(
            [
                "FN Clarivate Analytics Web of Science",
                "VR 1.0",
                "PT J",
                "TI First paper",
                "UT WOS:ONE",
                "ER",
                "EF",
                "FN Clarivate Analytics Web of Science",
                "VR 1.0",
                "PT J",
                "TI Second paper",
                "UT WOS:TWO",
                "ER",
                "EF",
            ]
        ),
        encoding="utf-8",
    )

    records = parse_wos_file(data_file)

    assert [record["UT"][0] for record in records] == ["WOS:ONE", "WOS:TWO"]


def test_normalize_record_builds_project_document() -> None:
    raw_record = {
        "PT": ["J"],
        "AF": ["Zhang, San", "Li, Ming"],
        "TI": ["Knowledge graph", "for research analysis"],
        "SO": ["TEST JOURNAL"],
        "DE": ["Knowledge graph; Data mining"],
        "C3": ["University A; University B"],
        "PY": ["2024"],
        "TC": ["12"],
        "UT": ["WOS:TEST002"],
    }

    paper = normalize_record(raw_record)

    assert paper["paper_id"] == "WOS:TEST002"
    assert paper["title"] == "Knowledge graph for research analysis"
    assert paper["authors"] == ["Zhang, San", "Li, Ming"]
    assert paper["author_keywords"] == ["Knowledge graph", "Data mining"]
    assert paper["institutions"] == ["University A", "University B"]
    assert paper["year"] == 2024
    assert paper["citation_count"] == 12
