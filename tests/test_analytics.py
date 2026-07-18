from src.analytics import (
    build_academic_age_productivity,
    build_top_counts,
    build_yearly_citations,
    build_yearly_publications,
    shorten_label,
)


def test_yearly_publications_ignore_invalid_years_and_fill_gaps() -> None:
    papers = [
        {"year": 2020},
        {"year": 2020},
        {"year": 2022},
        {"year": 0},
        {"year": ""},
    ]

    assert build_yearly_publications(papers) == [
        {"year": 2020, "paper_count": 2},
        {"year": 2021, "paper_count": 0},
        {"year": 2022, "paper_count": 1},
    ]


def test_yearly_citations_sum_non_negative_values() -> None:
    papers = [
        {"year": 2020, "citation_count": 3},
        {"year": 2020, "citation_count": 7},
        {"year": 2021, "citation_count": -2},
    ]

    assert build_yearly_citations(papers) == [
        {"year": 2020, "citation_count": 10},
        {"year": 2021, "citation_count": 0},
    ]


def test_top_counts_deduplicate_items_inside_one_record() -> None:
    records = [
        {"keywords": ["AI", "ai", "Robotics"]},
        {"keywords": ["AI", "Vision"]},
        {"keywords": []},
    ]

    result = build_top_counts(records, "keywords", top_n=3)

    assert result == [
        {"name": "AI", "count": 2},
        {"name": "Robotics", "count": 1},
        {"name": "Vision", "count": 1},
    ]


def test_academic_age_productivity_groups_authors() -> None:
    authors = [
        {"research_age": 2, "paper_count": 2},
        {"research_age": 5, "paper_count": 4},
        {"research_age": 7, "paper_count": 6},
        {"research_age": 12, "paper_count": 8},
        {"research_age": 22, "paper_count": 10},
        {"research_age": 0, "paper_count": 99},
    ]

    result = build_academic_age_productivity(authors)

    assert result == [
        {"age_group": "1-5", "author_count": 2, "average_paper_count": 3.0},
        {"age_group": "6-10", "author_count": 1, "average_paper_count": 6.0},
        {"age_group": "11-15", "author_count": 1, "average_paper_count": 8.0},
        {"age_group": "16-20", "author_count": 0, "average_paper_count": 0.0},
        {"age_group": "21+", "author_count": 1, "average_paper_count": 10.0},
    ]


def test_shorten_label_preserves_short_text_and_truncates_long_text() -> None:
    assert shorten_label("Short", max_length=10) == "Short"
    assert shorten_label("A very long journal title", max_length=10) == "A very lo…"
