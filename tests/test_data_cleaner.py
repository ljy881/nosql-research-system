from src.data_cleaner import (
    build_author_profiles,
    clean_papers,
    extract_schools,
    merge_duplicate_records_by_id,
    normalize_author_name,
)


def test_merge_duplicate_records_preserves_richest_values() -> None:
    papers = [
        {
            "paper_id": "WOS:1",
            "title": "Short title",
            "authors": ["Zhang, San"],
            "abstract": "",
            "author_keywords": ["AI"],
            "citation_count": 2,
            "year": 2024,
        },
        {
            "paper_id": "WOS:1",
            "title": "Short title",
            "authors": ["Zhang, San", "Li, Si"],
            "abstract": "A longer abstract.",
            "author_keywords": ["Machine Learning"],
            "citation_count": 5,
            "year": 2024,
        },
    ]

    merged = merge_duplicate_records_by_id(papers)

    assert len(merged) == 1
    assert merged[0]["authors"] == ["Zhang, San", "Li, Si"]
    assert merged[0]["abstract"] == "A longer abstract."
    assert merged[0]["author_keywords"] == ["AI", "Machine Learning"]
    assert merged[0]["citation_count"] == 5


def test_school_aliases_are_standardized_and_deduplicated() -> None:
    addresses = [
        "Guangdong Univ Technol, Sch Automat, Guangzhou, Peoples R China.",
        "Guangdong Univ Technol, Coll Automat, Guangzhou, Peoples R China.",
        "Guangdong Univ Technol, Sch Comp Sci & Technol, Guangzhou, Peoples R China.",
    ]

    assert extract_schools(addresses) == [
        "School of Automation",
        "School of Computer Science and Technology",
    ]


def test_clean_papers_builds_keywords_search_text_and_unique_ids() -> None:
    papers = [
        {
            "paper_id": "WOS:1",
            "title": " Graph   Learning ",
            "authors": [" Zhang,San ", "Zhang, San"],
            "author_keywords": ["Graph Neural Networks"],
            "keywords_plus": ["NETWORKS"],
            "addresses": ["Guangdong Univ Technol, Sch Comp, Guangzhou."],
            "institutions": ["Guangdong Univ Technol"],
            "abstract": "A graph-learning study.",
            "year": 2024,
            "citation_count": 3,
        },
        {
            "paper_id": "WOS:1",
            "title": "Graph Learning",
            "authors": ["Zhang, San"],
            "year": 2024,
            "citation_count": 4,
        },
    ]

    cleaned = clean_papers(papers)

    assert len(cleaned) == 1
    assert cleaned[0]["authors"] == ["Zhang, San"]
    assert cleaned[0]["institutions"] == ["Guangdong University of Technology"]
    assert cleaned[0]["schools"] == ["School of Computer Science and Technology"]
    assert cleaned[0]["keywords"] == ["Graph Neural Networks", "NETWORKS"]
    assert "Graph Learning" in cleaned[0]["search_text"]
    assert cleaned[0]["citation_count"] == 4


def test_author_profiles_aggregate_academic_age_and_research_interests() -> None:
    papers = [
        {
            "paper_id": "WOS:1",
            "authors": ["Zhang, San"],
            "year": 2020,
            "citation_count": 5,
            "keywords": ["AI"],
            "institutions": ["Guangdong University of Technology"],
            "schools": ["School of Automation"],
            "journal": "Journal A",
        },
        {
            "paper_id": "WOS:2",
            "authors": ["Zhang, San"],
            "year": 2024,
            "citation_count": 3,
            "keywords": ["AI", "Robotics"],
            "institutions": ["Guangdong University of Technology"],
            "schools": ["School of Automation"],
            "journal": "Journal B",
        },
    ]

    profiles = build_author_profiles(papers, current_year=2026)

    assert len(profiles) == 1
    assert profiles[0]["paper_count"] == 2
    assert profiles[0]["citation_count"] == 8
    assert profiles[0]["first_publication_year"] == 2020
    assert profiles[0]["last_publication_year"] == 2024
    assert profiles[0]["research_age"] == 7
    assert profiles[0]["top_keywords"][:2] == ["AI", "Robotics"]


def test_author_name_spacing_is_normalized() -> None:
    assert normalize_author_name("  Zhang ,  San  ") == "Zhang, San"
    assert normalize_author_name("Liu, Hai - Lin") == "Liu, Hai-Lin"
