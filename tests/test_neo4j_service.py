from src.neo4j_service import CONSTRAINT_STATEMENTS, INDEX_STATEMENTS, chunked, prepare_graph_data


def sample_data():
    authors = [
        {"author_id": "A1", "name": "Alpha, Alice", "paper_count": 2, "citation_count": 8,
         "first_publication_year": 2020, "last_publication_year": 2022, "research_age": 3,
         "institutions": ["GDUT"], "schools": ["School of Automation"],
         "top_keywords": ["Deep Learning"], "top_journals": ["Journal A"]},
        {"author_id": "A2", "name": "Beta, Bob", "paper_count": 1, "citation_count": 5,
         "first_publication_year": 2022, "last_publication_year": 2022, "research_age": 1,
         "institutions": ["GDUT"], "schools": ["School of Automation"],
         "top_keywords": ["Deep Learning"], "top_journals": ["Journal A"]},
    ]
    papers = [
        {"paper_id": "P1", "title": "Deep Learning Paper", "authors": ["Alpha, Alice", "Beta, Bob"],
         "year": 2022, "citation_count": 5, "journal": "Journal A",
         "keywords": ["Deep Learning", "Vision"], "abstract": "Example abstract."},
        {"paper_id": "P2", "title": "Control Paper", "authors": ["Alpha, Alice"],
         "year": 2020, "citation_count": 3, "journal": "Journal B",
         "keywords": ["Control"], "abstract": "Another abstract."},
    ]
    return papers, authors


def test_chunked_preserves_order():
    rows = [{"value": i} for i in range(5)]
    assert list(chunked(rows, 2)) == [[{"value": 0}, {"value": 1}], [{"value": 2}, {"value": 3}], [{"value": 4}]]


def test_prepare_graph_data_creates_six_node_and_relationship_types():
    papers, authors = sample_data(); graph = prepare_graph_data(papers, authors)
    assert [len(graph[k]) for k in ("authors", "papers", "institutions", "schools", "keywords", "journals")] == [2, 2, 1, 1, 3, 2]
    assert [len(graph[k]) for k in ("wrote", "affiliated_with", "belongs_to", "has_keyword", "published_in", "cooperated_with")] == [3, 2, 2, 3, 2, 1]


def test_collaboration_relationship_aggregates_count_and_years():
    papers, authors = sample_data()
    papers.append({"paper_id": "P3", "title": "Second Joint Paper", "authors": ["Alpha, Alice", "Beta, Bob"],
                   "year": 2024, "citation_count": 1, "journal": "Journal C", "keywords": ["Robotics"]})
    rel = prepare_graph_data(papers, authors)["cooperated_with"][0]
    assert rel["paper_count"] == 2 and rel["first_year"] == 2022 and rel["last_year"] == 2024


def test_constraints_and_indexes_cover_required_entities():
    text = "\n".join(CONSTRAINT_STATEMENTS + INDEX_STATEMENTS)
    for label in ("Author", "Paper", "Institution", "School", "Keyword", "Journal"):
        assert f":{label}" in text
    assert "FULLTEXT INDEX" in text


def test_unknown_author_gets_stable_fallback_node():
    papers, authors = sample_data()
    papers.append({"paper_id": "P4", "title": "Unknown Author", "authors": ["Gamma, Grace"], "year": 2025})
    graph = prepare_graph_data(papers, authors)
    assert any(a["name"] == "Gamma, Grace" and a["author_id"].startswith("AUTHOR:") for a in graph["authors"])
