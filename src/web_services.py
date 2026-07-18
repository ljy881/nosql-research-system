from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Iterable, Mapping


def load_json_file(path: str | Path, default: Any = None) -> Any:
    """读取UTF-8 JSON；文件不存在时返回default。"""
    target = Path(path)
    if not target.exists():
        return default
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取JSON文件 {target}：{exc}") from exc


def _int_value(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def collect_project_metrics(root_dir: str | Path) -> dict[str, Any]:
    root = Path(root_dir)
    cleaning = load_json_file(
        root / "data" / "processed" / "cleaning_summary.json", default={}
    ) or {}
    charts = load_json_file(root / "outputs" / "charts_summary.json", default={}) or {}
    mongodb = load_json_file(
        root / "outputs" / "mongodb" / "import_summary.json", default={}
    ) or {}
    neo4j = load_json_file(
        root / "outputs" / "neo4j" / "graph_import_summary.json", default={}
    ) or {}
    faiss = load_json_file(
        root / "outputs" / "faiss" / "index_summary.json", default={}
    ) or {}

    node_counts = neo4j.get("node_counts") or {}
    relationship_counts = neo4j.get("relationship_counts") or {}

    return {
        "paper_count": _int_value(
            cleaning.get("clean_record_count")
            or mongodb.get("paper_count")
            or charts.get("paper_count")
            or faiss.get("paper_count")
        ),
        "author_count": _int_value(
            cleaning.get("unique_author_count")
            or mongodb.get("author_count")
            or charts.get("author_count")
        ),
        "school_count": _int_value(cleaning.get("unique_school_count")),
        "institution_count": _int_value(cleaning.get("unique_institution_count")),
        "keyword_node_count": _int_value(node_counts.get("Keyword")),
        "journal_node_count": _int_value(node_counts.get("Journal")),
        "wrote_relationship_count": _int_value(relationship_counts.get("WROTE")),
        "cooperation_relationship_count": _int_value(
            relationship_counts.get("COOPERATED_WITH")
        ),
        "vector_dimension": _int_value(faiss.get("vector_dimension")),
        "tfidf_feature_count": _int_value(faiss.get("tfidf_feature_count")),
        "index_type": str(faiss.get("index_type") or "Unknown"),
        "year_min": _int_value(cleaning.get("year_min")),
        "year_max": _int_value(cleaning.get("year_max")),
        "duplicate_records_removed": _int_value(
            cleaning.get("duplicate_records_removed")
        ),
    }


def format_author_names(value: Any) -> str:
    if value is None:
        return "Unknown"
    if isinstance(value, str):
        text = value.strip()
        return text or "Unknown"
    if isinstance(value, Iterable):
        names = [str(item).strip() for item in value if str(item).strip()]
        return ", ".join(names) if names else "Unknown"
    text = str(value).strip()
    return text or "Unknown"


def shorten_text(value: Any, limit: int = 260) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."


def runtime_file_status(
    root_dir: str | Path,
    required_files: Mapping[str, str],
) -> list[dict[str, Any]]:
    root = Path(root_dir)
    result = []
    for name, relative_path in required_files.items():
        path = root / Path(relative_path)
        result.append(
            {
                "name": name,
                "path": str(path),
                "ready": path.exists(),
                "size_bytes": path.stat().st_size if path.exists() else 0,
            }
        )
    return result


def _clean_network_name(value: Any) -> str:
    return " ".join(str(value or "").strip().split())


def build_collaboration_network(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    nodes: list[str] = []
    seen_nodes: set[str] = set()
    edges: list[dict[str, Any]] = []
    seen_edges: set[tuple[str, str]] = set()

    for row in rows:
        source = _clean_network_name(row.get("author") or row.get("source"))
        target = _clean_network_name(row.get("coauthor") or row.get("target"))
        if not source or not target or source == target:
            continue
        for name in (source, target):
            if name not in seen_nodes:
                seen_nodes.add(name)
                nodes.append(name)
        edge_key = tuple(sorted((source, target)))
        if edge_key in seen_edges:
            continue
        seen_edges.add(edge_key)
        weight = max(1, _int_value(row.get("paper_count") or row.get("weight"), 1))
        edges.append({"source": source, "target": target, "weight": weight})

    return {"nodes": nodes, "edges": edges}


def collaboration_figure(graph: Mapping[str, Any], title: str = "学者合作网络") -> Any:
    """生成不依赖NetworkX的Plotly合作网络图。"""
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise RuntimeError("缺少plotly，请先安装项目依赖") from exc

    nodes = list(graph.get("nodes") or [])
    edges = list(graph.get("edges") or [])
    if not nodes:
        return go.Figure()

    positions: dict[str, tuple[float, float]] = {}
    center = nodes[0]
    positions[center] = (0.0, 0.0)
    outer_nodes = nodes[1:]
    outer_count = max(1, len(outer_nodes))
    for index, name in enumerate(outer_nodes):
        angle = 2 * math.pi * index / outer_count
        radius = 1.0 + 0.15 * (index % 3)
        positions[name] = (radius * math.cos(angle), radius * math.sin(angle))

    figure = go.Figure()
    for edge in edges:
        source = edge["source"]
        target = edge["target"]
        if source not in positions or target not in positions:
            continue
        x0, y0 = positions[source]
        x1, y1 = positions[target]
        weight = max(1, _int_value(edge.get("weight"), 1))
        figure.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line={"width": min(8, 1 + math.log1p(weight)), "color": "#94a3b8"},
                hoverinfo="text",
                text=[f"合作论文：{weight}", f"合作论文：{weight}"],
                showlegend=False,
            )
        )

    node_x = [positions[name][0] for name in nodes]
    node_y = [positions[name][1] for name in nodes]
    node_sizes = []
    for name in nodes:
        connected_weight = sum(
            _int_value(edge.get("weight"), 1)
            for edge in edges
            if edge.get("source") == name or edge.get("target") == name
        )
        node_sizes.append(24 + min(42, math.log1p(connected_weight) * 7))

    figure.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=nodes,
            textposition="top center",
            hovertext=nodes,
            hoverinfo="text",
            marker={
                "size": node_sizes,
                "color": ["#0f766e"] + ["#38bdf8"] * (len(nodes) - 1),
                "line": {"width": 1.5, "color": "#ffffff"},
            },
            showlegend=False,
        )
    )
    figure.update_layout(
        title=title,
        height=600,
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        xaxis={"visible": False},
        yaxis={"visible": False},
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return figure


def _mongo_uri() -> str:
    return os.getenv("MONGODB_URI", "mongodb://127.0.0.1:27017")


def _mongo_database() -> str:
    return os.getenv("MONGODB_DATABASE", "nosql_research")


def mongo_ping() -> tuple[bool, str]:
    try:
        from pymongo import MongoClient

        client = MongoClient(_mongo_uri(), serverSelectionTimeoutMS=2500)
        client.admin.command("ping")
        client.close()
        return True, "MongoDB连接正常"
    except Exception as exc:  # pragma: no cover - 依赖本地服务
        return False, f"MongoDB连接失败：{exc}"


def mongo_top_authors(limit: int = 10) -> list[dict[str, Any]]:
    from pymongo import MongoClient

    client = MongoClient(_mongo_uri(), serverSelectionTimeoutMS=3000)
    try:
        collection = client[_mongo_database()]["authors"]
        return list(
            collection.find(
                {},
                {
                    "_id": 0,
                    "name": 1,
                    "paper_count": 1,
                    "citation_count": 1,
                    "research_age": 1,
                    "schools": 1,
                },
            )
            .sort([("paper_count", -1), ("citation_count", -1)])
            .limit(max(1, min(limit, 100)))
        )
    finally:
        client.close()


def mongo_search_authors(query: str, limit: int = 20) -> list[dict[str, Any]]:
    from pymongo import MongoClient

    text = query.strip()
    if not text:
        return []
    client = MongoClient(_mongo_uri(), serverSelectionTimeoutMS=3000)
    try:
        collection = client[_mongo_database()]["authors"]
        pattern = re.compile(re.escape(text), re.IGNORECASE)
        return list(
            collection.find({"name": pattern}, {"_id": 0})
            .sort([("paper_count", -1), ("citation_count", -1)])
            .limit(max(1, min(limit, 100)))
        )
    finally:
        client.close()


def mongo_author_profile(name: str) -> dict[str, Any] | None:
    from pymongo import MongoClient

    client = MongoClient(_mongo_uri(), serverSelectionTimeoutMS=3000)
    try:
        return client[_mongo_database()]["authors"].find_one(
            {"name": name}, {"_id": 0}
        )
    finally:
        client.close()


def mongo_author_papers(name: str, limit: int = 50) -> list[dict[str, Any]]:
    from pymongo import MongoClient

    client = MongoClient(_mongo_uri(), serverSelectionTimeoutMS=3000)
    try:
        collection = client[_mongo_database()]["papers"]
        return list(
            collection.find(
                {"authors": name},
                {
                    "_id": 0,
                    "paper_id": 1,
                    "title": 1,
                    "year": 1,
                    "journal": 1,
                    "citation_count": 1,
                    "keywords": 1,
                    "doi": 1,
                },
            )
            .sort([("year", -1), ("citation_count", -1)])
            .limit(max(1, min(limit, 200)))
        )
    finally:
        client.close()


def _neo4j_settings() -> tuple[str, str, str, str]:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    return (
        os.getenv("NEO4J_URI", "neo4j://127.0.0.1:7687"),
        os.getenv("NEO4J_USER", "neo4j"),
        os.getenv("NEO4J_PASSWORD", ""),
        os.getenv("NEO4J_DATABASE", "neo4j"),
    )


def neo4j_ping() -> tuple[bool, str]:
    try:
        from neo4j import GraphDatabase

        uri, user, password, database = _neo4j_settings()
        driver = GraphDatabase.driver(uri, auth=(user, password))
        try:
            driver.verify_connectivity()
            driver.execute_query("RETURN 1 AS value", database_=database)
        finally:
            driver.close()
        return True, "Neo4j连接正常"
    except Exception as exc:  # pragma: no cover - 依赖本地服务
        return False, f"Neo4j连接失败：{exc}"


def _neo4j_query(query: str, parameters: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    from neo4j import GraphDatabase

    uri, user, password, database = _neo4j_settings()
    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        result = driver.execute_query(
            query, parameters_=dict(parameters or {}), database_=database
        )
        return [dict(record) for record in result.records]
    finally:
        driver.close()


def neo4j_top_collaborators(author: str, limit: int = 15) -> list[dict[str, Any]]:
    query = """
    MATCH (a:Author {name: $author})-[r:COOPERATED_WITH]-(b:Author)
    RETURN a.name AS author,
           b.name AS coauthor,
           r.paper_count AS paper_count,
           r.first_year AS first_year,
           r.last_year AS last_year
    ORDER BY paper_count DESC, coauthor
    LIMIT $limit
    """
    return _neo4j_query(query, {"author": author, "limit": max(1, min(limit, 50))})


def neo4j_keyword_core(keyword: str, limit: int = 15) -> list[dict[str, Any]]:
    query = """
    MATCH (a:Author)-[:WROTE]->(p:Paper)-[:HAS_KEYWORD]->(k:Keyword)
    WHERE toLower(k.name) = toLower($keyword)
    RETURN a.name AS author,
           count(DISTINCT p) AS paper_count,
           sum(coalesce(p.citation_count, 0)) AS citation_count
    ORDER BY paper_count DESC, citation_count DESC
    LIMIT $limit
    """
    return _neo4j_query(query, {"keyword": keyword, "limit": max(1, min(limit, 50))})


def neo4j_keyword_papers(keyword: str, limit: int = 10) -> list[dict[str, Any]]:
    query = """
    MATCH (p:Paper)-[:HAS_KEYWORD]->(k:Keyword)
    WHERE toLower(k.name) = toLower($keyword)
    OPTIONAL MATCH (a:Author)-[:WROTE]->(p)
    RETURN p.title AS title,
           p.year AS year,
           p.citation_count AS citation_count,
           collect(DISTINCT a.name)[0..6] AS authors
    ORDER BY citation_count DESC, year DESC
    LIMIT $limit
    """
    return _neo4j_query(query, {"keyword": keyword, "limit": max(1, min(limit, 50))})


def neo4j_school_output(limit: int = 15) -> list[dict[str, Any]]:
    query = """
    MATCH (s:School)<-[:BELONGS_TO]-(a:Author)-[:WROTE]->(p:Paper)
    RETURN s.name AS school,
           count(DISTINCT a) AS author_count,
           count(DISTINCT p) AS paper_count
    ORDER BY paper_count DESC, author_count DESC
    LIMIT $limit
    """
    return _neo4j_query(query, {"limit": max(1, min(limit, 50))})


def neo4j_shortest_path(source: str, target: str = "") -> list[dict[str, Any]]:
    if target.strip():
        query = """
        MATCH path = SHORTEST 1
            (source:Author {name: $source})
            -[:COOPERATED_WITH]-{1,6}
            (target:Author {name: $target})
        RETURN [node IN nodes(path) | node.name] AS author_path,
               length(path) AS hops
        LIMIT 1
        """
        parameters = {"source": source, "target": target}
    else:
        query = """
        MATCH path = SHORTEST 1
            (source:Author {name: $source})
            -[:COOPERATED_WITH]-{2,5}
            (target:Author)
        RETURN [node IN nodes(path) | node.name] AS author_path,
               length(path) AS hops
        LIMIT 1
        """
        parameters = {"source": source}
    return _neo4j_query(query, parameters)
