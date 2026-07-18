from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"缺少数据文件：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _clean(value: Any) -> str:
    return " ".join(str(value or "").strip().split())


@dataclass
class LocalRepository:
    """Read-only repository backed by exported JSON files.

    It keeps the public Streamlit deployment fully interactive without
    requiring the teacher to run local MongoDB or Neo4j services.
    """

    papers: list[dict[str, Any]]
    authors: list[dict[str, Any]]
    summary: dict[str, Any]
    paper_by_id: dict[str, dict[str, Any]] = field(init=False)
    author_by_name: dict[str, dict[str, Any]] = field(init=False)
    _adjacency: dict[str, set[str]] | None = field(default=None, init=False)
    _canonical_author_names: dict[str, str] = field(init=False)

    def __post_init__(self) -> None:
        self.paper_by_id = {
            _clean(paper.get("paper_id")): paper
            for paper in self.papers
            if _clean(paper.get("paper_id"))
        }
        self.author_by_name = {
            _clean(author.get("name")): author
            for author in self.authors
            if _clean(author.get("name"))
        }
        self._canonical_author_names = {
            name.casefold(): name for name in self.author_by_name
        }

    @classmethod
    def from_directory(cls, data_dir: str | Path) -> "LocalRepository":
        directory = Path(data_dir)
        return cls(
            papers=_load_json(directory / "papers_clean.json"),
            authors=_load_json(directory / "authors_clean.json"),
            summary=_load_json(directory / "cleaning_summary.json"),
        )

    @property
    def paper_count(self) -> int:
        return len(self.papers)

    @property
    def author_count(self) -> int:
        return len(self.authors)

    def metrics(self) -> dict[str, int]:
        keywords = {
            _clean(keyword).casefold()
            for paper in self.papers
            for keyword in (paper.get("keywords") or [])
            if _clean(keyword)
        }
        journals = {
            _clean(paper.get("journal")).casefold()
            for paper in self.papers
            if _clean(paper.get("journal"))
        }
        return {
            "paper_count": self.paper_count,
            "author_count": self.author_count,
            "school_count": int(self.summary.get("unique_school_count") or 0),
            "institution_count": int(
                self.summary.get("unique_institution_count") or 0
            ),
            "keyword_count": len(keywords),
            "journal_count": len(journals),
            "year_min": int(self.summary.get("year_min") or 0),
            "year_max": int(self.summary.get("year_max") or 0),
            "duplicates_removed": int(
                self.summary.get("duplicate_records_removed") or 0
            ),
        }

    def top_authors(self, limit: int = 10) -> list[dict[str, Any]]:
        rows = sorted(
            self.authors,
            key=lambda item: (
                int(item.get("paper_count") or 0),
                int(item.get("citation_count") or 0),
                _clean(item.get("name")),
            ),
            reverse=True,
        )
        return [dict(item) for item in rows[: max(1, min(limit, 100))]]

    def search_authors(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        needle = _clean(query).casefold()
        if not needle:
            return []
        matches = [
            author
            for author in self.authors
            if needle in _clean(author.get("name")).casefold()
        ]
        matches.sort(
            key=lambda item: (
                int(item.get("paper_count") or 0),
                int(item.get("citation_count") or 0),
            ),
            reverse=True,
        )
        return [dict(item) for item in matches[: max(1, min(limit, 100))]]

    def author_profile(self, name: str) -> dict[str, Any] | None:
        profile = self.author_by_name.get(_clean(name))
        return dict(profile) if profile else None

    def author_papers(self, name: str, limit: int = 100) -> list[dict[str, Any]]:
        profile = self.author_by_name.get(_clean(name))
        if not profile:
            return []
        rows = [
            self.paper_by_id[paper_id]
            for paper_id in profile.get("paper_ids") or []
            if paper_id in self.paper_by_id
        ]
        rows.sort(
            key=lambda item: (
                int(item.get("year") or 0),
                int(item.get("citation_count") or 0),
            ),
            reverse=True,
        )
        return [dict(item) for item in rows[: max(1, min(limit, 500))]]

    def _canonical_author(self, name: Any) -> str:
        cleaned = _clean(name)
        return self._canonical_author_names.get(cleaned.casefold(), cleaned)

    def top_collaborators(self, author: str, limit: int = 15) -> list[dict[str, Any]]:
        source = self._canonical_author(author)
        profile = self.author_by_name.get(source)
        if not profile:
            return []
        stats: dict[str, dict[str, Any]] = {}
        for paper_id in profile.get("paper_ids") or []:
            paper = self.paper_by_id.get(paper_id)
            if not paper:
                continue
            year = int(paper.get("year") or 0)
            for coauthor in paper.get("authors") or []:
                target = self._canonical_author(coauthor)
                if not target or target == source:
                    continue
                row = stats.setdefault(
                    target,
                    {
                        "author": source,
                        "coauthor": target,
                        "paper_count": 0,
                        "first_year": year,
                        "last_year": year,
                    },
                )
                row["paper_count"] += 1
                if year:
                    row["first_year"] = min(row["first_year"] or year, year)
                    row["last_year"] = max(row["last_year"] or year, year)
        rows = sorted(
            stats.values(),
            key=lambda item: (-int(item["paper_count"]), item["coauthor"]),
        )
        return rows[: max(1, min(limit, 50))]

    def _papers_for_keyword(self, keyword: str) -> list[dict[str, Any]]:
        needle = _clean(keyword).casefold()
        if not needle:
            return []
        return [
            paper
            for paper in self.papers
            if needle
            in {
                _clean(value).casefold()
                for value in (paper.get("keywords") or [])
                if _clean(value)
            }
        ]

    def keyword_core(self, keyword: str, limit: int = 15) -> list[dict[str, Any]]:
        stats: dict[str, dict[str, Any]] = {}
        for paper in self._papers_for_keyword(keyword):
            citation = int(paper.get("citation_count") or 0)
            for author in {self._canonical_author(name) for name in paper.get("authors") or []}:
                if not author:
                    continue
                row = stats.setdefault(
                    author,
                    {"author": author, "paper_count": 0, "citation_count": 0},
                )
                row["paper_count"] += 1
                row["citation_count"] += citation
        rows = sorted(
            stats.values(),
            key=lambda item: (
                -int(item["paper_count"]),
                -int(item["citation_count"]),
                item["author"],
            ),
        )
        return rows[: max(1, min(limit, 50))]

    def keyword_papers(self, keyword: str, limit: int = 10) -> list[dict[str, Any]]:
        papers = sorted(
            self._papers_for_keyword(keyword),
            key=lambda item: (
                int(item.get("citation_count") or 0),
                int(item.get("year") or 0),
            ),
            reverse=True,
        )
        return [
            {
                "title": paper.get("title"),
                "year": paper.get("year"),
                "citation_count": int(paper.get("citation_count") or 0),
                "authors": list(paper.get("authors") or [])[:6],
            }
            for paper in papers[: max(1, min(limit, 50))]
        ]

    def school_output(self, limit: int = 18) -> list[dict[str, Any]]:
        authors_by_school: dict[str, set[str]] = defaultdict(set)
        papers_by_school: dict[str, set[str]] = defaultdict(set)
        for author in self.authors:
            name = _clean(author.get("name"))
            paper_ids = {
                _clean(value) for value in author.get("paper_ids") or [] if _clean(value)
            }
            for school in author.get("schools") or []:
                school_name = _clean(school)
                if not school_name:
                    continue
                authors_by_school[school_name].add(name)
                papers_by_school[school_name].update(paper_ids)
        rows = [
            {
                "school": school,
                "author_count": len(authors_by_school[school]),
                "paper_count": len(papers_by_school[school]),
            }
            for school in authors_by_school
        ]
        rows.sort(
            key=lambda item: (
                -int(item["paper_count"]),
                -int(item["author_count"]),
                item["school"],
            )
        )
        return rows[: max(1, min(limit, 50))]

    def _coauthor_adjacency(self) -> dict[str, set[str]]:
        if self._adjacency is not None:
            return self._adjacency
        adjacency: dict[str, set[str]] = defaultdict(set)
        for paper in self.papers:
            names = sorted({self._canonical_author(name) for name in paper.get("authors") or [] if _clean(name)})
            for index, left in enumerate(names):
                for right in names[index + 1 :]:
                    adjacency[left].add(right)
                    adjacency[right].add(left)
        self._adjacency = dict(adjacency)
        return self._adjacency

    def shortest_path(
        self,
        source: str,
        target: str = "",
        *,
        max_hops: int = 6,
        min_hops_without_target: int = 2,
    ) -> dict[str, Any] | None:
        start = self._canonical_author(source)
        goal = self._canonical_author(target)
        adjacency = self._coauthor_adjacency()
        if start not in adjacency:
            return None
        queue: deque[list[str]] = deque([[start]])
        visited = {start}
        while queue:
            path = queue.popleft()
            hops = len(path) - 1
            current = path[-1]
            if goal and current == goal and hops > 0:
                return {"author_path": path, "hops": hops}
            if not goal and hops >= min_hops_without_target:
                return {"author_path": path, "hops": hops}
            if hops >= max_hops:
                continue
            for neighbor in sorted(adjacency.get(current, set())):
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                queue.append(path + [neighbor])
        return None
