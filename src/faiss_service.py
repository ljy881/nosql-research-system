from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass(frozen=True)
class FaissConfig:
    max_features: int = 30_000
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 2
    max_df: float = 0.95
    sublinear_tf: bool = True
    stop_words: str | None = "english"
    requested_dimensions: int = 256
    random_state: int = 42

    def validate(self) -> None:
        if self.max_features <= 0:
            raise ValueError("max_features必须大于0")
        if self.min_df <= 0:
            raise ValueError("min_df必须大于0")
        if not 0 < self.max_df <= 1:
            raise ValueError("max_df必须位于(0, 1]范围内")
        if self.requested_dimensions <= 0:
            raise ValueError("requested_dimensions必须大于0")
        if self.ngram_range[0] <= 0 or self.ngram_range[0] > self.ngram_range[1]:
            raise ValueError("ngram_range配置无效")


@dataclass
class FaissBundle:
    vectorizer: TfidfVectorizer
    svd_model: TruncatedSVD
    index: Any
    metadata: list[dict[str, Any]]
    dimension: int
    tfidf_feature_count: int
    config: FaissConfig


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").strip().split())


def _unique_texts(values: Any) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = _clean_text(value)
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return result


def build_search_text(paper: dict[str, Any]) -> str:
    """Build the searchable text for one paper.

    The title is repeated twice so that title terms have modestly higher
    influence than terms appearing only in the abstract.
    """

    title = _clean_text(paper.get("title"))
    abstract = _clean_text(paper.get("abstract"))
    keywords = _unique_texts(
        paper.get("keywords")
        or paper.get("author_keywords")
        or paper.get("keywords_plus")
        or []
    )
    parts: list[str] = []
    if title:
        parts.extend([title, title])
    if abstract:
        parts.append(abstract)
    if keywords:
        parts.append(" ".join(keywords))
    return " ".join(parts)


def choose_svd_components(
    sample_count: int,
    feature_count: int,
    requested: int = 256,
) -> int:
    if sample_count < 2:
        raise ValueError("至少需要2篇包含有效文本的论文才能训练SVD模型")
    if feature_count < 2:
        raise ValueError("TF-IDF有效特征少于2个，无法训练SVD模型")
    if requested <= 0:
        raise ValueError("SVD目标维度必须大于0")
    return min(requested, sample_count - 1, feature_count - 1)


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("向量矩阵必须是二维数组")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    normalized = np.divide(
        values,
        norms,
        out=np.zeros_like(values, dtype=np.float32),
        where=norms > 0,
    )
    return np.ascontiguousarray(normalized, dtype=np.float32)


def _import_faiss() -> Any:
    try:
        import faiss  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "未安装faiss-cpu。请在当前虚拟环境执行："
            "python -m pip install faiss-cpu"
        ) from exc
    return faiss


def _validate_papers(papers: Sequence[dict[str, Any]]) -> None:
    if not papers:
        raise ValueError("论文数据为空，无法构建FAISS索引")

    seen: set[str] = set()
    duplicates: set[str] = set()
    for position, paper in enumerate(papers, start=1):
        paper_id = _clean_text(paper.get("paper_id"))
        if not paper_id:
            raise ValueError(f"第{position}篇论文缺少paper_id")
        if paper_id in seen:
            duplicates.add(paper_id)
        seen.add(paper_id)
    if duplicates:
        preview = ", ".join(sorted(duplicates)[:5])
        raise ValueError(f"检测到重复的paper_id：{preview}")


def _paper_metadata(paper: dict[str, Any]) -> dict[str, Any]:
    year = paper.get("year")
    try:
        year = int(year) if year not in (None, "") else None
    except (TypeError, ValueError):
        year = None
    return {
        "paper_id": _clean_text(paper.get("paper_id")),
        "title": _clean_text(paper.get("title")),
        "authors": _unique_texts(paper.get("authors") or []),
        "year": year,
        "journal": _clean_text(paper.get("journal")),
        "keywords": _unique_texts(
            paper.get("keywords") or paper.get("author_keywords") or []
        ),
        "abstract": _clean_text(paper.get("abstract")),
        "doi": _clean_text(paper.get("doi")),
    }


def build_faiss_bundle(
    papers: Sequence[dict[str, Any]],
    *,
    config: FaissConfig | None = None,
    faiss_module: Any | None = None,
) -> FaissBundle:
    config = config or FaissConfig()
    config.validate()
    _validate_papers(papers)

    texts = [build_search_text(paper) for paper in papers]
    empty_positions = [index + 1 for index, text in enumerate(texts) if not text]
    if empty_positions:
        preview = ", ".join(map(str, empty_positions[:5]))
        raise ValueError(f"存在没有标题、摘要或关键词的论文，位置：{preview}")

    vectorizer = TfidfVectorizer(
        max_features=config.max_features,
        ngram_range=config.ngram_range,
        min_df=config.min_df,
        max_df=config.max_df,
        sublinear_tf=config.sublinear_tf,
        stop_words=config.stop_words,
        dtype=np.float32,
    )
    try:
        tfidf_matrix = vectorizer.fit_transform(texts)
    except ValueError as exc:
        raise ValueError(f"TF-IDF训练失败：{exc}") from exc

    feature_count = int(tfidf_matrix.shape[1])
    dimension = choose_svd_components(
        sample_count=int(tfidf_matrix.shape[0]),
        feature_count=feature_count,
        requested=config.requested_dimensions,
    )
    svd_model = TruncatedSVD(
        n_components=dimension,
        algorithm="randomized",
        n_iter=7,
        random_state=config.random_state,
    )
    dense_vectors = svd_model.fit_transform(tfidf_matrix)
    normalized_vectors = l2_normalize(dense_vectors)

    faiss_module = faiss_module or _import_faiss()
    index = faiss_module.IndexFlatIP(dimension)
    index.add(normalized_vectors)

    metadata = [_paper_metadata(paper) for paper in papers]
    if int(index.ntotal) != len(metadata):
        raise RuntimeError("FAISS索引写入数量与论文元数据数量不一致")

    return FaissBundle(
        vectorizer=vectorizer,
        svd_model=svd_model,
        index=index,
        metadata=metadata,
        dimension=dimension,
        tfidf_feature_count=feature_count,
        config=config,
    )


def search_papers(
    bundle: FaissBundle,
    query: str,
    *,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    query_text = _clean_text(query)
    if not query_text:
        raise ValueError("查询文本不能为空")
    if top_k <= 0:
        raise ValueError("top_k必须大于0")
    if int(bundle.index.ntotal) != len(bundle.metadata):
        raise ValueError("索引向量数量与元数据数量不一致")
    if not bundle.metadata:
        return []

    tfidf = bundle.vectorizer.transform([query_text])
    dense = bundle.svd_model.transform(tfidf)
    query_vector = l2_normalize(dense)
    if not np.any(query_vector):
        raise ValueError("查询文本未命中TF-IDF词表，请改用与论文主题更相关的英文关键词")

    actual_k = min(top_k, int(bundle.index.ntotal))
    scores, indices = bundle.index.search(query_vector, actual_k)

    results: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for raw_score, raw_index in zip(scores[0], indices[0]):
        index_position = int(raw_index)
        if index_position < 0 or index_position >= len(bundle.metadata):
            continue
        metadata = bundle.metadata[index_position]
        paper_id = metadata["paper_id"]
        if paper_id in seen_ids:
            continue
        seen_ids.add(paper_id)
        results.append(
            {
                "rank": len(results) + 1,
                "score": round(float(raw_score), 6),
                **metadata,
            }
        )
    return results


def _required_files(output_dir: Path) -> dict[str, Path]:
    return {
        "index": output_dir / "papers.index",
        "vectorizer": output_dir / "vectorizer.pkl",
        "svd": output_dir / "svd_model.pkl",
        "metadata": output_dir / "paper_metadata.json",
        "summary": output_dir / "index_summary.json",
    }


def save_faiss_bundle(
    bundle: FaissBundle,
    output_dir: str | Path,
    *,
    faiss_module: Any | None = None,
    summary_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    files = _required_files(directory)

    if int(bundle.index.ntotal) != len(bundle.metadata):
        raise ValueError("索引向量数量与元数据数量不一致")

    faiss_module = faiss_module or _import_faiss()
    faiss_module.write_index(bundle.index, str(files["index"]))
    joblib.dump(bundle.vectorizer, files["vectorizer"])
    joblib.dump(bundle.svd_model, files["svd"])
    files["metadata"].write_text(
        json.dumps(bundle.metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary: dict[str, Any] = {
        "paper_count": len(bundle.metadata),
        "vector_dimension": bundle.dimension,
        "tfidf_feature_count": bundle.tfidf_feature_count,
        "index_type": "IndexFlatIP",
        "similarity": "cosine_similarity_via_normalized_inner_product",
        "config": asdict(bundle.config),
    }
    if summary_extra:
        summary.update(summary_extra)
    files["summary"].write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def load_faiss_bundle(
    output_dir: str | Path,
    *,
    faiss_module: Any | None = None,
) -> FaissBundle:
    directory = Path(output_dir)
    files = _required_files(directory)
    missing = [str(path) for path in files.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("缺少FAISS模型文件：" + ", ".join(missing))

    faiss_module = faiss_module or _import_faiss()
    index = faiss_module.read_index(str(files["index"]))
    vectorizer = joblib.load(files["vectorizer"])
    svd_model = joblib.load(files["svd"])
    metadata = json.loads(files["metadata"].read_text(encoding="utf-8"))
    summary = json.loads(files["summary"].read_text(encoding="utf-8"))

    if int(index.ntotal) != len(metadata):
        raise ValueError("索引向量数量与元数据数量不一致")

    dimension = int(getattr(index, "d", summary.get("vector_dimension", 0)))
    if dimension <= 0:
        raise ValueError("FAISS索引维度无效")
    if int(summary.get("vector_dimension", dimension)) != dimension:
        raise ValueError("索引文件维度与汇总文件记录不一致")

    raw_config = summary.get("config") or {}
    if "ngram_range" in raw_config:
        raw_config["ngram_range"] = tuple(raw_config["ngram_range"])
    config = FaissConfig(**raw_config) if raw_config else FaissConfig()

    return FaissBundle(
        vectorizer=vectorizer,
        svd_model=svd_model,
        index=index,
        metadata=metadata,
        dimension=dimension,
        tfidf_feature_count=int(summary.get("tfidf_feature_count", 0)),
        config=config,
    )
