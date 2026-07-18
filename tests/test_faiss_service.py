from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest

from src.faiss_service import (
    FaissConfig,
    build_faiss_bundle,
    build_search_text,
    choose_svd_components,
    l2_normalize,
    load_faiss_bundle,
    save_faiss_bundle,
    search_papers,
)


class FakeIndexFlatIP:
    def __init__(self, dimension: int):
        self.d = dimension
        self.vectors = np.empty((0, dimension), dtype=np.float32)

    @property
    def ntotal(self) -> int:
        return int(self.vectors.shape[0])

    def add(self, vectors: np.ndarray) -> None:
        values = np.asarray(vectors, dtype=np.float32)
        assert values.ndim == 2 and values.shape[1] == self.d
        self.vectors = np.vstack([self.vectors, values])

    def search(self, query: np.ndarray, top_k: int):
        scores = np.asarray(query, dtype=np.float32) @ self.vectors.T
        order = np.argsort(-scores, axis=1)[:, :top_k]
        sorted_scores = np.take_along_axis(scores, order, axis=1)
        return sorted_scores.astype(np.float32), order.astype(np.int64)


class FakeFaiss:
    IndexFlatIP = FakeIndexFlatIP

    @staticmethod
    def write_index(index: FakeIndexFlatIP, path: str) -> None:
        Path(path).write_bytes(pickle.dumps(index))

    @staticmethod
    def read_index(path: str) -> FakeIndexFlatIP:
        return pickle.loads(Path(path).read_bytes())


@pytest.fixture()
def papers():
    return [
        {
            "paper_id": "P1",
            "title": "Deep learning for industrial defect detection",
            "abstract": "A convolutional neural network detects surface defects in factories.",
            "keywords": ["deep learning", "defect detection", "computer vision"],
            "authors": ["Alpha, Alice"],
            "year": 2024,
            "journal": "Journal A",
            "doi": "10.1/a",
        },
        {
            "paper_id": "P2",
            "title": "Wind power forecasting with recurrent networks",
            "abstract": "Time-series forecasting for offshore wind energy using LSTM.",
            "keywords": ["wind power", "forecasting", "LSTM"],
            "authors": ["Beta, Bob"],
            "year": 2023,
            "journal": "Journal B",
            "doi": "10.1/b",
        },
        {
            "paper_id": "P3",
            "title": "Visual inspection of manufacturing products",
            "abstract": "Machine vision and neural models identify manufacturing defects.",
            "keywords": ["visual inspection", "manufacturing", "neural network"],
            "authors": ["Gamma, Grace"],
            "year": 2022,
            "journal": "Journal C",
            "doi": "",
        },
        {
            "paper_id": "P4",
            "title": "Battery thermal management system",
            "abstract": "Thermal control and phase change materials improve battery safety.",
            "keywords": ["battery", "thermal management", "phase change material"],
            "authors": ["Delta, Dan"],
            "year": 2021,
            "journal": "Journal D",
            "doi": "10.1/d",
        },
    ]


def test_build_search_text_repeats_title_and_handles_missing_fields():
    text = build_search_text(
        {
            "title": "  Defect Detection  ",
            "abstract": None,
            "keywords": ["computer vision", "", None],
        }
    )
    assert text == "Defect Detection Defect Detection computer vision"


def test_choose_svd_components_is_bounded_by_samples_and_features():
    assert choose_svd_components(4916, 30000, 256) == 256
    assert choose_svd_components(4, 12, 256) == 3
    assert choose_svd_components(12, 4, 256) == 3
    with pytest.raises(ValueError, match="至少需要2篇"):
        choose_svd_components(1, 4, 256)


def test_l2_normalize_produces_unit_rows_and_preserves_zero_rows():
    matrix = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float64)
    result = l2_normalize(matrix)
    assert result.dtype == np.float32
    assert np.allclose(result[0], [0.6, 0.8])
    assert np.allclose(result[1], [0.0, 0.0])


def test_build_and_search_returns_ranked_relevant_results(papers):
    config = FaissConfig(
        max_features=100,
        min_df=1,
        max_df=1.0,
        requested_dimensions=3,
        random_state=7,
    )
    bundle = build_faiss_bundle(papers, config=config, faiss_module=FakeFaiss)
    results = search_papers(
        bundle,
        "deep learning industrial defect inspection",
        top_k=3,
    )

    assert bundle.index.ntotal == len(papers)
    assert bundle.dimension == 3
    assert [item["rank"] for item in results] == [1, 2, 3]
    assert results[0]["paper_id"] == "P1"
    assert results[0]["score"] >= results[1]["score"] >= results[2]["score"]
    assert results[0]["authors"] == ["Alpha, Alice"]


def test_duplicate_paper_ids_are_rejected(papers):
    duplicate = [*papers, dict(papers[0])]
    with pytest.raises(ValueError, match="重复的paper_id"):
        build_faiss_bundle(
            duplicate,
            config=FaissConfig(min_df=1, max_df=1.0, requested_dimensions=2),
            faiss_module=FakeFaiss,
        )


def test_empty_query_and_invalid_top_k_are_rejected(papers):
    bundle = build_faiss_bundle(
        papers,
        config=FaissConfig(min_df=1, max_df=1.0, requested_dimensions=2),
        faiss_module=FakeFaiss,
    )
    with pytest.raises(ValueError, match="查询文本不能为空"):
        search_papers(bundle, "   ", top_k=3)
    with pytest.raises(ValueError, match="top_k必须大于0"):
        search_papers(bundle, "defect", top_k=0)


def test_save_load_round_trip_preserves_search_results(tmp_path, papers):
    bundle = build_faiss_bundle(
        papers,
        config=FaissConfig(min_df=1, max_df=1.0, requested_dimensions=3),
        faiss_module=FakeFaiss,
    )
    summary = save_faiss_bundle(
        bundle,
        tmp_path,
        faiss_module=FakeFaiss,
        summary_extra={"build_time_seconds": 0.5},
    )
    loaded = load_faiss_bundle(tmp_path, faiss_module=FakeFaiss)

    before = search_papers(bundle, "wind forecasting LSTM", top_k=2)
    after = search_papers(loaded, "wind forecasting LSTM", top_k=2)

    assert summary["paper_count"] == 4
    assert summary["index_type"] == "IndexFlatIP"
    assert before == after
    assert (tmp_path / "papers.index").exists()
    assert (tmp_path / "vectorizer.pkl").exists()
    assert (tmp_path / "svd_model.pkl").exists()
    assert (tmp_path / "paper_metadata.json").exists()
    assert (tmp_path / "index_summary.json").exists()


def test_load_rejects_index_metadata_count_mismatch(tmp_path, papers):
    bundle = build_faiss_bundle(
        papers,
        config=FaissConfig(min_df=1, max_df=1.0, requested_dimensions=2),
        faiss_module=FakeFaiss,
    )
    save_faiss_bundle(bundle, tmp_path, faiss_module=FakeFaiss)
    (tmp_path / "paper_metadata.json").write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="索引向量数量与元数据数量不一致"):
        load_faiss_bundle(tmp_path, faiss_module=FakeFaiss)
