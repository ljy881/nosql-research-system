from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.web_services import format_author_names, shorten_text
from src.web_ui import configure_page, hero, render_tags


ROOT_DIR = Path(__file__).resolve().parents[1]
FAISS_DIR = ROOT_DIR / "outputs" / "faiss"
configure_page("向量检索", "🔎")
hero("FAISS 相似论文检索", "采用 TF-IDF + TruncatedSVD + L2 归一化 + IndexFlatIP，根据英文研究主题返回相关论文。")


@st.cache_resource(show_spinner=False)
def load_bundle():
    from src.faiss_service import load_faiss_bundle

    return load_faiss_bundle(FAISS_DIR)


try:
    bundle = load_bundle()
except Exception as exc:
    st.error(f"FAISS索引加载失败：{exc}")
    st.code("python .\\scripts\\08_build_faiss_index.py", language="powershell")
    st.stop()

summary_columns = st.columns(4)
summary_columns[0].metric("索引论文", f"{len(bundle.metadata):,}")
summary_columns[1].metric("向量维度", bundle.dimension)
summary_columns[2].metric("TF-IDF特征", f"{bundle.tfidf_feature_count:,}")
summary_columns[3].metric("索引类型", "IndexFlatIP")

examples = {
    "工业缺陷检测": "deep learning methods for industrial defect detection",
    "风电预测": "wind power forecasting using neural networks",
    "机器人控制": "adaptive control for robotic manipulators",
}
if "faiss-query-input" not in st.session_state:
    st.session_state["faiss-query-input"] = (
        "deep learning methods for industrial defect detection"
    )
example_columns = st.columns(3)
for column, (label, value) in zip(example_columns, examples.items()):
    with column:
        if st.button(label, width="stretch"):
            st.session_state["faiss-query-input"] = value

query = st.text_area(
    "输入英文研究主题",
    height=90,
    key="faiss-query-input",
)
top_k = st.slider("返回论文数量", 3, 20, 10)

if st.button("开始检索", type="primary", width="stretch"):
    from src.faiss_service import search_papers

    try:
        with st.spinner("正在计算查询向量并检索相似论文……"):
            results = search_papers(bundle, query, top_k=top_k)
    except ValueError as exc:
        st.warning(str(exc))
        st.stop()

    st.success(f"检索完成，共返回 {len(results)} 篇论文。")
    for item in results:
        score = float(item.get("score") or 0)
        st.markdown(
            f"""
            <div class="paper-card">
              <div class="paper-title">#{item['rank']}　{item['title']}</div>
              <div class="muted">相似度 {score:.4f}｜{item.get('year') or 'Unknown'}｜{item.get('journal') or 'Unknown'}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(max(0.0, min(1.0, score)), text=f"余弦相似度：{score:.4f}")
        metadata_left, metadata_right = st.columns(2)
        with metadata_left:
            st.write("**作者：**", format_author_names(item.get("authors")))
            st.write("**WOS ID：**", item.get("paper_id") or "None")
        with metadata_right:
            st.write("**DOI：**", item.get("doi") or "None")
            st.write("**来源：**", item.get("journal") or "Unknown")
        render_tags(item.get("keywords"), "无关键词")
        with st.expander("查看摘要"):
            st.write(shorten_text(item.get("abstract"), 1200) or "暂无摘要")
        st.divider()

st.caption("说明：该方案属于潜在语义检索，不使用外部大模型；查询词应尽量使用与论文数据一致的英文专业表达。")
