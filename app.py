from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src.local_repository import LocalRepository
from src.web_ui import configure_page, hero


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data" / "processed"
FAISS_SUMMARY = ROOT_DIR / "outputs" / "faiss" / "index_summary.json"

configure_page("首页", "🔬")
hero(
    "NoSQL 科研数据分析系统",
    "面向广东工业大学学术论文数据，提供统计分析、学者画像、知识图谱关联分析和 FAISS 相似论文检索。",
)

st.caption("课程项目｜林佳宜｜学号：3224001511")


@st.cache_resource(show_spinner="正在载入科研数据……")
def load_repository() -> LocalRepository:
    return LocalRepository.from_directory(DATA_DIR)


repo = load_repository()
metrics = repo.metrics()
faiss_summary = (
    json.loads(FAISS_SUMMARY.read_text(encoding="utf-8"))
    if FAISS_SUMMARY.exists()
    else {}
)

columns = st.columns(5)
columns[0].metric("有效论文", f"{metrics['paper_count']:,}")
columns[1].metric("作者画像", f"{metrics['author_count']:,}")
columns[2].metric("学院", f"{metrics['school_count']:,}")
columns[3].metric("关键词节点", f"{metrics['keyword_count']:,}")
columns[4].metric("向量维度", int(faiss_summary.get("vector_dimension") or 0))

st.success(
    "这是可真实操作的 Streamlit 网站。学者查询、合作网络、最短路径和向量检索均由数据与模型实时计算，不是截图网页。"
)

st.markdown("## 系统功能")
feature_columns = st.columns(4)
features = [
    ("📊 统计分析", "展示年度发文、年度被引、关键词热点、学院产出、期刊、高产作者和学术年龄等 8 类分析结果。"),
    ("👤 学者画像", "基于 8404 条作者画像实时搜索作者，展示发文量、被引次数、研究年限、机构、关键词与论文列表。"),
    ("🕸️ 知识图谱", "基于论文—作者—关键词—学院关系实时计算合作网络、核心学者、学院规模与作者最短路径。"),
    ("🔎 向量检索", "加载 TF-IDF + TruncatedSVD + FAISS 索引，根据用户输入的英文研究主题返回 Top-K 相似论文。"),
]
for column, (title, text) in zip(feature_columns, features):
    with column:
        st.markdown(
            f'<div class="feature-card"><h3>{title}</h3><p>{text}</p></div>',
            unsafe_allow_html=True,
        )

st.markdown("## 技术架构")
st.markdown(
    """
    <div class="feature-card">
    <b>Web of Science 原始数据</b> → Python 解析、清洗与标准化 →
    <b>MongoDB 导出文档数据</b> → <b>Neo4j 图关系导出逻辑</b> →
    <b>FAISS 论文向量索引</b> → <b>Streamlit 公网交互展示</b>。
    <br><br>
    公网部署版使用项目内的结构化 JSON 和预构建 FAISS 索引，因此老师打开链接即可操作，
    不需要在其电脑上额外启动 MongoDB 或 Neo4j 服务。
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("## 数据范围")
left, right = st.columns(2)
with left:
    st.write(f"- 数据年份：{metrics['year_min']}—{metrics['year_max']}")
    st.write(f"- 去除重复记录：{metrics['duplicates_removed']} 条")
    st.write(f"- 识别机构：{metrics['institution_count']} 个")
with right:
    st.write(f"- 关键词节点：{metrics['keyword_count']:,} 个")
    st.write(f"- 期刊/会议节点：{metrics['journal_count']:,} 个")
    st.write(f"- FAISS 索引类型：{faiss_summary.get('index_type', 'IndexFlatIP')}")

st.info("使用左侧导航进入统计分析、学者查询、知识图谱和向量检索页面。")
