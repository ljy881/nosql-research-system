from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.web_services import collect_project_metrics, runtime_file_status
from src.web_ui import configure_page, hero


ROOT_DIR = Path(__file__).resolve().parents[1]
configure_page("系统说明", "⚙️")
hero("系统架构与实现说明", "展示各技术模块的分工、数据流、运行资源以及项目中关键问题的解决方案。")

metrics = collect_project_metrics(ROOT_DIR)
st.markdown("## 数据处理流程")
st.code(
    """Web of Science TXT（5000条）
        ↓ 解析、多行字段合并
结构化 JSON / CSV
        ↓ WOS ID去重、作者与机构标准化、学院提取
4916篇论文 + 8404条作者画像
        ├── MongoDB：论文与作者文档、索引、聚合查询
        ├── Neo4j：6类节点、6类关系、Cypher关联分析
        ├── Matplotlib：8类统计分析图
        └── FAISS：TF-IDF + SVD 256维相似论文检索
                              ↓
                        Streamlit统一展示""",
    language="text",
)

st.markdown("## 技术模块分工")
modules = pd.DataFrame(
    [
        ["Python", "数据解析、清洗、统计、模型构建和服务编排"],
        ["MongoDB", "存储半结构化论文文档与作者画像，支持索引和聚合查询"],
        ["Neo4j", "存储作者、论文、学院、机构、关键词、期刊及其关系"],
        ["FAISS", "保存256维论文向量并执行精确内积相似搜索"],
        ["Matplotlib / Plotly", "静态统计图与交互式合作网络展示"],
        ["Streamlit", "统一网站入口和交互页面"],
    ],
    columns=["技术", "作用"],
)
st.dataframe(modules, width="stretch", hide_index=True)

st.markdown("## 项目规模")
columns = st.columns(6)
values = [
    ("论文", metrics["paper_count"]),
    ("作者", metrics["author_count"]),
    ("学院", metrics["school_count"]),
    ("关键词节点", metrics["keyword_node_count"]),
    ("合作关系", metrics["cooperation_relationship_count"]),
    ("向量维度", metrics["vector_dimension"]),
]
for column, (label, value) in zip(columns, values):
    column.metric(label, f"{value:,}" if isinstance(value, int) else value)

st.markdown("## 关键问题与解决方法")
issues = pd.DataFrame(
    [
        ["依赖下载中断", "pip出现IncompleteRead", "切换镜像源、增加超时与重试并禁用缓存"],
        ["MongoDB全文索引失败", "language字段被误作文本索引语言覆盖字段", "设置language_override为独立字段"],
        ["Neo4j最短路径语法不兼容", "shortestPath不支持2作为最小跳数", "改用Cypher 25的SHORTEST量化关系语法"],
        ["语义模型部署成本高", "深度模型依赖大且网络不稳定", "采用TF-IDF + TruncatedSVD + FAISS的离线方案"],
    ],
    columns=["问题", "原因", "解决方法"],
)
st.dataframe(issues, width="stretch", hide_index=True)

st.markdown("## 运行文件检查")
required = {
    "清洗论文": "data/processed/papers_clean.json",
    "清洗作者": "data/processed/authors_clean.json",
    "统计图表": "outputs/charts/01_yearly_publication_trend.png",
    "MongoDB汇总": "outputs/mongodb/import_summary.json",
    "Neo4j汇总": "outputs/neo4j/graph_import_summary.json",
    "FAISS索引": "outputs/faiss/papers.index",
}
status = runtime_file_status(ROOT_DIR, required)
st.dataframe(pd.DataFrame(status), width="stretch", hide_index=True)

st.warning("`.env` 文件包含 Neo4j 密码，不应放入报告截图或公开提交；提交代码时可附 `.env.example`，不要公开真实密码。")
