from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.local_repository import LocalRepository
from src.web_services import build_collaboration_network, collaboration_figure
from src.web_ui import configure_page, hero


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"
configure_page("知识图谱", "🕸️")
hero("知识图谱与关联分析", "利用 Neo4j 图模型对应的实体关系，实时分析作者合作、关键词关联、学院科研规模和最短合作路径。")


@st.cache_resource(show_spinner="正在构建本地图关系索引……")
def load_repository() -> LocalRepository:
    return LocalRepository.from_directory(DATA_DIR)


repo = load_repository()
st.success("图数据已就绪：公网部署版依据清洗后的论文与作者关系实时计算，无需老师本机启动 Neo4j。")

tab_collaboration, tab_keyword, tab_school, tab_path = st.tabs(
    ["作者合作网络", "关键词关联", "学院科研规模", "最短合作路径"]
)

with tab_collaboration:
    left, right = st.columns([3, 1])
    with left:
        author = st.text_input("作者名称", value="Liu, Bo", key="graph-author")
    with right:
        limit = st.slider("合作作者数量", 5, 30, 15)
    rows = repo.top_collaborators(author, limit)
    if rows:
        graph = build_collaboration_network(rows)
        st.plotly_chart(
            collaboration_figure(graph, f"{author} 的主要合作网络"),
            width="stretch",
        )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.info("没有查询到合作关系。")

with tab_keyword:
    keyword = st.text_input("关键词", value="Deep Learning", key="graph-keyword")
    core_rows = repo.keyword_core(keyword, 15)
    paper_rows = repo.keyword_papers(keyword, 10)
    left, right = st.columns(2)
    with left:
        st.subheader("核心学者")
        if core_rows:
            st.dataframe(pd.DataFrame(core_rows), width="stretch", hide_index=True)
        else:
            st.info("没有找到完全匹配的关键词。")
    with right:
        st.subheader("代表论文")
        if paper_rows:
            st.dataframe(pd.DataFrame(paper_rows), width="stretch", hide_index=True)
        else:
            st.info("没有找到关联论文。")

with tab_school:
    rows = repo.school_output(18)
    dataframe = pd.DataFrame(rows)
    if not dataframe.empty:
        st.bar_chart(dataframe.set_index("school")["paper_count"])
        st.dataframe(dataframe, width="stretch", hide_index=True)
    st.caption("此处按“学院 ← 作者 → 论文”关系计算学院关联科研产出，与论文主学院字段统计口径不同。")

with tab_path:
    col1, col2 = st.columns(2)
    with col1:
        source = st.text_input("起点作者", value="Liu, Bo")
    with col2:
        target = st.text_input("终点作者（可留空）", value="Xiong, Xiaoming")
    if st.button("计算最短合作路径", type="primary"):
        result = repo.shortest_path(source, target, max_hops=6)
        if result:
            path = result["author_path"]
            st.metric("路径跳数", result["hops"])
            st.markdown("### " + "　→　".join(path))
            path_rows = [
                {"author": left, "coauthor": right, "paper_count": 1}
                for left, right in zip(path, path[1:])
            ]
            graph = build_collaboration_network(path_rows)
            st.plotly_chart(
                collaboration_figure(graph, "最短合作路径"),
                width="stretch",
            )
        else:
            st.warning("未找到满足条件的合作路径，请检查作者英文名。")
