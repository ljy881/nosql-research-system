from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.local_repository import LocalRepository
from src.web_ui import configure_page, hero, render_tags


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"
configure_page("学者查询", "👤")
hero("学者查询与科研画像", "通过项目导出的 MongoDB 文档数据实时查询作者画像、研究主题和论文记录。")


@st.cache_resource(show_spinner="正在载入作者与论文数据……")
def load_repository() -> LocalRepository:
    return LocalRepository.from_directory(DATA_DIR)


repo = load_repository()
st.success("数据已就绪：当前页面使用 MongoDB 导出的结构化文档数据，可在公网环境独立运行。")

with st.expander("高产作者 Top 10", expanded=False):
    top_rows = repo.top_authors(10)
    columns = ["name", "paper_count", "citation_count", "research_age", "schools"]
    st.dataframe(
        pd.DataFrame(top_rows)[columns],
        width="stretch",
        hide_index=True,
        column_config={
            "name": "作者",
            "paper_count": "论文数",
            "citation_count": "累计被引",
            "research_age": "研究年限",
            "schools": "学院",
        },
    )

query = st.text_input("输入作者英文名", value="Liu, Bo", placeholder="例如：Liu, Bo")
search_clicked = st.button("查询作者", type="primary")

if search_clicked or query.strip():
    matches = repo.search_authors(query, 20)
    if not matches:
        st.warning("未找到匹配作者，请尝试姓氏、名字或英文全名的一部分。")
        st.stop()

    names = [item.get("name", "Unknown") for item in matches]
    selected_name = st.selectbox("匹配作者", names)
    profile = repo.author_profile(selected_name)
    if not profile:
        st.warning("作者画像不存在。")
        st.stop()

    st.markdown(f"## {selected_name}")
    metric_columns = st.columns(5)
    metric_columns[0].metric("论文数", int(profile.get("paper_count") or 0))
    metric_columns[1].metric("累计被引", int(profile.get("citation_count") or 0))
    metric_columns[2].metric("首次发文", profile.get("first_publication_year") or "Unknown")
    metric_columns[3].metric("最近发文", profile.get("last_publication_year") or "Unknown")
    metric_columns[4].metric("研究年限", int(profile.get("research_age") or 0))

    left, right = st.columns(2)
    with left:
        st.subheader("所属学院")
        render_tags(profile.get("schools"), "未识别学院")
        st.subheader("所属机构")
        render_tags(profile.get("institutions"), "未识别机构")
    with right:
        st.subheader("高频研究关键词")
        render_tags(profile.get("top_keywords"), "暂无关键词")
        st.subheader("主要发表来源")
        render_tags(profile.get("top_journals"), "暂无来源")

    st.subheader("论文列表")
    papers = repo.author_papers(selected_name, 100)
    if papers:
        table = pd.DataFrame(papers)
        preferred = ["year", "title", "journal", "citation_count", "paper_id", "doi"]
        columns = [column for column in preferred if column in table.columns]
        st.dataframe(
            table[columns],
            width="stretch",
            hide_index=True,
            column_config={
                "year": "年份",
                "title": "论文题目",
                "journal": "期刊/会议",
                "citation_count": "被引次数",
                "paper_id": "WOS ID",
                "doi": "DOI",
            },
        )
    else:
        st.info("该作者暂未关联到论文文档。")
