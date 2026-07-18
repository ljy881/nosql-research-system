from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.web_ui import configure_page, hero


ROOT_DIR = Path(__file__).resolve().parents[1]
configure_page("统计分析", "📊")
hero("统计分析与可视化", "基于 4916 篇清洗后论文生成的 8 类科研数据分析结果。")

CHARTS = [
    ("01_yearly_publication_trend.png", "年度发文趋势", "yearly_publications.csv", "观察科研产出随年份的变化及阶段性增长。"),
    ("02_yearly_citation_trend.png", "年度被引趋势", "yearly_citations.csv", "比较不同发表年份论文的累计被引表现。"),
    ("03_top_keywords.png", "高频关键词", "top_keywords.csv", "识别科研数据中的热点技术与主题。"),
    ("04_school_publications.png", "学院发文量", "top_schools.csv", "比较不同学院在样本数据中的论文产出。"),
    ("05_top_journals.png", "主要期刊与会议", "top_journals.csv", "分析论文集中发表的主要来源。"),
    ("06_top_authors.png", "高产作者", "top_authors.csv", "展示论文数量排名靠前的作者。"),
    ("07_top_research_areas.png", "主要研究领域", "top_research_areas.csv", "呈现Web of Science研究领域分布。"),
    ("08_academic_age_productivity.png", "学术年龄与产出", "academic_age_productivity.csv", "比较不同研究年限作者的平均发文表现。"),
]

tab_names = ["趋势分析", "主题与学院", "期刊与作者", "研究领域与学术年龄"]
tabs = st.tabs(tab_names)
for tab_index, tab in enumerate(tabs):
    with tab:
        left, right = st.columns(2)
        for column, chart in zip((left, right), CHARTS[tab_index * 2 : tab_index * 2 + 2]):
            image_name, title, table_name, description = chart
            image_path = ROOT_DIR / "outputs" / "charts" / image_name
            table_path = ROOT_DIR / "outputs" / "tables" / table_name
            with column:
                st.subheader(title)
                st.caption(description)
                if image_path.exists():
                    st.image(str(image_path), width="stretch")
                else:
                    st.warning(f"缺少图表文件：{image_path}")
                if table_path.exists():
                    with st.expander("查看图表源数据"):
                        dataframe = pd.read_csv(table_path)
                        st.dataframe(dataframe, width="stretch", hide_index=True)
                        st.download_button(
                            "下载 CSV",
                            table_path.read_bytes(),
                            file_name=table_name,
                            mime="text/csv",
                            key=f"download-{table_name}",
                        )

st.markdown("### 统计口径说明")
st.write(
    "年度、关键词、期刊和研究领域统计以清洗后论文为单位；学院统计依据论文地址字段中识别出的学院；"
    "学术年龄由作者首次发表年份至最近发表年份估算。"
)
