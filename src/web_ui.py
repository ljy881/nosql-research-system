from __future__ import annotations

from pathlib import Path
from typing import Any


def configure_page(title: str, icon: str) -> None:
    import streamlit as st

    st.set_page_config(
        page_title=f"{title}｜NoSQL科研数据分析系统",
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .stApp {background: linear-gradient(180deg, #f8fafc 0%, #ffffff 42%);}
        .block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1500px;}
        h1, h2, h3 {letter-spacing: -0.02em;}
        [data-testid="stMetric"] {background: white; border: 1px solid #e2e8f0;
            padding: 1rem; border-radius: 14px; box-shadow: 0 4px 18px rgba(15,23,42,.05);}
        .hero {padding: 1.6rem 1.8rem; border-radius: 20px;
            background: linear-gradient(135deg, #0f766e 0%, #0369a1 100%);
            color: white; margin-bottom: 1.2rem; box-shadow: 0 12px 30px rgba(3,105,161,.18);}
        .hero h1 {margin: 0 0 .45rem 0; color: white; font-size: 2.2rem;}
        .hero p {margin: 0; opacity: .92; font-size: 1.04rem;}
        .feature-card {background: white; border: 1px solid #e2e8f0; padding: 1.1rem 1.2rem;
            border-radius: 14px; min-height: 155px; box-shadow: 0 4px 18px rgba(15,23,42,.04);}
        .feature-card h3 {margin-top: 0; font-size: 1.05rem;}
        .status-ready {color: #047857; font-weight: 700;}
        .status-missing {color: #b91c1c; font-weight: 700;}
        .paper-card {background:white; border:1px solid #e2e8f0; border-left:5px solid #0f766e;
            padding:1rem 1.1rem; border-radius:12px; margin:.65rem 0;}
        .paper-title {font-size:1.03rem; font-weight:750; color:#0f172a; margin-bottom:.4rem;}
        .muted {color:#64748b; font-size:.9rem;}
        .tag {display:inline-block; padding:.18rem .5rem; margin:.12rem; border-radius:999px;
            background:#e0f2fe; color:#075985; font-size:.8rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero(title: str, subtitle: str) -> None:
    import streamlit as st

    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def render_tags(values: list[Any] | None, empty_text: str = "暂无") -> None:
    import streamlit as st

    items = [str(item) for item in (values or []) if str(item).strip()]
    if not items:
        st.caption(empty_text)
        return
    html = "".join(f'<span class="tag">{item}</span>' for item in items)
    st.markdown(html, unsafe_allow_html=True)


def root_dir() -> Path:
    return Path(__file__).resolve().parents[1]
