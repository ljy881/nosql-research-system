from pathlib import Path


def test_streamlit_package_contains_required_pages():
    root = Path(__file__).resolve().parents[1]
    required = [
        root / "app.py",
        root / "pages" / "1_统计分析.py",
        root / "pages" / "2_学者查询.py",
        root / "pages" / "3_知识图谱.py",
        root / "pages" / "4_向量检索.py",
        root / "pages" / "5_系统说明.py",
        root / "scripts" / "10_check_web_app.py",
        root / "run_app.bat",
    ]
    assert all(path.exists() for path in required)
