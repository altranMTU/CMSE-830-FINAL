"""Combined CMSE 830 midterm and final project dashboard."""
import streamlit as st

st.set_page_config(page_title="F1 Pit Strategy Lab", layout="wide")
page = st.sidebar.radio("Project section", ["Final: predictions and strategy", "Midterm: historical race explorer"])
if page.startswith("Final"):
    from final_dashboard import render
else:
    from race_explorer import render
render()
