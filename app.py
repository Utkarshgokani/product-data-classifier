import streamlit as st
from main import load_data, process_data

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(page_title="Product Classifier", layout="wide")

st.title("🛍 Product Data Classification System")
st.caption("Backend + Frontend Architecture")

# -------------------------------
# LOAD + PROCESS DATA
# -------------------------------
@st.cache_data
def get_data():
    df = load_data()
    df = process_data(df)
    return df

df = get_data()

st.success("System running with backend + frontend ✅")

# -------------------------------
# DASHBOARD
# -------------------------------
st.subheader("📊 Dashboard")

col1, col2, col3 = st.columns(3)
col1.metric("Total Products", len(df))
col2.metric("Duplicates", int(df["is_duplicate"].sum()))
col3.metric("Categories", df["category"].nunique())

# -------------------------------
# DATA TABLE
# -------------------------------
st.subheader("🧠 Processed Data")
st.dataframe(df, use_container_width=True)

# -------------------------------
# CHARTS
# -------------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("📦 Category Distribution")
    st.bar_chart(df["category"].value_counts())

with col2:
    st.subheader("🤖 AI Quality")
    st.bar_chart(df["ai_quality"].value_counts())

# -------------------------------
# DUPLICATES
# -------------------------------
st.subheader("⚠ Duplicate Products")

duplicates = df[df["is_duplicate"] == True]

if len(duplicates) > 0:
    st.dataframe(duplicates, use_container_width=True)
else:
    st.success("No duplicate products found")