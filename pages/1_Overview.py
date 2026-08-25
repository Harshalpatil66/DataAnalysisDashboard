import streamlit as st
import pandas as pd


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Overview | Data Analysis Dashboard",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# PAGE THEME
# ============================================================

st.markdown("""
<style>

/* Main page */
.stApp {
    background-color: #0B1120;
}

/* Main content width */
.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* Headings */
h1, h2, h3, h4 {
    color: #F8FAFC !important;
}

/* Normal text */
p {
    color: #CBD5E1 !important;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #1E293B !important;
    border: 1px solid #334155 !important;
    border-radius: 12px !important;
    padding: 18px !important;
    box-shadow: 0 4px 12px rgba(0,0,0,0.15);
}

div[data-testid="stMetric"] label {
    color: #94A3B8 !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #F8FAFC !important;
}

/* Dataframes */
div[data-testid="stDataFrame"] {
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
    overflow: hidden;
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 10px !important;
}

/* Divider */
hr {
    border-color: #334155 !important;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# CHECK DATASET
# ============================================================

if "uploaded_df" not in st.session_state:

    st.title("📊 Dataset Overview")

    st.info(
        "Please upload a CSV file from the sidebar first."
    )

    st.stop()


# ============================================================
# GET DATASET
# ============================================================

df = st.session_state["uploaded_df"].copy()

# Clean column names
df.columns = (
    df.columns
    .astype(str)
    .str.strip()
)


# ============================================================
# DATASET ANALYSIS
# ============================================================

total_rows = len(df)

total_columns = len(df.columns)

numeric_columns = df.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = df.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

missing_values = int(
    df.isnull().sum().sum()
)

duplicate_rows = int(
    df.duplicated().sum()
)


# ============================================================
# HEADER
# ============================================================

st.title("📊 Dataset Overview")

st.write(
    "Get a quick understanding of your uploaded dataset "
    "before performing detailed analysis and machine learning."
)


# ============================================================
# DATASET STATUS
# ============================================================

if missing_values == 0 and duplicate_rows == 0:

    st.success(
        "✅ Dataset is clean and ready for analysis. "
        "No missing values or duplicate rows were detected."
    )

elif missing_values > 0 and duplicate_rows > 0:

    st.warning(
        f"⚠️ Dataset contains {missing_values:,} missing values "
        f"and {duplicate_rows:,} duplicate rows."
    )

elif missing_values > 0:

    st.warning(
        f"⚠️ Dataset contains {missing_values:,} missing values."
    )

else:

    st.warning(
        f"⚠️ Dataset contains {duplicate_rows:,} duplicate rows."
    )


# ============================================================
# KPI CARDS
# ============================================================

st.subheader("📌 Dataset Summary")

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        label="Total Rows",
        value=f"{total_rows:,}"
    )

with col2:

    st.metric(
        label="Total Columns",
        value=f"{total_columns:,}"
    )

with col3:

    st.metric(
        label="Numerical Columns",
        value=f"{len(numeric_columns):,}"
    )

with col4:

    st.metric(
        label="Categorical Columns",
        value=f"{len(categorical_columns):,}"
    )


# ============================================================
# DATA QUALITY
# ============================================================

st.subheader("🔎 Data Quality")

quality_col1, quality_col2, quality_col3 = st.columns(3)

with quality_col1:

    if missing_values == 0:

        st.success("✅ No Missing Values")

    else:

        st.warning(
            f"⚠️ {missing_values:,} Missing Values"
        )


with quality_col2:

    if duplicate_rows == 0:

        st.success("✅ No Duplicate Rows")

    else:

        st.warning(
            f"⚠️ {duplicate_rows:,} Duplicate Rows"
        )


with quality_col3:

    if total_rows > 0 and total_columns > 0:

        st.success(
            "✅ Dataset Loaded Successfully"
        )

    else:

        st.error(
            "❌ Dataset is empty"
        )


# ============================================================
# COLUMN TYPES
# ============================================================

st.subheader("🔢 Column Types")

type_col1, type_col2 = st.columns(2)

with type_col1:

    st.markdown("### Numerical Columns")

    if numeric_columns:

        for column in numeric_columns:

            st.markdown(
                f"- `{column}`"
            )

    else:

        st.info(
            "No numerical columns detected."
        )


with type_col2:

    st.markdown("### Categorical Columns")

    if categorical_columns:

        for column in categorical_columns:

            st.markdown(
                f"- `{column}`"
            )

    else:

        st.info(
            "No categorical columns detected."
        )


# ============================================================
# DATASET PREVIEW
# ============================================================

st.subheader("👀 Dataset Preview")

st.caption(
    "Showing the first 10 rows of your uploaded dataset."
)

st.dataframe(
    df.head(10),
    use_container_width=True,
    hide_index=True
)


# ============================================================
# COLUMN INFORMATION
# ============================================================

st.subheader("📋 Column Information")

column_information = pd.DataFrame({

    "Column":
        df.columns,

    "Data Type":
        [str(dtype) for dtype in df.dtypes],

    "Non-Null Values":
        [
            int(df[column].notna().sum())
            for column in df.columns
        ],

    "Missing Values":
        [
            int(df[column].isna().sum())
            for column in df.columns
        ],

    "Unique Values":
        [
            int(df[column].nunique(dropna=True))
            for column in df.columns
        ]

})

st.dataframe(
    column_information,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# NUMERICAL STATISTICS
# ============================================================

if numeric_columns:

    st.subheader("📈 Numerical Statistics")

    numerical_summary = (
        df[numeric_columns]
        .describe()
        .T
        .round(2)
    )

    st.dataframe(
        numerical_summary,
        use_container_width=True
    )


# ============================================================
# QUICK INSIGHTS
# ============================================================

st.subheader("💡 Quick Insights")

insight_col1, insight_col2 = st.columns(2)


with insight_col1:

    st.markdown(
        f"""
        **Dataset Size**

        Your dataset contains **{total_rows:,} rows**
        and **{total_columns:,} columns**.

        **Numerical Data**

        The dataset contains
        **{len(numeric_columns)} numerical columns**.
        """
    )


with insight_col2:

    st.markdown(
        f"""
        **Categorical Data**

        The dataset contains
        **{len(categorical_columns)} categorical columns**.

        **Data Quality**

        There are **{missing_values:,} missing values**
        and **{duplicate_rows:,} duplicate rows**.
        """
    )


# ============================================================
# RECOMMENDED WORKFLOW
# ============================================================

st.divider()

st.subheader("🚀 Recommended Workflow")

workflow_col1, workflow_col2, workflow_col3, workflow_col4 = st.columns(4)

with workflow_col1:

    st.markdown(
        """
        ### 🔍 EDA

        Understand statistics, missing values,
        correlations, and automatic insights.
        """
    )

with workflow_col2:

    st.markdown(
        """
        ### 📈 Visualizations

        Create charts and discover patterns
        and relationships in your data.
        """
    )

with workflow_col3:

    st.markdown(
        """
        ### 🤖 Machine Learning

        Train regression or classification
        models when suitable.
        """
    )

with workflow_col4:

    st.markdown(
        """
        ### 🏆 Comparison

        Compare model performance and
        identify the better-performing model.
        """
    )