import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Analysis Report | Data Analysis Dashboard",
    page_icon="📄",
    layout="wide"
)


# ============================================================
# DARK THEME
# ============================================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

h1, h2, h3, h4 {
    color: #F8FAFC !important;
}

p, label {
    color: #CBD5E1 !important;
}

div[data-testid="stMetric"] {
    background-color: #1E293B !important;
    border: 1px solid #334155 !important;
    border-radius: 12px !important;
    padding: 18px !important;
}

div[data-testid="stMetric"] label {
    color: #94A3B8 !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #F8FAFC !important;
}

div[data-baseweb="select"] > div {
    background-color: #1E293B !important;
    border-color: #475569 !important;
}

div[data-baseweb="select"] * {
    color: #F8FAFC !important;
}

.stButton > button {
    background-color: #1E293B !important;
    color: #F8FAFC !important;
    border: 1px solid #475569 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}

.stButton > button:hover {
    background-color: #334155 !important;
}

.stDownloadButton > button {
    background-color: #1E293B !important;
    color: #F8FAFC !important;
    border: 1px solid #475569 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
    overflow: hidden !important;
}

hr {
    border-color: #334155 !important;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# CHECK DATASET
# ============================================================

if "uploaded_df" not in st.session_state:

    st.title("📄 Analysis Report")

    st.info(
        "Please upload a CSV file from the sidebar first."
    )

    st.stop()


# ============================================================
# LOAD DATASET
# ============================================================

df = st.session_state["uploaded_df"].copy()

df.columns = (
    df.columns
    .astype(str)
    .str.strip()
)


# ============================================================
# COLUMN DETECTION
# ============================================================

numeric_columns = df.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = df.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()


# ============================================================
# BASIC INFORMATION
# ============================================================

file_name = st.session_state.get(
    "uploaded_file_name",
    "Uploaded CSV"
)

total_rows = len(df)

total_columns = len(df.columns)

missing_values = int(
    df.isnull().sum().sum()
)

duplicate_rows = int(
    df.duplicated().sum()
)

numeric_count = len(
    numeric_columns
)

categorical_count = len(
    categorical_columns
)


# ============================================================
# HEADER
# ============================================================

st.title("📄 Automated Data Analysis Report")

st.write(
    "Generate an automatic summary of your uploaded dataset, "
    "including data quality, statistics, correlations, "
    "and important observations."
)

st.caption(
    f"Dataset: **{file_name}**"
)

st.caption(
    f"Report generated: "
    f"{datetime.now().strftime('%d %B %Y, %I:%M %p')}"
)


# ============================================================
# EXECUTIVE SUMMARY
# ============================================================

st.divider()

st.header("📊 Executive Summary")

summary_col1, summary_col2, summary_col3, summary_col4 = (
    st.columns(4)
)

with summary_col1:

    st.metric(
        "Rows",
        f"{total_rows:,}"
    )

with summary_col2:

    st.metric(
        "Columns",
        f"{total_columns:,}"
    )

with summary_col3:

    st.metric(
        "Missing Values",
        f"{missing_values:,}"
    )

with summary_col4:

    st.metric(
        "Duplicate Rows",
        f"{duplicate_rows:,}"
    )


# ============================================================
# DATASET INFORMATION
# ============================================================

st.divider()

st.header("📁 Dataset Information")

info_col1, info_col2 = st.columns(2)

with info_col1:

    st.markdown(
        f"""
        **File Name:** {file_name}

        **Number of Rows:** {total_rows:,}

        **Number of Columns:** {total_columns:,}

        **Numerical Columns:** {numeric_count:,}

        **Categorical Columns:** {categorical_count:,}
        """
    )

with info_col2:

    st.markdown(
        """
        **Dataset Structure**

        The dataset contains numerical and/or categorical
        variables that can be explored using the dashboard's
        EDA, visualization, and machine learning modules.
        """
    )


# ============================================================
# DATA QUALITY
# ============================================================

st.divider()

st.header("🔍 Data Quality Assessment")


quality_col1, quality_col2, quality_col3 = st.columns(3)


with quality_col1:

    if missing_values == 0:

        st.success(
            "✅ No missing values detected"
        )

    else:

        st.warning(
            f"⚠️ {missing_values:,} missing values detected"
        )


with quality_col2:

    if duplicate_rows == 0:

        st.success(
            "✅ No duplicate rows detected"
        )

    else:

        st.warning(
            f"⚠️ {duplicate_rows:,} duplicate rows detected"
        )


with quality_col3:

    if total_rows > 0 and total_columns > 0:

        st.success(
            "✅ Dataset successfully loaded"
        )

    else:

        st.error(
            "❌ Dataset appears to be empty"
        )


# ============================================================
# MISSING VALUE ANALYSIS
# ============================================================

st.subheader("Missing Value Analysis")

missing_df = pd.DataFrame({
    "Column": df.columns,
    "Missing Values": [
        int(df[column].isnull().sum())
        for column in df.columns
    ],
    "Missing Percentage": [
        round(
            df[column].isnull().mean() * 100,
            2
        )
        for column in df.columns
    ]
})

missing_df = missing_df.sort_values(
    "Missing Values",
    ascending=False
)

st.dataframe(
    missing_df,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# DUPLICATE ANALYSIS
# ============================================================

if duplicate_rows > 0:

    st.subheader("Duplicate Row Analysis")

    st.write(
        f"The dataset contains **{duplicate_rows:,} "
        f"duplicate rows**."
    )

else:

    st.subheader("Duplicate Row Analysis")

    st.write(
        "No duplicate rows were detected in the dataset."
    )


# ============================================================
# COLUMN INFORMATION
# ============================================================

st.divider()

st.header("🧱 Column Information")

column_information = pd.DataFrame({
    "Column": df.columns,
    "Data Type": [
        str(df[column].dtype)
        for column in df.columns
    ],
    "Non-Null Values": [
        int(df[column].notnull().sum())
        for column in df.columns
    ],
    "Missing Values": [
        int(df[column].isnull().sum())
        for column in df.columns
    ],
    "Unique Values": [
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
# STATISTICAL SUMMARY
# ============================================================

st.divider()

st.header("📈 Statistical Summary")

if numeric_columns:

    statistical_summary = df[
        numeric_columns
    ].describe().T

    statistical_summary = statistical_summary.rename(
        columns={
            "count": "Count",
            "mean": "Mean",
            "std": "Standard Deviation",
            "min": "Minimum",
            "25%": "Q1",
            "50%": "Median",
            "75%": "Q3",
            "max": "Maximum"
        }
    )

    statistical_summary = statistical_summary.round(3)

    st.dataframe(
        statistical_summary,
        use_container_width=True
    )

else:

    st.info(
        "No numerical columns are available for "
        "statistical analysis."
    )


# ============================================================
# CATEGORICAL SUMMARY
# ============================================================

st.divider()

st.header("🏷️ Categorical Summary")

if categorical_columns:

    categorical_summary = []

    for column in categorical_columns:

        mode_value = df[column].mode()

        if not mode_value.empty:

            most_frequent = str(
                mode_value.iloc[0]
            )

            frequency = int(
                df[column].value_counts().iloc[0]
            )

        else:

            most_frequent = "N/A"
            frequency = 0

        categorical_summary.append({
            "Column": column,
            "Unique Values": int(
                df[column].nunique(dropna=True)
            ),
            "Most Frequent": most_frequent,
            "Frequency": frequency
        })

    categorical_summary_df = pd.DataFrame(
        categorical_summary
    )

    st.dataframe(
        categorical_summary_df,
        use_container_width=True,
        hide_index=True
    )

else:

    st.info(
        "No categorical columns were detected."
    )


# ============================================================
# CORRELATION ANALYSIS
# ============================================================

st.divider()

st.header("🔗 Correlation Analysis")

if len(numeric_columns) >= 2:

    correlation_matrix = df[
        numeric_columns
    ].corr()

    correlation_matrix = correlation_matrix.round(3)

    st.dataframe(
        correlation_matrix,
        use_container_width=True
    )

    # ----------------------------------------
    # Find strongest correlation
    # ----------------------------------------

    correlation_pairs = []

    for i in range(
        len(numeric_columns)
    ):

        for j in range(
            i + 1,
            len(numeric_columns)
        ):

            column_1 = numeric_columns[i]

            column_2 = numeric_columns[j]

            correlation_value = (
                correlation_matrix.loc[
                    column_1,
                    column_2
                ]
            )

            if pd.notna(correlation_value):

                correlation_pairs.append({
                    "Variable 1": column_1,
                    "Variable 2": column_2,
                    "Correlation": correlation_value,
                    "Absolute Correlation": abs(
                        correlation_value
                    )
                })

    if correlation_pairs:

        correlation_pairs_df = pd.DataFrame(
            correlation_pairs
        )

        strongest = correlation_pairs_df.loc[
            correlation_pairs_df[
                "Absolute Correlation"
            ].idxmax()
        ]

        st.info(
            f"🔗 Strongest relationship detected between "
            f"**{strongest['Variable 1']}** and "
            f"**{strongest['Variable 2']}** "
            f"with correlation "
            f"**{strongest['Correlation']:.3f}**."
        )

else:

    st.info(
        "At least two numerical columns are required "
        "for correlation analysis."
    )


# ============================================================
# AUTOMATIC INSIGHTS
# ============================================================

st.divider()

st.header("💡 Automatic Dataset Insights")

insights = []


# ----------------------------------------
# Dataset size
# ----------------------------------------

insights.append(
    f"The dataset contains **{total_rows:,} rows** "
    f"and **{total_columns:,} columns**."
)


# ----------------------------------------
# Numerical / categorical structure
# ----------------------------------------

if numeric_count > 0:

    insights.append(
        f"The dataset contains **{numeric_count} "
        f"numerical column(s)** suitable for "
        f"statistical analysis."
    )

if categorical_count > 0:

    insights.append(
        f"The dataset contains **{categorical_count} "
        f"categorical column(s)** suitable for "
        f"category-based analysis."
    )


# ----------------------------------------
# Missing values
# ----------------------------------------

if missing_values == 0:

    insights.append(
        "No missing values were detected, so the "
        "dataset is complete with respect to null values."
    )

else:

    highest_missing_column = missing_df.iloc[0]

    insights.append(
        f"**{highest_missing_column['Column']}** has "
        f"the highest number of missing values with "
        f"**{int(highest_missing_column['Missing Values'])}** "
        f"missing entries "
        f"({highest_missing_column['Missing Percentage']:.2f}%)."
    )


# ----------------------------------------
# Duplicate values
# ----------------------------------------

if duplicate_rows == 0:

    insights.append(
        "No duplicate rows were detected."
    )

else:

    duplicate_percentage = (
        duplicate_rows / total_rows * 100
        if total_rows > 0
        else 0
    )

    insights.append(
        f"The dataset contains **{duplicate_rows:,} "
        f"duplicate rows**, representing approximately "
        f"**{duplicate_percentage:.2f}%** of the dataset."
    )


# ----------------------------------------
# Numerical insights
# ----------------------------------------

if numeric_columns:

    for column in numeric_columns:

        series = df[column].dropna()

        if series.empty:

            continue

        minimum = series.min()

        maximum = series.max()

        mean_value = series.mean()

        median_value = series.median()

        insights.append(
            f"**{column}** ranges from "
            f"**{minimum:,.2f}** to **{maximum:,.2f}**, "
            f"with a mean of **{mean_value:,.2f}** "
            f"and median of **{median_value:,.2f}**."
        )

        # Limit automatic insights
        if len(insights) >= 10:

            break


# ----------------------------------------
# Display insights
# ----------------------------------------

for index, insight in enumerate(
    insights,
    start=1
):

    st.markdown(
        f"**{index}.** {insight}"
    )


# ============================================================
# DATA PREVIEW
# ============================================================

st.divider()

st.header("👀 Dataset Preview")

st.dataframe(
    df.head(10),
    use_container_width=True,
    hide_index=True
)


# ============================================================
# EXPORT REPORT DATA
# ============================================================

st.divider()

st.header("📥 Export Report")


# ============================================================
# CREATE TEXT REPORT
# ============================================================

report_lines = []

report_lines.append(
    "DATA ANALYSIS REPORT"
)

report_lines.append(
    "=" * 60
)

report_lines.append(
    f"Dataset: {file_name}"
)

report_lines.append(
    f"Generated: "
    f"{datetime.now().strftime('%d %B %Y, %I:%M %p')}"
)

report_lines.append("")


# ----------------------------------------
# Dataset information
# ----------------------------------------

report_lines.append(
    "DATASET INFORMATION"
)

report_lines.append(
    "-" * 40
)

report_lines.append(
    f"Rows: {total_rows:,}"
)

report_lines.append(
    f"Columns: {total_columns:,}"
)

report_lines.append(
    f"Numerical Columns: {numeric_count}"
)

report_lines.append(
    f"Categorical Columns: {categorical_count}"
)

report_lines.append("")


# ----------------------------------------
# Data quality
# ----------------------------------------

report_lines.append(
    "DATA QUALITY"
)

report_lines.append(
    "-" * 40
)

report_lines.append(
    f"Missing Values: {missing_values:,}"
)

report_lines.append(
    f"Duplicate Rows: {duplicate_rows:,}"
)

report_lines.append("")


# ----------------------------------------
# Columns
# ----------------------------------------

report_lines.append(
    "COLUMN INFORMATION"
)

report_lines.append(
    "-" * 40
)

for column in df.columns:

    report_lines.append(
        f"{column}: "
        f"{df[column].dtype}, "
        f"Unique={df[column].nunique(dropna=True)}, "
        f"Missing={df[column].isnull().sum()}"
    )

report_lines.append("")


# ----------------------------------------
# Statistical summary
# ----------------------------------------

if numeric_columns:

    report_lines.append(
        "STATISTICAL SUMMARY"
    )

    report_lines.append(
        "-" * 40
    )

    for column in numeric_columns:

        series = df[column].dropna()

        if series.empty:

            continue

        report_lines.append(
            f"{column}: "
            f"Mean={series.mean():.3f}, "
            f"Median={series.median():.3f}, "
            f"Min={series.min():.3f}, "
            f"Max={series.max():.3f}, "
            f"Std={series.std():.3f}"
        )

    report_lines.append("")


# ----------------------------------------
# Insights
# ----------------------------------------

report_lines.append(
    "AUTOMATIC INSIGHTS"
)

report_lines.append(
    "-" * 40
)

for index, insight in enumerate(
    insights,
    start=1
):

    # Remove markdown formatting for TXT
    clean_insight = (
        insight
        .replace("**", "")
    )

    report_lines.append(
        f"{index}. {clean_insight}"
    )


report_text = "\n".join(
    report_lines
)


# ============================================================
# DOWNLOAD BUTTONS
# ============================================================

download_col1, download_col2 = st.columns(2)

with download_col1:

    st.download_button(
        label="📄 Download Text Report",
        data=report_text,
        file_name="data_analysis_report.txt",
        mime="text/plain",
        use_container_width=True
    )


with download_col2:

    st.download_button(
        label="📊 Download Dataset",
        data=df.to_csv(
            index=False
        ),
        file_name="analyzed_dataset.csv",
        mime="text/csv",
        use_container_width=True
    )


# ============================================================
# FINAL MESSAGE
# ============================================================

st.divider()

st.success(
    "✅ Analysis report generated successfully."
)

st.caption(
    "Use the Overview, EDA, Visualizations, and "
    "Machine Learning pages for deeper analysis."
)