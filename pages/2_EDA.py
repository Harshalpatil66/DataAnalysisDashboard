import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="EDA | Data Analysis Dashboard",
    page_icon="🔍",
    layout="wide"
)


# ============================================================
# PAGE THEME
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

p {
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

div[data-testid="stDataFrame"] {
    border-radius: 10px !important;
    overflow: hidden;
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

    st.title("🔍 Exploratory Data Analysis")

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
# HEADER
# ============================================================

st.title("🔍 Exploratory Data Analysis")

st.write(
    "Explore the structure, quality, statistics, relationships, "
    "and important patterns in your dataset."
)


# ============================================================
# DATASET SUMMARY
# ============================================================

st.subheader("📊 Dataset Summary")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Rows",
        f"{len(df):,}"
    )

with col2:
    st.metric(
        "Columns",
        f"{len(df.columns):,}"
    )

with col3:
    st.metric(
        "Numerical",
        f"{len(numeric_columns):,}"
    )

with col4:
    st.metric(
        "Categorical",
        f"{len(categorical_columns):,}"
    )


# ============================================================
# MISSING VALUES
# ============================================================

st.subheader("🧹 Missing Value Analysis")

missing_df = pd.DataFrame({
    "Column": df.columns,
    "Missing Values": [
        int(df[column].isna().sum())
        for column in df.columns
    ],
    "Missing %": [
        round(
            df[column].isna().mean() * 100,
            2
        )
        for column in df.columns
    ]
})

st.dataframe(
    missing_df,
    use_container_width=True,
    hide_index=True
)

total_missing = int(
    df.isna().sum().sum()
)

if total_missing == 0:

    st.success(
        "✅ No missing values were detected."
    )

else:

    st.warning(
        f"⚠️ The dataset contains "
        f"{total_missing:,} missing values."
    )


# ============================================================
# DUPLICATE VALUES
# ============================================================

duplicate_count = int(
    df.duplicated().sum()
)

if duplicate_count == 0:

    st.success(
        "✅ No duplicate rows were detected."
    )

else:

    st.warning(
        f"⚠️ Found {duplicate_count:,} duplicate rows."
    )

# ============================================================
# STATISTICAL SUMMARY
# ============================================================

st.subheader("📈 Statistical Summary")

if numeric_columns:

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

    # --------------------------------------------------------
    # EXPORT STATISTICAL SUMMARY
    # --------------------------------------------------------

    st.subheader("📥 Export EDA Statistics")

    eda_csv = numerical_summary.to_csv().encode("utf-8")

    st.download_button(
        label="📥 Download EDA Statistics",
        data=eda_csv,
        file_name="eda_statistics.csv",
        mime="text/csv",
        key="download_eda_statistics"
    )

else:

    st.info(
        "No numerical columns are available "
        "for statistical analysis."
    )

# ============================================================
# CORRELATION HEATMAP
# ============================================================

st.subheader("🔥 Correlation Heatmap")

if len(numeric_columns) >= 2:

    correlation_matrix = df[
        numeric_columns
    ].corr()

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    image = ax.imshow(
        correlation_matrix,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    ax.set_xticks(
        range(len(numeric_columns))
    )

    ax.set_xticklabels(
        numeric_columns,
        rotation=45,
        ha="right"
    )

    ax.set_yticks(
        range(len(numeric_columns))
    )

    ax.set_yticklabels(
        numeric_columns
    )

    # Correlation values
    for i in range(
        len(numeric_columns)
    ):

        for j in range(
            len(numeric_columns)
        ):

            ax.text(
                j,
                i,
                f"{correlation_matrix.iloc[i, j]:.2f}",
                ha="center",
                va="center"
            )

    ax.set_title(
        "Correlation Between Numerical Variables"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Correlation"
    )

    st.pyplot(
        fig,
        use_container_width=True
    )

    st.caption(
        "Correlation ranges from -1 to +1. "
        "Values near +1 indicate a strong positive relationship, "
        "while values near -1 indicate a strong negative relationship."
    )

else:

    st.info(
        "At least two numerical columns are required "
        "to generate a correlation heatmap."
    )


# ============================================================
# NUMERIC COLUMN ANALYSIS
# ============================================================

st.subheader("🔢 Numerical Column Analysis")

if numeric_columns:

    selected_column = st.selectbox(
        "Select Numeric Column",
        numeric_columns
    )

    col1, col2, col3, col4 = st.columns(4)

    selected_data = df[
        selected_column
    ].dropna()

    with col1:

        st.metric(
            "Mean",
            f"{selected_data.mean():,.2f}"
        )

    with col2:

        st.metric(
            "Median",
            f"{selected_data.median():,.2f}"
        )

    with col3:

        st.metric(
            "Minimum",
            f"{selected_data.min():,.2f}"
        )

    with col4:

        st.metric(
            "Maximum",
            f"{selected_data.max():,.2f}"
        )

else:

    st.info(
        "No numerical columns found."
    )


# ============================================================
# AUTOMATIC INSIGHTS
# ============================================================

st.subheader("💡 Automatic Data Insights")

insights = []

rows = len(df)
columns = len(df.columns)


insights.append(
    f"Dataset contains **{rows:,} rows** "
    f"and **{columns:,} columns**."
)


if numeric_columns:

    insights.append(
        f"Found **{len(numeric_columns)} numerical columns**: "
        f"{', '.join(numeric_columns)}."
    )

else:

    insights.append(
        "No numerical columns were detected."
    )


if categorical_columns:

    insights.append(
        f"Found **{len(categorical_columns)} categorical columns**: "
        f"{', '.join(categorical_columns)}."
    )

else:

    insights.append(
        "No categorical columns were detected."
    )


if total_missing == 0:

    insights.append(
        "✅ No missing values were detected in the dataset."
    )

else:

    insights.append(
        f"⚠️ Dataset contains "
        f"**{total_missing:,} missing values**."
    )


if duplicate_count == 0:

    insights.append(
        "✅ No duplicate rows were detected."
    )

else:

    insights.append(
        f"⚠️ Found **{duplicate_count:,} duplicate rows**."
    )


# Numeric insights

for column in numeric_columns:

    series = df[column].dropna()

    if not series.empty:

        insights.append(
            f"**{column}** has an average of "
            f"**{series.mean():,.2f}**, with a minimum of "
            f"**{series.min():,.2f}** and maximum of "
            f"**{series.max():,.2f}**."
        )


# Categorical insights

for column in categorical_columns:

    unique_count = int(
        df[column].nunique(
            dropna=True
        )
    )

    insights.append(
        f"**{column}** contains "
        f"**{unique_count} unique categories**."
    )


for insight in insights:

    st.markdown(
        f"- {insight}"
    )


# ============================================================
# STRONGEST CORRELATION
# ============================================================

if len(numeric_columns) >= 2:

    correlation_matrix = df[
        numeric_columns
    ].corr()

    pairs = []

    for i in range(
        len(numeric_columns)
    ):

        for j in range(
            i + 1,
            len(numeric_columns)
        ):

            column_1 = numeric_columns[i]
            column_2 = numeric_columns[j]

            value = correlation_matrix.loc[
                column_1,
                column_2
            ]

            pairs.append({
                "Column 1": column_1,
                "Column 2": column_2,
                "Correlation": value
            })

    if pairs:

        correlation_df = pd.DataFrame(
            pairs
        )

        strongest_pair = correlation_df.loc[
            correlation_df["Correlation"]
            .abs()
            .idxmax()
        ]

        column_1 = strongest_pair["Column 1"]
        column_2 = strongest_pair["Column 2"]
        value = strongest_pair["Correlation"]

        st.subheader("💡 Strongest Correlation")

        if value >= 0.7:

            st.success(
                f"📈 **Strong positive relationship:** "
                f"{column_1} and {column_2} "
                f"have a correlation of **{value:.2f}**."
            )

        elif value <= -0.7:

            st.warning(
                f"📉 **Strong negative relationship:** "
                f"{column_1} and {column_2} "
                f"have a correlation of **{value:.2f}**."
            )

        elif abs(value) >= 0.3:

            st.info(
                f"🔎 **Moderate relationship:** "
                f"{column_1} and {column_2} "
                f"have a correlation of **{value:.2f}**."
            )

        else:

            st.info(
                f"🔎 **Weak relationship:** "
                f"{column_1} and {column_2} "
                f"have a correlation of **{value:.2f}**."
            )


# ============================================================
# END
# ============================================================

st.divider()

st.caption(
    "EDA automatically adapts to the columns and data types "
    "present in your uploaded CSV."
)