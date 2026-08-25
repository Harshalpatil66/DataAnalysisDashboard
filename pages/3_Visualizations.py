import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Visualizations | Data Analysis Dashboard",
    page_icon="📈",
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

hr {
    border-color: #334155 !important;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# CHECK DATASET
# ============================================================

if "uploaded_df" not in st.session_state:

    st.title("📈 Data Visualizations")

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

st.title("📈 Data Visualizations")

st.write(
    "Create charts dynamically from your uploaded dataset "
    "and explore distributions, comparisons, and relationships."
)


# ============================================================
# QUICK SUMMARY
# ============================================================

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
        "Numeric Columns",
        f"{len(numeric_columns):,}"
    )

with col4:

    st.metric(
        "Categorical Columns",
        f"{len(categorical_columns):,}"
    )


# ============================================================
# VISUALIZATION SELECTOR
# ============================================================

st.divider()

st.subheader("🎨 Select Visualization")

chart_type = st.selectbox(
    "Choose Chart Type",
    [
        "Bar Chart",
        "Line Chart",
        "Histogram",
        "Scatter Plot",
        "Pie Chart",
        "Box Plot",
        "Correlation Heatmap"
    ],
    key="visualization_chart_type"
)


# ============================================================
# BAR CHART
# ============================================================

if chart_type == "Bar Chart":

    st.subheader("📊 Bar Chart")

    if not numeric_columns:

        st.warning(
            "No numerical columns are available."
        )

    elif not categorical_columns:

        st.warning(
            "A categorical column is required for a "
            "Category vs Numerical bar chart."
        )

    else:

        col1, col2 = st.columns(2)

        with col1:

            category_column = st.selectbox(
                "Select Category Column",
                categorical_columns,
                key="bar_category_column"
            )

        with col2:

            value_column = st.selectbox(
                "Select Numerical Column",
                numeric_columns,
                key="bar_value_column"
            )

        bar_data = df[
            [category_column, value_column]
        ].dropna()

        # Limit categories for readability
        category_summary = (
            bar_data
            .groupby(category_column)[value_column]
            .mean()
            .sort_values(ascending=False)
            .head(15)
        )

        if category_summary.empty:

            st.warning(
                "No usable data is available for this chart."
            )

        else:

            fig, ax = plt.subplots(
                figsize=(10, 6)
            )

            ax.bar(
                category_summary.index.astype(str),
                category_summary.values
            )

            ax.set_title(
                f"Average {value_column} by {category_column}"
            )

            ax.set_xlabel(
                category_column
            )

            ax.set_ylabel(
                f"Average {value_column}"
            )

            ax.tick_params(
                axis="x",
                rotation=45
            )

            ax.grid(
                axis="y",
                alpha=0.25
            )

            st.pyplot(
                fig,
                use_container_width=True
            )

            export_data = category_summary.reset_index()

            export_data.columns = [
                category_column,
                f"Average {value_column}"
            ]

            st.download_button(
                label="📥 Download Bar Chart Data",
                data=export_data.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="bar_chart_data.csv",
                mime="text/csv",
                key="download_bar_data"
            )


# ============================================================
# LINE CHART
# ============================================================

elif chart_type == "Line Chart":

    st.subheader("📈 Line Chart")

    if len(numeric_columns) < 1:

        st.warning(
            "At least one numerical column is required "
            "for a line chart."
        )

    else:

        # ----------------------------------------------------
        # Select X and Y
        # ----------------------------------------------------

        col1, col2 = st.columns(2)

        with col1:

            x_column = st.selectbox(
                "Select X-Axis",
                df.columns.tolist(),
                key="line_x_column"
            )

        with col2:

            # Prefer a different numerical column for Y
            different_numeric_columns = [
                column
                for column in numeric_columns
                if column != x_column
            ]

            if different_numeric_columns:

                y_options = different_numeric_columns

            else:

                y_options = numeric_columns

            y_column = st.selectbox(
                "Select Y-Axis",
                y_options,
                key="line_y_column"
            )

        # ----------------------------------------------------
        # Same X and Y check
        # ----------------------------------------------------

        if x_column == y_column:

            st.info(
                f"X-Axis and Y-Axis are both **{x_column}**. "
                "Please select a different numerical column "
                "for the Y-Axis to create a meaningful line chart."
            )

        else:

            # ------------------------------------------------
            # Create data safely
            # ------------------------------------------------

            line_data = df.loc[
                :,
                [x_column, y_column]
            ].copy()

            # Drop missing values
            line_data = line_data.dropna()

            if line_data.empty:

                st.warning(
                    "No usable data is available for the "
                    "selected columns."
                )

            else:

                # ------------------------------------------------
                # Get columns by position
                # This avoids problems with duplicate column names
                # ------------------------------------------------

                x_series = line_data.iloc[:, 0]
                y_series = line_data.iloc[:, 1]

                # ------------------------------------------------
                # Convert Y-axis to numeric
                # ------------------------------------------------

                y_series = pd.to_numeric(
                    y_series,
                    errors="coerce"
                )

                # Remove rows where Y is not numeric
                valid_rows = y_series.notna()

                x_series = x_series.loc[
                    valid_rows
                ]

                y_series = y_series.loc[
                    valid_rows
                ]

                if len(y_series) == 0:

                    st.warning(
                        "The selected Y-Axis column does not "
                        "contain usable numerical values."
                    )

                else:

                    # ------------------------------------------------
                    # Prepare X-axis
                    # ------------------------------------------------

                    x_is_numeric = (
                        pd.api.types.is_numeric_dtype(
                            x_series
                        )
                    )

                    x_is_datetime = (
                        pd.api.types.is_datetime64_any_dtype(
                            x_series
                        )
                    )

                    # ------------------------------------------------
                    # Plot
                    # ------------------------------------------------

                    fig, ax = plt.subplots(
                        figsize=(10, 6)
                    )

                    if x_is_numeric:

                        ax.plot(
                            x_series.to_numpy(),
                            y_series.to_numpy(),
                            linewidth=2,
                            marker="o"
                        )

                    elif x_is_datetime:

                        ax.plot(
                            x_series,
                            y_series.to_numpy(),
                            linewidth=2,
                            marker="o"
                        )

                        fig.autofmt_xdate()

                    else:

                        # Convert categorical/text X values
                        # into simple strings
                        category_x = [
                            str(value)
                            for value in x_series.tolist()
                        ]

                        # Numeric positions for categories
                        positions = list(
                            range(
                                len(category_x)
                            )
                        )

                        ax.plot(
                            positions,
                            y_series.to_numpy(),
                            linewidth=2,
                            marker="o"
                        )

                        # --------------------------------------------
                        # X-axis labels
                        # --------------------------------------------

                        max_labels = 20

                        if len(category_x) <= max_labels:

                            ax.set_xticks(
                                positions
                            )

                            ax.set_xticklabels(
                                category_x,
                                rotation=45,
                                ha="right"
                            )

                        else:

                            step = max(
                                1,
                                len(category_x)
                                // max_labels
                            )

                            selected_positions = (
                                positions[::step]
                            )

                            selected_labels = (
                                category_x[::step]
                            )

                            ax.set_xticks(
                                selected_positions
                            )

                            ax.set_xticklabels(
                                selected_labels,
                                rotation=45,
                                ha="right"
                            )

                    # ------------------------------------------------
                    # Chart labels
                    # ------------------------------------------------

                    ax.set_title(
                        f"{y_column} over {x_column}"
                    )

                    ax.set_xlabel(
                        x_column
                    )

                    ax.set_ylabel(
                        y_column
                    )

                    ax.grid(
                        alpha=0.25
                    )

                    fig.tight_layout()

                    st.pyplot(
                        fig,
                        use_container_width=True
                    )

                    # ------------------------------------------------
                    # Correlation
                    # ------------------------------------------------

                    if (
                        x_is_numeric
                        and len(x_series) >= 2
                    ):

                        correlation = x_series.corr(
                            y_series
                        )

                        st.metric(
                            "Correlation",
                            f"{correlation:.3f}"
                        )

                    # ------------------------------------------------
                    # Data used
                    # ------------------------------------------------

                    st.subheader(
                        "👀 Line Chart Data"
                    )

                    display_data = pd.DataFrame({
                        x_column: x_series.values,
                        y_column: y_series.values
                    })

                    st.dataframe(
                        display_data.head(20),
                        use_container_width=True,
                        hide_index=True
                    )

                    # ------------------------------------------------
                    # Download
                    # ------------------------------------------------

                    st.download_button(
                        label="📥 Download Line Chart Data",
                        data=display_data.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="line_chart_data.csv",
                        mime="text/csv",
                        key="download_line_chart_data"
                    )

# ============================================================
# HISTOGRAM
# ============================================================

elif chart_type == "Histogram":

    st.subheader("📉 Distribution Histogram")

    if not numeric_columns:

        st.warning(
            "No numerical columns are available."
        )

    else:

        selected_column = st.selectbox(
            "Select Numerical Column",
            numeric_columns,
            key="histogram_column"
        )

        bins = st.slider(
            "Number of Bins",
            min_value=5,
            max_value=50,
            value=10,
            step=1,
            key="histogram_bins"
        )

        histogram_data = df[
            selected_column
        ].dropna()

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        ax.hist(
            histogram_data,
            bins=bins
        )

        ax.set_title(
            f"Distribution of {selected_column}"
        )

        ax.set_xlabel(
            selected_column
        )

        ax.set_ylabel(
            "Frequency"
        )

        ax.grid(
            axis="y",
            alpha=0.25
        )

        st.pyplot(
            fig,
            use_container_width=True
        )

        st.download_button(
            label="📥 Download Histogram Data",
            data=histogram_data.to_frame().to_csv(
                index=False
            ).encode("utf-8"),
            file_name="histogram_data.csv",
            mime="text/csv",
            key="download_histogram_data"
        )


# ============================================================
# SCATTER PLOT
# ============================================================

elif chart_type == "Scatter Plot":

    st.subheader("🔵 Scatter Plot")

    if len(numeric_columns) < 2:

        st.warning(
            "At least two numerical columns are required."
        )

    else:

        col1, col2 = st.columns(2)

        with col1:

            x_column = st.selectbox(
                "Select X-Axis",
                numeric_columns,
                key="scatter_x"
            )

        with col2:

            y_column = st.selectbox(
                "Select Y-Axis",
                numeric_columns,
                index=(
                    1 if len(numeric_columns) > 1
                    else 0
                ),
                key="scatter_y"
            )

        scatter_data = df[
            [x_column, y_column]
        ].dropna()

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        ax.scatter(
            scatter_data[x_column],
            scatter_data[y_column],
            alpha=0.7
        )

        ax.set_title(
            f"{y_column} vs {x_column}"
        )

        ax.set_xlabel(
            x_column
        )

        ax.set_ylabel(
            y_column
        )

        ax.grid(
            alpha=0.25
        )

        st.pyplot(
            fig,
            use_container_width=True
        )

        if len(scatter_data) >= 2:

            correlation = scatter_data[
                x_column
            ].corr(
                scatter_data[y_column]
            )

            st.metric(
                "Correlation",
                f"{correlation:.3f}"
            )

        st.download_button(
            label="📥 Download Scatter Data",
            data=scatter_data.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="scatter_data.csv",
            mime="text/csv",
            key="download_scatter_data"
        )


# ============================================================
# PIE CHART
# ============================================================

elif chart_type == "Pie Chart":

    st.subheader("🥧 Category Distribution")

    if not categorical_columns:

        st.warning(
            "No categorical columns are available."
        )

    else:

        selected_column = st.selectbox(
            "Select Categorical Column",
            categorical_columns,
            key="pie_column"
        )

        category_counts = (
            df[selected_column]
            .value_counts()
            .head(10)
        )

        if category_counts.empty:

            st.warning(
                "No usable categorical values were found."
            )

        else:

            fig, ax = plt.subplots(
                figsize=(8, 6)
            )

            ax.pie(
                category_counts.values,
                labels=category_counts.index.astype(str),
                autopct="%1.1f%%",
                startangle=90
            )

            ax.set_title(
                f"Distribution of {selected_column}"
            )

            st.pyplot(
                fig,
                use_container_width=True
            )

            st.caption(
                "Only the top 10 categories are displayed."
            )

            export_data = category_counts.reset_index()

            export_data.columns = [
                selected_column,
                "Count"
            ]

            st.download_button(
                label="📥 Download Pie Chart Data",
                data=export_data.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="pie_chart_data.csv",
                mime="text/csv",
                key="download_pie_data"
            )


# ============================================================
# BOX PLOT
# ============================================================

elif chart_type == "Box Plot":

    st.subheader("📦 Box Plot")

    if not numeric_columns:

        st.warning(
            "No numerical columns are available."
        )

    else:

        selected_column = st.selectbox(
            "Select Numerical Column",
            numeric_columns,
            key="box_column"
        )

        box_data = df[
            selected_column
        ].dropna()

        fig, ax = plt.subplots(
            figsize=(8, 6)
        )

        ax.boxplot(
            box_data
        )

        ax.set_title(
            f"Box Plot of {selected_column}"
        )

        ax.set_ylabel(
            selected_column
        )

        ax.grid(
            axis="y",
            alpha=0.25
        )

        st.pyplot(
            fig,
            use_container_width=True
        )

        st.info(
            "A box plot helps identify the median, "
            "spread, and potential outliers."
        )

        st.download_button(
            label="📥 Download Box Plot Data",
            data=box_data.to_frame().to_csv(
                index=False
            ).encode("utf-8"),
            file_name="box_plot_data.csv",
            mime="text/csv",
            key="download_box_data"
        )


# ============================================================
# CORRELATION HEATMAP
# ============================================================

elif chart_type == "Correlation Heatmap":

    st.subheader("🔥 Correlation Heatmap")

    if len(numeric_columns) < 2:

        st.warning(
            "At least two numerical columns are required."
        )

    else:

        correlation_matrix = df[
            numeric_columns
        ].corr()

        fig, ax = plt.subplots(
            figsize=(10, 7)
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

        st.download_button(
            label="📥 Download Correlation Matrix",
            data=correlation_matrix.to_csv().encode(
                "utf-8"
            ),
            file_name="correlation_matrix.csv",
            mime="text/csv",
            key="download_correlation_data"
        )

        st.caption(
            "Correlation ranges from -1 to +1. "
            "Values near +1 indicate a strong positive "
            "relationship, while values near -1 indicate "
            "a strong negative relationship."
        )


# ============================================================
# DATA PREVIEW
# ============================================================

st.divider()

st.subheader("👀 Dataset Preview")

st.dataframe(
    df.head(10),
    use_container_width=True,
    hide_index=True
)


# ============================================================
# VISUALIZATION GUIDE
# ============================================================

st.divider()

st.subheader("💡 Which Chart Should You Use?")

guide_col1, guide_col2, guide_col3 = st.columns(3)

with guide_col1:

    st.markdown(
        """
        **📊 Bar Chart**

        Compare a numerical value
        across different categories.
        """
    )

with guide_col2:

    st.markdown(
        """
        **📉 Histogram**

        Understand the distribution
        of numerical data.
        """
    )

with guide_col3:

    st.markdown(
        """
        **🔵 Scatter Plot**

        Find relationships between
        two numerical variables.
        """
    )

guide_col4, guide_col5, guide_col6 = st.columns(3)

with guide_col4:

    st.markdown(
        """
        **🥧 Pie Chart**

        Understand the proportion
        of different categories.
        """
    )

with guide_col5:

    st.markdown(
        """
        **📦 Box Plot**

        Analyze spread, median,
        and possible outliers.
        """
    )

with guide_col6:

    st.markdown(
        """
        **🔥 Correlation Heatmap**

        Find relationships between
        multiple numerical variables.
        """
    )


# ============================================================
# END
# ============================================================

st.divider()

st.caption(
    "Visualizations automatically adapt to the columns "
    "and data types in your uploaded dataset."
)