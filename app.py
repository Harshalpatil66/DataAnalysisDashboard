import streamlit as st
import pandas as pd
import time


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Data Analysis Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# PROFESSIONAL DARK DASHBOARD THEME
# ============================================================

st.markdown("""
<style>

/* ============================================================
   MAIN APPLICATION
   ============================================================ */

.stApp {
    background-color: #0B1120 !important;
    color: #F8FAFC !important;
}

.main {
    background-color: #0B1120 !important;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    padding-left: 3rem;
    padding-right: 3rem;
    max-width: 1500px;
}


/* ============================================================
   MAIN TEXT
   ============================================================ */

.main h1,
.main h2,
.main h3,
.main h4,
.main h5,
.main h6 {
    color: #F8FAFC !important;
}

.main p,
.main label,
.main span,
.main div {
    color: #E2E8F0;
}


/* ============================================================
   SIDEBAR
   ============================================================ */

section[data-testid="stSidebar"] {
    background-color: #111827 !important;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label {
    color: #F8FAFC !important;
}

section[data-testid="stSidebar"] hr {
    border-color: #334155 !important;
}


/* ============================================================
   SIDEBAR FILE UPLOADER
   ============================================================ */

section[data-testid="stSidebar"]
[data-testid="stFileUploader"] {
    background-color: #1E293B !important;
    border-radius: 10px !important;
    padding: 10px !important;
}

section[data-testid="stSidebar"]
[data-testid="stFileUploader"] label {
    color: #F8FAFC !important;
}

section[data-testid="stSidebar"]
[data-testid="stFileUploader"] small {
    color: #CBD5E1 !important;
}

section[data-testid="stSidebar"]
[data-testid="stFileUploader"] button {
    background-color: #F8FAFC !important;
    color: #0F172A !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 7px !important;
    font-weight: 600 !important;
    min-height: 38px !important;
}

/* Upload button text */
section[data-testid="stSidebar"]
[data-testid="stFileUploader"] button span {
    color: #0F172A !important;
}

/* Upload button icon */
section[data-testid="stSidebar"]
[data-testid="stFileUploader"] button svg {
    color: #0F172A !important;
    fill: #0F172A !important;
}


/* ============================================================
   METRIC CARDS
   ============================================================ */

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


/* ============================================================
   BUTTONS
   ============================================================ */

.stButton > button {
    background-color: #1E293B !important;
    color: #F8FAFC !important;
    border: 1px solid #475569 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    min-height: 42px !important;
}

.stButton > button:hover {
    background-color: #334155 !important;
    border-color: #64748B !important;
    color: #FFFFFF !important;
}


/* ============================================================
   SELECTBOX
   ============================================================ */

div[data-baseweb="select"] > div {
    background-color: #1E293B !important;
    border-color: #475569 !important;
}

div[data-baseweb="select"] * {
    color: #F8FAFC !important;
}


/* ============================================================
   INPUTS
   ============================================================ */

.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background-color: #1E293B !important;
    color: #F8FAFC !important;
    border: 1px solid #475569 !important;
}


/* ============================================================
   DATAFRAME
   ============================================================ */

div[data-testid="stDataFrame"] {
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
    overflow: hidden !important;
}


/* ============================================================
   ALERTS
   ============================================================ */

div[data-testid="stAlert"] {
    border-radius: 10px !important;
}


/* ============================================================
   DIVIDERS
   ============================================================ */

hr {
    border-color: #334155 !important;
}


/* ============================================================
   FILE DOWNLOAD
   ============================================================ */

.stDownloadButton > button {
    background-color: #1E293B !important;
    color: #F8FAFC !important;
    border: 1px solid #475569 !important;
    border-radius: 8px !important;
}


/* ============================================================
   SLIDERS
   ============================================================ */

.stSlider label {
    color: #F8FAFC !important;
}


/* ============================================================
   CHECKBOX
   ============================================================ */

.stCheckbox label {
    color: #F8FAFC !important;
}

/* ============================================================
   HIDE MAIN APP ENTRY FROM SIDEBAR
   ============================================================ */

section[data-testid="stSidebar"]
[data-testid="stSidebarNav"]
ul li:first-child {
    display: none !important;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# DATA LOADING FUNCTION
# ============================================================

def load_data(uploaded_file):
    """
    Read an uploaded CSV file and perform basic cleaning.
    """

    try:

        df = pd.read_csv(uploaded_file)

        # Remove completely empty rows
        df = df.dropna(how="all")

        # Remove completely empty columns
        df = df.dropna(axis=1, how="all")

        # Clean column names
        df.columns = (
            df.columns
            .astype(str)
            .str.strip()
        )

        return df

    except UnicodeDecodeError:

        try:

            uploaded_file.seek(0)

            df = pd.read_csv(
                uploaded_file,
                encoding="latin1"
            )

            df = df.dropna(how="all")
            df = df.dropna(axis=1, how="all")

            df.columns = (
                df.columns
                .astype(str)
                .str.strip()
            )

            return df

        except Exception as e:

            st.error(
                f"Unable to read the CSV file: {e}"
            )

            return None

    except Exception as e:

        st.error(
            f"Unable to read the CSV file: {e}"
        )

        return None


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    # ------------------------------------------
    # Dashboard Branding
    # ------------------------------------------

    # ============================================================
    # PROFESSIONAL DASHBOARD THEME
    # ============================================================

    st.markdown(
        """
        <style>

        /* ================================
        MAIN APPLICATION
        ================================ */

        .stApp {
            background-color: #F8FAFC;
        }

        .main .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            padding-left: 3rem;
            padding-right: 3rem;
            max-width: 1500px;
        }


        /* ================================
        HEADINGS
        ================================ */

        h1 {
            font-weight: 700;
            letter-spacing: -0.5px;
        }

        h2 {
            font-weight: 650;
        }

        h3 {
            font-weight: 600;
        }


        /* ================================
        SIDEBAR
        ================================ */

        section[data-testid="stSidebar"] {
            background-color: #0F172A !important;
        }

        /* Sidebar markdown text */
        section[data-testid="stSidebar"] .stMarkdown,
        section[data-testid="stSidebar"] .stMarkdown p,
        section[data-testid="stSidebar"] .stMarkdown h1,
        section[data-testid="stSidebar"] .stMarkdown h2,
        section[data-testid="stSidebar"] .stMarkdown h3 {
            color: #F8FAFC !important;
        }


        /* ================================
        SIDEBAR FILE UPLOADER
        ================================ */

        section[data-testid="stSidebar"]
        [data-testid="stFileUploader"] {
            background-color: #1E293B !important;
            border-radius: 12px !important;
            padding: 12px !important;
        }

        /* Upload label */
        section[data-testid="stSidebar"]
        [data-testid="stFileUploader"] label {
            color: #F8FAFC !important;
        }

        /* Upload description */
        section[data-testid="stSidebar"]
        [data-testid="stFileUploader"] small {
            color: #CBD5E1 !important;
        }

        /* Browse files button */
        section[data-testid="stSidebar"]
        [data-testid="stFileUploader"] button {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border: none !important;
            border-radius: 7px !important;
            font-weight: 600 !important;
        }

        section[data-testid="stSidebar"]
        [data-testid="stFileUploader"] button:hover {
            background-color: #E2E8F0 !important;
            color: #0F172A !important;
        }

        /* Uploaded filename */
        section[data-testid="stSidebar"]
        [data-testid="stFileUploader"] [data-testid="stFileUploaderFileName"] {
            color: #F8FAFC !important;
        }


        /* ================================
        SIDEBAR DIVIDERS
        ================================ */

        section[data-testid="stSidebar"] hr {
            border-color: #334155 !important;
        }


        /* ================================
        SIDEBAR SUCCESS / INFO
        ================================ */

        section[data-testid="stSidebar"]
        [data-testid="stAlert"] {
            color: #F8FAFC !important;
            border-radius: 10px !important;
        }

        section[data-testid="stSidebar"]
        [data-testid="stAlert"] * {
            color: inherit !important;
        }


        /* ================================
        METRIC CARDS
        ================================ */

        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 18px;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
        }


        /* ================================
        BUTTONS
        ================================ */

        .stButton > button {
            border-radius: 8px;
            font-weight: 600;
            min-height: 42px;
        }


        /* ================================
        DATAFRAME
        ================================ */

        div[data-testid="stDataFrame"] {
            border-radius: 10px;
            overflow: hidden;
        }


        /* ================================
        ALERTS
        ================================ */

        div[data-testid="stAlert"] {
            border-radius: 10px;
        }


        /* ================================
        DIVIDERS
        ================================ */

        hr {
            border-color: #E2E8F0;
        }

        /* ============================================================
        SIDEBAR NAVIGATION POLISH
        ============================================================ */

        /* Navigation container */
        section[data-testid="stSidebar"] [data-testid="stSidebarNav"] {
            padding-top: 8px;
        }

        /* Navigation links */
        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] {
            border-radius: 8px !important;
            margin: 3px 0 !important;
            padding: 8px 10px !important;
            transition: all 0.2s ease !important;
        }

        /* Navigation link text */
        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] span {
            color: #CBD5E1 !important;
            font-weight: 500 !important;
        }

        /* Hover */
        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"]:hover {
            background-color: #1E293B !important;
        }

        /* Hover text */
        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"]:hover span {
            color: #F8FAFC !important;
        }

        /* Active page */
        section[data-testid="stSidebar"]
        [data-testid="stSidebarNavLink"][aria-current="page"] {
            background-color: #334155 !important;
        }

        /* Active page text */
        section[data-testid="stSidebar"]
        [data-testid="stSidebarNavLink"][aria-current="page"] span {
            color: #FFFFFF !important;
            font-weight: 700 !important;
        }

        </style>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    # ------------------------------------------
    # Upload Dataset
    # ------------------------------------------

    st.markdown(
        "### 📤 Upload Dataset"
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="Upload any CSV dataset for analysis."
    )

    st.caption(
        "Upload a CSV dataset to begin analysis."
    )

    st.divider()

    # ------------------------------------------
    # Dataset Status
    # ------------------------------------------

    st.markdown(
        "### 📌 Dataset Status"
    )

    if "uploaded_df" in st.session_state:

        current_df = st.session_state["uploaded_df"]

        st.success(
            "Dataset loaded"
        )

        st.caption(
            f"{current_df.shape[0]:,} rows × "
            f"{current_df.shape[1]:,} columns"
        )

    else:

        st.info(
            "No dataset uploaded"
        )

    st.divider()

    # ------------------------------------------
    # Project Information
    # ------------------------------------------

    st.markdown(
        "### ℹ️ Dashboard"
    )

    st.caption(
        "Explore your dataset using EDA, "
        "visualizations, and machine learning."
    )


# ============================================================
# HANDLE CSV UPLOAD
# ============================================================

if uploaded_file is not None:

    # Show loading message only when a new file is uploaded

    current_file_name = uploaded_file.name

    previous_file_name = st.session_state.get(
        "uploaded_file_name"
    )

    if current_file_name != previous_file_name:

        with st.spinner(
            "Loading and preparing your dataset..."
        ):

            time.sleep(0.3)

            df = load_data(
                uploaded_file
            )

        if df is not None and not df.empty:

            # Save dataset for all pages
            st.session_state[
                "uploaded_df"
            ] = df.copy()

            # Save filename
            st.session_state[
                "uploaded_file_name"
            ] = current_file_name

            # Clear old ML model state when a new dataset
            # is uploaded

            keys_to_remove = [

                # Regression ML state
                "trained_regression_model",
                "trained_regression_features",
                "trained_regression_target",
                "trained_regression_model_name",
                "regression_feature_defaults",

                # Classification ML state
                "trained_classification_model",
                "trained_classification_features",
                "trained_classification_target",
                "trained_classification_model_name",
                "classification_encoder",
                "classification_feature_defaults",
            ]

            for key in keys_to_remove:

                if key in st.session_state:

                    del st.session_state[key]

            st.success(
                f"Successfully loaded: {current_file_name}"
            )

            st.rerun()

        elif df is not None and df.empty:

            st.error(
                "The uploaded CSV is empty."
            )

else:

    # If there is no current upload but an older dataset
    # exists in session state, keep it available.

    if "uploaded_df" not in st.session_state:

        st.title(
            "📊 Data Analysis Dashboard"
        )

        st.subheader(
            "Analyze Your CSV Dataset"
        )

        st.write(
            """
            Upload a CSV file from the sidebar to start
            exploring your data.
            """
        )

        # ------------------------------------------
        # Feature Cards
        # ------------------------------------------

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.info(
                """
                **🔍 EDA**

                Explore statistics, missing values,
                correlations, and automatic insights.
                """
            )

        with col2:

            st.info(
                """
                **📈 Visualizations**

                Create interactive charts from
                your dataset.
                """
            )

        with col3:

            st.info(
                """
                **🤖 Machine Learning**

                Train regression and classification
                models.
                """
            )

        with col4:

            st.info(
                """
                **🏆 Model Comparison**

                Compare machine learning models
                and their performance.
                """
            )

        st.divider()

        st.subheader(
            "🚀 Getting Started"
        )

        st.markdown(
            """
            **Step 1:** Upload a CSV file from the sidebar.

            **Step 2:** Open **Overview** to understand
            your dataset.

            **Step 3:** Use **EDA** to investigate the data.

            **Step 4:** Open **Visualizations** to create
            charts.

            **Step 5:** Use **Machine Learning** when your
            dataset supports predictive modeling.
            """
        )

        st.stop()


# ============================================================
# DATASET LOADED
# ============================================================

if "uploaded_df" in st.session_state:

    df = st.session_state[
        "uploaded_df"
    ].copy()

    # Make sure column names remain clean
    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
    )

    # ------------------------------------------
    # Main Header
    # ------------------------------------------

    st.title(
        "📊 Data Analysis Dashboard"
    )

    st.write(
        "Your dataset is ready. "
        "Use the pages in the sidebar to analyze it."
    )

    # ------------------------------------------
    # Current Dataset
    # ------------------------------------------

    st.subheader(
        "📁 Current Dataset"
    )

    file_name = st.session_state.get(
        "uploaded_file_name",
        "Uploaded CSV"
    )

    st.caption(
        f"File: **{file_name}**"
    )

    # ------------------------------------------
    # Quick Statistics
    # ------------------------------------------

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

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Rows",
            f"{df.shape[0]:,}"
        )

    with col2:

        st.metric(
            "Columns",
            df.shape[1]
        )

    with col3:

        st.metric(
            "Missing Values",
            f"{missing_values:,}"
        )

    with col4:

        st.metric(
            "Duplicate Rows",
            f"{duplicate_rows:,}"
        )

    # ------------------------------------------
    # Dataset Preview
    # ------------------------------------------

    st.subheader(
        "👀 Dataset Preview"
    )

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    # ------------------------------------------
    # Analysis Status
    # ------------------------------------------

    st.subheader(
        "📌 Analysis Status"
    )

    status_col1, status_col2, status_col3 = st.columns(3)

    with status_col1:

        if missing_values == 0:

            st.success(
                "✅ No missing values"
            )

        else:

            st.warning(
                f"⚠️ {missing_values:,} missing values"
            )

    with status_col2:

        if duplicate_rows == 0:

            st.success(
                "✅ No duplicate rows"
            )

        else:

            st.warning(
                f"⚠️ {duplicate_rows:,} duplicate rows"
            )

    with status_col3:

        st.info(
            f"🔢 {len(numeric_columns)} numerical "
            f"columns"
        )

    # ------------------------------------------
    # Navigation Help
    # ------------------------------------------

    st.divider()

    st.subheader(
        "🚀 Continue Analysis"
    )

    nav_col1, nav_col2, nav_col3, nav_col4 = st.columns(4)

    with nav_col1:

        st.markdown(
            """
            **🔍 EDA**

            Understand your data structure,
            statistics, missing values,
            and correlations.
            """
        )

    with nav_col2:

        st.markdown(
            """
            **📈 Visualizations**

            Create charts and explore
            relationships between variables.
            """
        )

    with nav_col3:

        st.markdown(
            """
            **🤖 Machine Learning**

            Train regression and
            classification models.
            """
        )

    with nav_col4:

        st.markdown(
            """
            **🏆 Model Comparison**

            Compare different models
            and identify strong performers.
            """
        )

    # ------------------------------------------
    # Download Cleaned Dataset
    # ------------------------------------------

    st.divider()

    st.subheader(
        "📥 Export Dataset"
    )

    csv_data = df.to_csv(
        index=False
    )

    st.download_button(
        label="📥 Download Current Dataset",
        data=csv_data,
        file_name="analyzed_dataset.csv",
        mime="text/csv"
    )