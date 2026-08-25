import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from sklearn.linear_model import (
    LinearRegression,
    LogisticRegression
)

from sklearn.tree import (
    DecisionTreeRegressor,
    DecisionTreeClassifier
)

from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier
)

from sklearn.preprocessing import LabelEncoder

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Machine Learning | Data Analysis Dashboard",
    page_icon="🤖",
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

.stTextInput input,
.stNumberInput input {
    background-color: #1E293B !important;
    color: #F8FAFC !important;
    border: 1px solid #475569 !important;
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

    st.title("🤖 Machine Learning")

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

st.title("🤖 Machine Learning")

st.write(
    "Train regression or classification models, evaluate "
    "their performance, and make predictions using your dataset."
)


# ============================================================
# DATASET SUMMARY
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
        "Numerical Features",
        f"{len(numeric_columns):,}"
    )

with col4:
    st.metric(
        "Categorical Columns",
        f"{len(categorical_columns):,}"
    )


# ============================================================
# ML TYPE
# ============================================================

st.divider()

st.subheader("🎯 Select Machine Learning Task")

ml_type = st.radio(
    "Choose task",
    [
        "Regression",
        "Classification"
    ],
    horizontal=True
)


# ============================================================
# REGRESSION
# ============================================================

if ml_type == "Regression":

    st.header("📈 Regression")

    st.write(
        "Predict a numerical target using one or more "
        "numerical features."
    )

    if len(numeric_columns) < 2:

        st.warning(
            "Regression requires at least two numerical columns."
        )

    else:

        # ----------------------------------------------------
        # Target
        # ----------------------------------------------------

        target_column = st.selectbox(
            "Select Target Column",
            numeric_columns,
            key="regression_target_select"
        )

        # ----------------------------------------------------
        # Features
        # ----------------------------------------------------

        feature_options = [
            column
            for column in numeric_columns
            if column != target_column
        ]

        selected_features = st.multiselect(
            "Select Feature Columns",
            feature_options,
            default=feature_options[:1],
            key="regression_features_select"
        )

        if not selected_features:

            st.info(
                "Please select at least one feature column."
            )

        else:

            # ------------------------------------------------
            # Prepare data
            # ------------------------------------------------

            ml_data = df[
                selected_features + [target_column]
            ].dropna()

            if len(ml_data) < 10:

                st.warning(
                    "At least 10 complete rows are recommended "
                    "for regression."
                )

            else:

                X = ml_data[selected_features]
                y = ml_data[target_column]

                # --------------------------------------------
                # Test size
                # --------------------------------------------

                test_percentage = st.slider(
                    "Test Data Percentage",
                    min_value=10,
                    max_value=40,
                    value=20,
                    step=5,
                    key="regression_test_percentage"
                )

                # --------------------------------------------
                # Model
                # --------------------------------------------

                model_name = st.selectbox(
                    "Select Regression Model",
                    [
                        "Linear Regression",
                        "Decision Tree Regression",
                        "Random Forest Regression"
                    ],
                    key="regression_model_select"
                )

                # --------------------------------------------
                # Create model
                # --------------------------------------------

                if model_name == "Linear Regression":

                    model = LinearRegression()

                elif model_name == "Decision Tree Regression":

                    model = DecisionTreeRegressor(
                        random_state=42
                    )

                else:

                    model = RandomForestRegressor(
                        n_estimators=100,
                        random_state=42
                    )

                # --------------------------------------------
                # Train
                # --------------------------------------------

                if st.button(
                    "🚀 Train Regression Model",
                    key="train_regression_button"
                ):

                    X_train, X_test, y_train, y_test = (
                        train_test_split(
                            X,
                            y,
                            test_size=test_percentage / 100,
                            random_state=42
                        )
                    )

                    model.fit(
                        X_train,
                        y_train
                    )

                    y_pred = model.predict(
                        X_test
                    )

                    # Save trained model
                    st.session_state[
                        "trained_regression_model"
                    ] = model

                    st.session_state[
                        "trained_regression_features"
                    ] = selected_features.copy()

                    st.session_state[
                        "trained_regression_target"
                    ] = target_column

                    st.session_state[
                        "trained_regression_model_name"
                    ] = model_name

                    # Save defaults
                    st.session_state[
                        "regression_feature_defaults"
                    ] = {
                        feature: float(
                            X[feature].median()
                        )
                        for feature in selected_features
                    }

                    # Save metrics
                    st.session_state[
                        "regression_metrics"
                    ] = {
                        "MAE": mean_absolute_error(
                            y_test,
                            y_pred
                        ),
                        "RMSE": mean_squared_error(
                            y_test,
                            y_pred
                        ) ** 0.5,
                        "R2": r2_score(
                            y_test,
                            y_pred
                        )
                    }

                    st.session_state[
                        "regression_actual"
                    ] = y_test.values

                    st.session_state[
                        "regression_predicted"
                    ] = y_pred

                    st.success(
                        "✅ Regression model trained successfully!"
                    )


# ============================================================
# REGRESSION RESULTS
# ============================================================

if (
    ml_type == "Regression"
    and "regression_metrics" in st.session_state
):

    metrics = st.session_state[
        "regression_metrics"
    ]

    st.subheader(
        "📊 Model Performance"
    )

    metric1, metric2, metric3 = st.columns(3)

    with metric1:

        st.metric(
            "MAE",
            f"{metrics['MAE']:,.2f}"
        )

    with metric2:

        st.metric(
            "RMSE",
            f"{metrics['RMSE']:,.2f}"
        )

    with metric3:

        st.metric(
            "R² Score",
            f"{metrics['R2']:.3f}"
        )

    # --------------------------------------------------------
    # Actual vs Predicted
    # --------------------------------------------------------

    st.subheader(
        "🎯 Actual vs Predicted"
    )

    comparison = pd.DataFrame({
        "Actual": st.session_state[
            "regression_actual"
        ],
        "Predicted": st.session_state[
            "regression_predicted"
        ]
    })

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------------
    # Chart
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    ax.scatter(
        st.session_state["regression_actual"],
        st.session_state["regression_predicted"],
        alpha=0.7
    )

    ax.set_xlabel(
        "Actual Values"
    )

    ax.set_ylabel(
        "Predicted Values"
    )

    ax.set_title(
        "Actual vs Predicted Values"
    )

    ax.grid(
        alpha=0.25
    )

    st.pyplot(
        fig,
        use_container_width=True
    )


# ============================================================
# REGRESSION NEW PREDICTION
# ============================================================

if (
    ml_type == "Regression"
    and "trained_regression_model"
    in st.session_state
):

    st.divider()

    st.header(
        "🔮 Make a New Regression Prediction"
    )

    trained_model = st.session_state[
        "trained_regression_model"
    ]

    trained_features = st.session_state[
        "trained_regression_features"
    ]

    trained_target = st.session_state[
        "trained_regression_target"
    ]

    trained_model_name = st.session_state[
        "trained_regression_model_name"
    ]

    feature_defaults = st.session_state.get(
        "regression_feature_defaults",
        {}
    )

    st.write(
        f"Model: **{trained_model_name}**"
    )

    st.write(
        f"Target: **{trained_target}**"
    )

    st.subheader(
        "Enter Feature Values"
    )

    prediction_input = {}

    prediction_columns = st.columns(
        min(len(trained_features), 3)
    )

    for index, feature in enumerate(
        trained_features
    ):

        default_value = float(
            feature_defaults.get(
                feature,
                0.0
            )
        )

        with prediction_columns[
            index % len(prediction_columns)
        ]:

            prediction_input[feature] = (
                st.number_input(
                    f"{feature}",
                    value=default_value,
                    key=f"regression_prediction_{feature}"
                )
            )

    if st.button(
        "🔮 Predict Value",
        key="regression_prediction_button"
    ):

        input_df = pd.DataFrame(
            [prediction_input]
        )

        prediction = trained_model.predict(
            input_df
        )[0]

        st.success(
            f"Predicted **{trained_target}**: "
            f"**{prediction:,.2f}**"
        )


# ============================================================
# CLASSIFICATION
# ============================================================

if ml_type == "Classification":

    st.header("🎯 Classification")

    st.write(
        "Predict a category or class using numerical features."
    )

    if len(numeric_columns) < 1:

        st.warning(
            "Classification requires at least one numerical "
            "feature column."
        )

    elif len(df.columns) < 2:

        st.warning(
            "The dataset must contain a target and feature."
        )

    else:

        # ----------------------------------------------------
        # Target options
        # ----------------------------------------------------

        classification_target_options = (
            categorical_columns
            + numeric_columns
        )

        classification_target = st.selectbox(
            "Select Classification Target",
            classification_target_options,
            key="classification_target_select"
        )

        # ----------------------------------------------------
        # Feature options
        # ----------------------------------------------------

        classification_feature_options = [
            column
            for column in numeric_columns
            if column != classification_target
        ]

        if not classification_feature_options:

            st.warning(
                "No numerical feature columns are available "
                "for this target."
            )

        else:

            selected_classification_features = st.multiselect(
                "Select Feature Columns",
                classification_feature_options,
                default=classification_feature_options[:1],
                key="classification_features_select"
            )

            if not selected_classification_features:

                st.info(
                    "Please select at least one feature column."
                )

            else:

                classification_data = df[
                    selected_classification_features
                    + [classification_target]
                ].dropna()

                if len(classification_data) < 10:

                    st.warning(
                        "At least 10 complete rows are recommended "
                        "for classification."
                    )

                else:

                    # ----------------------------------------
                    # Encode target
                    # ----------------------------------------

                    target_encoder = LabelEncoder()

                    y_encoded = target_encoder.fit_transform(
                        classification_data[
                            classification_target
                        ].astype(str)
                    )

                    X_classification = (
                        classification_data[
                            selected_classification_features
                        ]
                    )

                    unique_classes = len(
                        target_encoder.classes_
                    )

                    if unique_classes < 2:

                        st.warning(
                            "The selected target contains fewer "
                            "than two classes."
                        )

                    else:

                        # ------------------------------------
                        # Check class distribution
                        # ------------------------------------

                        class_counts = pd.Series(
                            y_encoded
                        ).value_counts()

                        minimum_class_count = (
                            class_counts.min()
                        )

                        if minimum_class_count < 2:

                            st.warning(
                                "⚠️ Every class must contain at "
                                "least 2 records for a "
                                "stratified train-test split."
                            )

                        else:

                            # --------------------------------
                            # Test percentage
                            # --------------------------------

                            classification_test_percentage = (
                                st.slider(
                                    "Test Data Percentage",
                                    min_value=10,
                                    max_value=40,
                                    value=20,
                                    step=5,
                                    key="classification_test_percentage"
                                )
                            )

                            # --------------------------------
                            # Validate test set size
                            # --------------------------------

                            test_size_count = int(
                                len(y_encoded)
                                * classification_test_percentage
                                / 100
                            )

                            if test_size_count < unique_classes:

                                st.warning(
                                    f"⚠️ The selected test size "
                                    f"creates only {test_size_count} "
                                    f"test rows, but there are "
                                    f"{unique_classes} classes."
                                )

                                st.info(
                                    "Increase the test data percentage "
                                    "or use a dataset with more rows."
                                )

                            else:

                                # --------------------------------
                                # Model
                                # --------------------------------

                                classification_model_name = (
                                    st.selectbox(
                                        "Select Classification Model",
                                        [
                                            "Logistic Regression",
                                            "Decision Tree Classification",
                                            "Random Forest Classification"
                                        ],
                                        key="classification_model_select"
                                    )
                                )

                                # --------------------------------
                                # Create model
                                # --------------------------------

                                if (
                                    classification_model_name
                                    == "Logistic Regression"
                                ):

                                    classification_model = (
                                        LogisticRegression(
                                            max_iter=1000
                                        )
                                    )

                                elif (
                                    classification_model_name
                                    == "Decision Tree Classification"
                                ):

                                    classification_model = (
                                        DecisionTreeClassifier(
                                            random_state=42
                                        )
                                    )

                                else:

                                    classification_model = (
                                        RandomForestClassifier(
                                            n_estimators=100,
                                            random_state=42
                                        )
                                    )

                                # --------------------------------
                                # Train
                                # --------------------------------

                                if st.button(
                                    "🚀 Train Classification Model",
                                    key="train_classification_button"
                                ):

                                    X_train, X_test, y_train, y_test = (
                                        train_test_split(
                                            X_classification,
                                            y_encoded,
                                            test_size=(
                                                classification_test_percentage
                                                / 100
                                            ),
                                            random_state=42,
                                            stratify=y_encoded
                                        )
                                    )

                                    classification_model.fit(
                                        X_train,
                                        y_train
                                    )

                                    y_pred = (
                                        classification_model.predict(
                                            X_test
                                        )
                                    )

                                    # Save trained model
                                    st.session_state[
                                        "trained_classification_model"
                                    ] = classification_model

                                    st.session_state[
                                        "trained_classification_features"
                                    ] = (
                                        selected_classification_features.copy()
                                    )

                                    st.session_state[
                                        "trained_classification_target"
                                    ] = classification_target

                                    st.session_state[
                                        "trained_classification_model_name"
                                    ] = (
                                        classification_model_name
                                    )

                                    st.session_state[
                                        "classification_encoder"
                                    ] = target_encoder

                                    st.session_state[
                                        "classification_feature_defaults"
                                    ] = {
                                        feature: float(
                                            X_classification[
                                                feature
                                            ].median()
                                        )
                                        for feature
                                        in selected_classification_features
                                    }

                                    # Save metrics
                                    st.session_state[
                                        "classification_metrics"
                                    ] = {
                                        "Accuracy":
                                            accuracy_score(
                                                y_test,
                                                y_pred
                                            ),

                                        "Precision":
                                            precision_score(
                                                y_test,
                                                y_pred,
                                                average="weighted",
                                                zero_division=0
                                            ),

                                        "Recall":
                                            recall_score(
                                                y_test,
                                                y_pred,
                                                average="weighted",
                                                zero_division=0
                                            ),

                                        "F1":
                                            f1_score(
                                                y_test,
                                                y_pred,
                                                average="weighted",
                                                zero_division=0
                                            )
                                    }

                                    st.session_state[
                                        "classification_y_test"
                                    ] = y_test

                                    st.session_state[
                                        "classification_y_pred"
                                    ] = y_pred

                                    st.success(
                                        "✅ Classification model "
                                        "trained successfully!"
                                    )


# ============================================================
# CLASSIFICATION RESULTS
# ============================================================

if (
    ml_type == "Classification"
    and "classification_metrics"
    in st.session_state
):

    metrics = st.session_state[
        "classification_metrics"
    ]

    st.subheader(
        "📊 Classification Performance"
    )

    metric1, metric2, metric3, metric4 = st.columns(4)

    with metric1:

        st.metric(
            "Accuracy",
            f"{metrics['Accuracy']:.3f}"
        )

    with metric2:

        st.metric(
            "Precision",
            f"{metrics['Precision']:.3f}"
        )

    with metric3:

        st.metric(
            "Recall",
            f"{metrics['Recall']:.3f}"
        )

    with metric4:

        st.metric(
            "F1 Score",
            f"{metrics['F1']:.3f}"
        )

    # --------------------------------------------------------
    # Actual vs Predicted
    # --------------------------------------------------------

    st.subheader(
        "🎯 Actual vs Predicted Classes"
    )

    classification_encoder = st.session_state[
        "classification_encoder"
    ]

    y_test = st.session_state[
        "classification_y_test"
    ]

    y_pred = st.session_state[
        "classification_y_pred"
    ]

    actual_labels = (
        classification_encoder.inverse_transform(
            y_test
        )
    )

    predicted_labels = (
        classification_encoder.inverse_transform(
            y_pred
        )
    )

    classification_comparison = pd.DataFrame({
        "Actual": actual_labels,
        "Predicted": predicted_labels
    })

    st.dataframe(
        classification_comparison,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------------
    # Confusion Matrix
    # --------------------------------------------------------

    st.subheader(
        "🔲 Confusion Matrix"
    )

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    fig_cm, ax_cm = plt.subplots(
        figsize=(7, 5)
    )

    image = ax_cm.imshow(
        cm,
        cmap="Blues"
    )

    ax_cm.set_xlabel(
        "Predicted"
    )

    ax_cm.set_ylabel(
        "Actual"
    )

    ax_cm.set_title(
        "Confusion Matrix"
    )

    ax_cm.set_xticks(
        range(
            len(
                classification_encoder.classes_
            )
        )
    )

    ax_cm.set_xticklabels(
        classification_encoder.classes_,
        rotation=45,
        ha="right"
    )

    ax_cm.set_yticks(
        range(
            len(
                classification_encoder.classes_
            )
        )
    )

    ax_cm.set_yticklabels(
        classification_encoder.classes_
    )

    for i in range(
        cm.shape[0]
    ):

        for j in range(
            cm.shape[1]
        ):

            ax_cm.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center"
            )

    fig_cm.colorbar(
        image,
        ax=ax_cm
    )

    st.pyplot(
        fig_cm,
        use_container_width=True
    )


# ============================================================
# NEW CLASSIFICATION PREDICTION
# ============================================================

if (
    ml_type == "Classification"
    and "trained_classification_model"
    in st.session_state
):

    st.divider()

    st.header(
        "🔮 Make a New Classification Prediction"
    )

    trained_classification_model = (
        st.session_state[
            "trained_classification_model"
        ]
    )

    trained_classification_features = (
        st.session_state[
            "trained_classification_features"
        ]
    )

    trained_classification_target = (
        st.session_state[
            "trained_classification_target"
        ]
    )

    trained_classification_model_name = (
        st.session_state[
            "trained_classification_model_name"
        ]
    )

    classification_encoder = (
        st.session_state[
            "classification_encoder"
        ]
    )

    classification_feature_defaults = (
        st.session_state.get(
            "classification_feature_defaults",
            {}
        )
    )

    st.write(
        f"Model: **{trained_classification_model_name}**"
    )

    st.write(
        f"Target: **{trained_classification_target}**"
    )

    st.subheader(
        "Enter Feature Values"
    )

    classification_input = {}

    prediction_columns = st.columns(
        min(
            len(trained_classification_features),
            3
        )
    )

    for index, feature in enumerate(
        trained_classification_features
    ):

        default_value = float(
            classification_feature_defaults.get(
                feature,
                0.0
            )
        )

        with prediction_columns[
            index % len(prediction_columns)
        ]:

            classification_input[
                feature
            ] = st.number_input(
                f"{feature}",
                value=default_value,
                key=f"classification_prediction_{feature}"
            )

    if st.button(
        "🔮 Predict Class",
        key="classification_prediction_button"
    ):

        input_df = pd.DataFrame(
            [classification_input]
        )

        prediction_encoded = (
            trained_classification_model.predict(
                input_df
            )[0]
        )

        prediction_label = (
            classification_encoder.inverse_transform(
                [prediction_encoded]
            )[0]
        )

        st.success(
            f"Predicted **{trained_classification_target}**: "
            f"**{prediction_label}**"
        )


# ============================================================
# MODEL COMPARISON
# ============================================================

st.divider()

st.header(
    "🏆 ML Model Comparison"
)

st.write(
    "Compare multiple models using the same dataset split "
    "and selected features."
)

comparison_type = st.radio(
    "Comparison Type",
    [
        "Regression",
        "Classification"
    ],
    horizontal=True,
    key="comparison_type_select"
)


# ============================================================
# REGRESSION MODEL COMPARISON
# ============================================================

if comparison_type == "Regression":

    st.subheader(
        "📈 Regression Model Comparison"
    )

    if len(numeric_columns) < 2:

        st.warning(
            "At least two numerical columns are required."
        )

    else:

        comparison_target = st.selectbox(
            "Select Regression Target",
            numeric_columns,
            key="comparison_regression_target"
        )

        comparison_feature_options = [
            column
            for column in numeric_columns
            if column != comparison_target
        ]

        comparison_features = st.multiselect(
            "Select Regression Features",
            comparison_feature_options,
            default=comparison_feature_options[:1],
            key="comparison_regression_features"
        )

        if not comparison_features:

            st.info(
                "Select at least one feature."
            )

        else:

            comparison_data = df[
                comparison_features
                + [comparison_target]
            ].dropna()

            if len(comparison_data) < 10:

                st.warning(
                    "At least 10 complete rows are recommended."
                )

            else:

                comparison_test = st.slider(
                    "Test Data Percentage",
                    10,
                    40,
                    20,
                    5,
                    key="comparison_regression_test"
                )

                X_compare = comparison_data[
                    comparison_features
                ]

                y_compare = comparison_data[
                    comparison_target
                ]

                X_train, X_test, y_train, y_test = (
                    train_test_split(
                        X_compare,
                        y_compare,
                        test_size=comparison_test / 100,
                        random_state=42
                    )
                )

                models = {
                    "Linear Regression":
                        LinearRegression(),

                    "Decision Tree Regression":
                        DecisionTreeRegressor(
                            random_state=42
                        ),

                    "Random Forest Regression":
                        RandomForestRegressor(
                            n_estimators=100,
                            random_state=42
                        )
                }

                results = []

                for name, comparison_model in models.items():

                    comparison_model.fit(
                        X_train,
                        y_train
                    )

                    prediction = (
                        comparison_model.predict(
                            X_test
                        )
                    )

                    results.append({
                        "Model": name,

                        "MAE": round(
                            mean_absolute_error(
                                y_test,
                                prediction
                            ),
                            3
                        ),

                        "RMSE": round(
                            mean_squared_error(
                                y_test,
                                prediction
                            ) ** 0.5,
                            3
                        ),

                        "R²": round(
                            r2_score(
                                y_test,
                                prediction
                            ),
                            3
                        )
                    })

                results_df = pd.DataFrame(
                    results
                )

                st.dataframe(
                    results_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    label="📥 Download Regression Results",
                    data=results_df.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name=(
                        "regression_model_comparison.csv"
                    ),
                    mime="text/csv",
                    key="download_regression_results"
                )

                st.subheader(
                    "📊 R² Score Comparison"
                )

                st.bar_chart(
                    results_df.set_index(
                        "Model"
                    )["R²"]
                )

                best_model = results_df.loc[
                    results_df["R²"].idxmax()
                ]

                st.success(
                    f"🏆 Best model by R²: "
                    f"**{best_model['Model']}** "
                    f"with R² = "
                    f"**{best_model['R²']:.3f}**"
                )


# ============================================================
# CLASSIFICATION MODEL COMPARISON
# ============================================================

else:

    st.subheader(
        "🎯 Classification Model Comparison"
    )

    # --------------------------------------------------------
    # Target Detection
    # --------------------------------------------------------

    classification_targets = []

    # Categorical columns
    for column in categorical_columns:

        unique_count = df[column].nunique(
            dropna=True
        )

        if 2 <= unique_count <= 20:

            classification_targets.append(
                column
            )

    # Numerical columns with limited unique values
    for column in numeric_columns:

        unique_count = df[column].nunique(
            dropna=True
        )

        if 2 <= unique_count <= 10:

            classification_targets.append(
                column
            )

    # Remove duplicates
    classification_targets = list(
        dict.fromkeys(
            classification_targets
        )
    )

    if not classification_targets:

        st.warning(
            "No suitable classification target was detected."
        )

    else:

        comparison_target = st.selectbox(
            "Select Classification Target",
            classification_targets,
            key="comparison_classification_target"
        )

        comparison_feature_options = [
            column
            for column in numeric_columns
            if column != comparison_target
        ]

        comparison_features = st.multiselect(
            "Select Classification Features",
            comparison_feature_options,
            default=comparison_feature_options[:1],
            key="comparison_classification_features"
        )

        if not comparison_features:

            st.info(
                "Select at least one numerical feature."
            )

        else:

            comparison_data = df[
                comparison_features
                + [comparison_target]
            ].dropna()

            if len(comparison_data) < 10:

                st.warning(
                    "At least 10 complete rows are recommended."
                )

            else:

                target_encoder = LabelEncoder()

                y_compare = (
                    target_encoder.fit_transform(
                        comparison_data[
                            comparison_target
                        ].astype(str)
                    )
                )

                unique_classes = len(
                    target_encoder.classes_
                )

                if unique_classes < 2:

                    st.warning(
                        "The selected target must contain "
                        "at least two classes."
                    )

                else:

                    # ----------------------------------------
                    # Class distribution
                    # ----------------------------------------

                    class_counts = pd.Series(
                        y_compare
                    ).value_counts()

                    if class_counts.min() < 2:

                        st.warning(
                            "⚠️ Each class must contain at "
                            "least 2 records."
                        )

                    else:

                        comparison_test = st.slider(
                            "Test Data Percentage",
                            10,
                            40,
                            20,
                            5,
                            key="comparison_classification_test"
                        )

                        test_size_count = int(
                            len(y_compare)
                            * comparison_test
                            / 100
                        )

                        if test_size_count < unique_classes:

                            st.warning(
                                f"⚠️ The test set contains only "
                                f"{test_size_count} rows, but "
                                f"{unique_classes} classes exist."
                            )

                            st.info(
                                "Increase the test percentage."
                            )

                        else:

                            X_compare = comparison_data[
                                comparison_features
                            ]

                            X_train, X_test, y_train, y_test = (
                                train_test_split(
                                    X_compare,
                                    y_compare,
                                    test_size=(
                                        comparison_test / 100
                                    ),
                                    random_state=42,
                                    stratify=y_compare
                                )
                            )

                            models = {
                                "Logistic Regression":
                                    LogisticRegression(
                                        max_iter=1000
                                    ),

                                "Decision Tree Classification":
                                    DecisionTreeClassifier(
                                        random_state=42
                                    ),

                                "Random Forest Classification":
                                    RandomForestClassifier(
                                        n_estimators=100,
                                        random_state=42
                                    )
                            }

                            results = []

                            for name, comparison_model in (
                                models.items()
                            ):

                                comparison_model.fit(
                                    X_train,
                                    y_train
                                )

                                prediction = (
                                    comparison_model.predict(
                                        X_test
                                    )
                                )

                                results.append({
                                    "Model": name,

                                    "Accuracy": round(
                                        accuracy_score(
                                            y_test,
                                            prediction
                                        ),
                                        3
                                    ),

                                    "Precision": round(
                                        precision_score(
                                            y_test,
                                            prediction,
                                            average="weighted",
                                            zero_division=0
                                        ),
                                        3
                                    ),

                                    "Recall": round(
                                        recall_score(
                                            y_test,
                                            prediction,
                                            average="weighted",
                                            zero_division=0
                                        ),
                                        3
                                    ),

                                    "F1 Score": round(
                                        f1_score(
                                            y_test,
                                            prediction,
                                            average="weighted",
                                            zero_division=0
                                        ),
                                        3
                                    )
                                })

                            results_df = pd.DataFrame(
                                results
                            )

                            st.dataframe(
                                results_df,
                                use_container_width=True,
                                hide_index=True
                            )

                            st.download_button(
                                label=(
                                    "📥 Download "
                                    "Classification Results"
                                ),
                                data=results_df.to_csv(
                                    index=False
                                ).encode("utf-8"),
                                file_name=(
                                    "classification_model_comparison.csv"
                                ),
                                mime="text/csv",
                                key=(
                                    "download_classification_results"
                                )
                            )

                            st.subheader(
                                "📊 Accuracy Comparison"
                            )

                            st.bar_chart(
                                results_df.set_index(
                                    "Model"
                                )["Accuracy"]
                            )

                            best_model = results_df.loc[
                                results_df[
                                    "Accuracy"
                                ].idxmax()
                            ]

                            st.success(
                                f"🏆 Best model by Accuracy: "
                                f"**{best_model['Model']}** "
                                f"with Accuracy = "
                                f"**{best_model['Accuracy']:.3f}**"
                            )