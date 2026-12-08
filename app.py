from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st


MODEL_PATH = Path(__file__).with_name("best_model_week3.joblib")
THRESHOLD = 0.5

NUMERIC_FIELDS = [
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
]
CATEGORICAL_FIELDS = [
    "workclass",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]
UI_FIELDS = NUMERIC_FIELDS + CATEGORICAL_FIELDS
MODEL_INPUT_COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
]
NUMERIC_BOUNDS = {
    "age": (17, 90),
    "fnlwgt": (1, 2_000_000),
    "education-num": (1, 16),
    "capital-gain": (0, 99_999),
    "capital-loss": (0, 4_356),
    "hours-per-week": (1, 99),
}
DEFAULT_CATEGORIES = {
    "workclass": "Private",
    "marital-status": "Never-married",
    "occupation": "Prof-specialty",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Female",
    "native-country": "United-States",
}


def load_pipeline(model_path=MODEL_PATH):
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Required model artifact not found: {model_path}. "
            "Place best_model_week3.joblib beside app.py; the app does not train "
            "or substitute a model."
        )

    pipeline = joblib.load(model_path)
    if not hasattr(pipeline, "named_steps") or list(pipeline.named_steps) != [
        "prep",
        "select",
        "model",
    ]:
        raise RuntimeError(
            "The model artifact does not contain the expected prep → select → "
            "model pipeline from the Week 3 notebook."
        )

    if list(pipeline.feature_names_in_) != MODEL_INPUT_COLUMNS:
        raise RuntimeError(
            "The model's input schema differs from the Week 3 Adult dataset "
            "schema expected by this app."
        )

    feature_names = pipeline[:-1].get_feature_names_out()
    model_feature_count = pipeline.named_steps["model"].n_features_in_
    if len(feature_names) != model_feature_count:
        raise RuntimeError(
            "The loaded pipeline and classifier disagree about the number of "
            f"selected features ({len(feature_names)} vs {model_feature_count}). "
            "Install the pinned requirements, including scikit-learn 1.9.1."
        )

    if list(pipeline.classes_) != [0, 1]:
        raise RuntimeError("The model must use income classes 0 and 1.")

    return pipeline


def get_category_options(pipeline):
    encoder = (
        pipeline.named_steps["prep"]
        .named_transformers_["cat"]
        .named_steps["onehot"]
    )
    return {
        field: [str(value) for value in values]
        for field, values in zip(CATEGORICAL_FIELDS, encoder.categories_)
    }


def build_model_input(values, category_options):
    unexpected = set(values) - set(UI_FIELDS)
    missing = set(UI_FIELDS) - set(values)
    if unexpected:
        raise ValueError(
            "Unexpected input field(s): "
            + ", ".join(sorted(unexpected))
            + ". Do not provide the target income."
        )
    if missing:
        raise ValueError("Missing input field(s): " + ", ".join(sorted(missing)))

    checked = {}
    for field, (minimum, maximum) in NUMERIC_BOUNDS.items():
        value = values[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{field} must be a number.")
        if not np.isfinite(value) or not minimum <= value <= maximum:
            raise ValueError(
                f"{field} must be between {minimum:,} and {maximum:,}."
            )
        checked[field] = value

    for field in CATEGORICAL_FIELDS:
        value = values[field]
        if value not in category_options[field]:
            raise ValueError(
                f"Unsupported {field} category: {value!r}. "
                "Choose a category present in the fitted Adult dataset encoder."
            )
        checked[field] = value

    # education was present when the notebook fitted the ColumnTransformer but
    # is intentionally dropped by it, so the demo does not ask users to enter it.
    checked["education"] = "HS-grad"
    return pd.DataFrame([checked], columns=MODEL_INPUT_COLUMNS)


def explain_prediction(pipeline, model_input, explainer, probability):
    preprocessing_and_selection = pipeline[:-1]
    feature_names = [
        name.split("__", 1)[-1]
        for name in preprocessing_and_selection.get_feature_names_out()
    ]
    transformed = np.asarray(
        preprocessing_and_selection.transform(model_input), dtype=float
    )
    if transformed.shape != (1, len(feature_names)):
        raise RuntimeError(
            "The transformed input shape does not match the selected feature names."
        )

    shap_input = pd.DataFrame(transformed, columns=feature_names)
    shap_result = explainer(shap_input)
    values = np.asarray(shap_result.values)
    if values.ndim == 3:
        if values.shape[2] != 2:
            raise RuntimeError("Unexpected SHAP output class dimension.")
        values = values[0, :, 1]
    elif values.ndim == 2:
        values = values[0]
    else:
        raise RuntimeError("Unexpected SHAP output shape.")

    base_values = np.asarray(shap_result.base_values)
    if base_values.ndim == 2:
        base_value = float(base_values[0, 1])
    elif base_values.ndim == 1:
        base_value = float(base_values[0])
    else:
        base_value = float(base_values)

    display_values = transformed[0].copy()
    original = model_input.iloc[0]
    for index, name in enumerate(feature_names):
        if name in NUMERIC_FIELDS:
            display_values[index] = original[name]

    explanation = shap.Explanation(
        values=values,
        base_values=base_value,
        data=display_values,
        feature_names=feature_names,
    )

    clipped_probability = np.clip(probability, 1e-9, 1 - 1e-9)
    model_log_odds = np.log(clipped_probability / (1 - clipped_probability))
    if not np.isclose(
        base_value + values.sum(), model_log_odds, atol=2e-3, rtol=2e-3
    ):
        raise RuntimeError(
            "The local SHAP explanation does not reconstruct the classifier's "
            "log-odds for this input."
        )
    return explanation


def feature_label(name):
    for field in CATEGORICAL_FIELDS:
        prefix = field + "_"
        if name.startswith(prefix):
            return f"{field} = {name[len(prefix):]}"
    return name


def category_default_index(field, options):
    try:
        return options.index(DEFAULT_CATEGORIES[field])
    except ValueError:
        return 0


@st.cache_resource
def cached_pipeline():
    return load_pipeline()


@st.cache_resource
def cached_explainer():
    return shap.TreeExplainer(cached_pipeline().named_steps["model"])


def main():
    st.set_page_config(page_title="Adult Income Classifier")
    st.title("Adult Income Classifier")
    st.write(
        "Enter one Adult Census profile to estimate whether annual income is "
        "above $50K. The model was selected by cross-validation PR-AUC."
    )
    st.warning(
        "This educational model may use sensitive features, including sex and "
        "race, and may reproduce biases in its training data. It is not suitable "
        "for employment, credit, insurance, or other important decisions about "
        "people."
    )
    st.info(
        "Privacy: the app does not save input values or send them to third-party "
        "inference APIs. In the hosted demo, values are transmitted to the "
        "Streamlit Community Cloud server for prediction and SHAP calculation."
    )

    try:
        pipeline = cached_pipeline()
        category_options = get_category_options(pipeline)
    except (FileNotFoundError, RuntimeError) as error:
        st.error(str(error))
        st.stop()

    st.subheader("Profile")
    with st.form("income_prediction"):
        left, right = st.columns(2)
        with left:
            age = st.number_input("Age (years)", 17, 90, 39)
            workclass = st.selectbox(
                "Workclass",
                category_options["workclass"],
                index=category_default_index(
                    "workclass", category_options["workclass"]
                ),
            )
            fnlwgt = st.number_input(
                "Census sampling weight (fnlwgt)", 1, 2_000_000, 189_664, step=1_000
            )
            education_num = st.number_input(
                "Education level (education-num)", 1, 16, 13
            )
            marital_status = st.selectbox(
                "Marital status",
                category_options["marital-status"],
                index=category_default_index(
                    "marital-status", category_options["marital-status"]
                ),
            )
            occupation = st.selectbox(
                "Occupation",
                category_options["occupation"],
                index=category_default_index(
                    "occupation", category_options["occupation"]
                ),
            )
            relationship = st.selectbox(
                "Relationship",
                category_options["relationship"],
                index=category_default_index(
                    "relationship", category_options["relationship"]
                ),
            )
        with right:
            race = st.selectbox(
                "Race",
                category_options["race"],
                index=category_default_index("race", category_options["race"]),
            )
            sex = st.selectbox(
                "Sex",
                category_options["sex"],
                index=category_default_index("sex", category_options["sex"]),
            )
            capital_gain = st.number_input(
                "Capital gain ($)", 0, 99_999, 0, step=500
            )
            capital_loss = st.number_input(
                "Capital loss ($)", 0, 4_356, 0, step=100
            )
            hours_per_week = st.number_input(
                "Hours worked per week", 1, 99, 40
            )
            native_country = st.selectbox(
                "Native country",
                category_options["native-country"],
                index=category_default_index(
                    "native-country", category_options["native-country"]
                ),
            )
        submitted = st.form_submit_button("Predict income class", type="primary")

    st.caption(
        "The model uses age, workclass, fnlwgt, education-num, marital status, "
        "occupation, relationship, race, sex, capital gain/loss, hours per week, "
        "and native country. Education text is excluded by the fitted pipeline."
    )

    if submitted:
        values = {
            "age": age,
            "workclass": workclass,
            "fnlwgt": fnlwgt,
            "education-num": education_num,
            "marital-status": marital_status,
            "occupation": occupation,
            "relationship": relationship,
            "race": race,
            "sex": sex,
            "capital-gain": capital_gain,
            "capital-loss": capital_loss,
            "hours-per-week": hours_per_week,
            "native-country": native_country,
        }
        try:
            model_input = build_model_input(values, category_options)
            probability = float(pipeline.predict_proba(model_input)[0, 1])
            if not np.isfinite(probability) or not 0 <= probability <= 1:
                raise RuntimeError("The model returned an invalid probability.")
            explanation = explain_prediction(
                pipeline, model_input, cached_explainer(), probability
            )
        except ValueError as error:
            st.error(str(error))
            return

        predicted_high_income = probability >= THRESHOLD
        predicted_class = ">50K" if predicted_high_income else "<=50K"
        st.subheader("Prediction")
        result_col, probability_col = st.columns(2)
        result_col.metric("Predicted class", predicted_class)
        probability_col.metric("Probability of >50K", f"{probability:.1%}")
        st.write(
            f"The decision threshold is **{THRESHOLD:.0%}**: probabilities at or "
            f"above it are labeled **>50K**; lower probabilities are labeled "
            f"**<=50K**. This is the notebook's fixed threshold, not a guarantee "
            f"of an individual's income."
        )

        st.subheader("Local SHAP explanation")
        st.write(
            "Positive contributions push this prediction toward >50K; negative "
            "contributions push it toward <=50K. These are associations, not causes."
        )
        shap.plots.waterfall(explanation, max_display=10, show=False)
        figure = plt.gcf()
        st.pyplot(figure, clear_figure=True)
        plt.close(figure)
        st.caption(
            "The waterfall explains the selected features received by XGBoost "
            "after the saved preprocessing and L1 feature-selection steps. "
            "Numeric values are displayed in their original units."
        )

        positive = np.argsort(explanation.values)[::-1]
        negative = np.argsort(explanation.values)
        summary_col1, summary_col2 = st.columns(2)
        with summary_col1:
            st.markdown("**Largest pushes toward >50K**")
            for index in positive[:3]:
                st.write(
                    f"- {feature_label(explanation.feature_names[index])}: "
                    f"{explanation.values[index]:+.3f} log-odds"
                )
        with summary_col2:
            st.markdown("**Largest pushes toward <=50K**")
            for index in negative[:3]:
                st.write(
                    f"- {feature_label(explanation.feature_names[index])}: "
                    f"{explanation.values[index]:+.3f} log-odds"
                )


if __name__ == "__main__":
    main()
