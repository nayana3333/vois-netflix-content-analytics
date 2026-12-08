"""Model evaluation: cross-validation, confusion matrix and feature importance."""

from __future__ import annotations

import streamlit as st

from dashboard import charts, state
from dashboard.components import insight, page_header, show_chart


def render() -> None:
    clf = state.classifier()
    cv = clf.cv
    page_header(
        "H4 · Evaluation",
        "Is the Random Forest worth it?",
        "A single train/test split can get lucky, and a complex model only earns its place by beating a simple one. "
        "Both models are scored with the same 5-fold stratified cross-validation.",
    )

    left, right = st.columns([3, 2], gap="large")
    with left:
        show_chart(charts.cv_chart(cv, clf.baseline_accuracy))
    with right:
        st.metric(
            "Random Forest (CV)",
            f"{cv.random_forest.mean():.1%}",
            f"± {cv.random_forest.std():.1%}",
            delta_color="off",
            delta_arrow="off",
        )
        st.metric(
            "Logistic Regression (CV)",
            f"{cv.logistic_regression.mean():.1%}",
            f"± {cv.logistic_regression.std():.1%}",
            delta_color="off",
            delta_arrow="off",
        )
        st.metric(
            "Held-out test accuracy",
            f"{clf.test_accuracy:.1%}",
            f"+{clf.lift * 100:.1f} pts vs baseline",
            help=f"{clf.n_test:,} unseen titles; macro F1 {clf.macro_f1:.2f}.",
        )

    gain = (cv.random_forest.mean() - cv.logistic_regression.mean()) * 100
    if cv.forest_wins:
        insight(
            f"The Random Forest beats the linear baseline by <b>{gain:.1f} points</b> under cross-validation, more than the fold-to-fold spread. "
            "The added complexity is justified.",
            tone="good",
            label="Verdict",
        )
    else:
        insight(
            f"The Random Forest is only {gain:.1f} points ahead of Logistic Regression, so the simpler, more interpretable model is a defensible choice.",
            tone="warn",
            label="Verdict",
        )

    st.divider()
    a, b = st.columns(2, gap="large")
    with a:
        show_chart(charts.confusion_chart(clf.confusion))
    with b:
        st.subheader("Per-segment performance")
        st.dataframe(
            clf.report.round(3),
            width="stretch",
            column_config={
                "precision": st.column_config.ProgressColumn("Precision", min_value=0, max_value=1, format="%.2f"),
                "recall": st.column_config.ProgressColumn("Recall", min_value=0, max_value=1, format="%.2f"),
                "f1-score": st.column_config.ProgressColumn("F1", min_value=0, max_value=1, format="%.2f"),
                "support": st.column_config.NumberColumn("Test titles", format="%d"),
            },
        )
        weakest = clf.report.loc[list(clf.classes)].sort_values("f1-score").index[0]
        st.caption(
            f"'{weakest}' has the lowest F1: it is routinely confused with its neighbours, so it is the segment flagged for human review."
        )

    st.divider()
    show_chart(charts.importance_chart(clf.importances))
    st.caption(
        "Global importance says which features matter on average across the forest. For one specific title, use the SHAP explanation on the Predict page."
    )
