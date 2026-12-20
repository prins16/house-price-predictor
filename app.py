"""Streamlit UI for House Price Prediction powered by scikit-learn."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ml_pipeline import (
    BINARY_COLS,
    DEFAULT_DATA_PATH,
    FEATURE_COLS,
    NUMERIC_COLS,
    TARGET_COL,
    load_and_validate_data,
    load_or_train_bundle,
    save_bundle,
    train_and_evaluate,
    train_from_csv,
)

st.set_page_config(
    page_title="House Price Predictor • scikit-learn",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .prediction-hero {
        padding: 1.5rem;
        border-radius: 0.9rem;
        border: 1px solid rgba(128, 128, 128, 0.25);
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.12), rgba(16, 185, 129, 0.08));
        margin-bottom: 1rem;
    }
    .prediction-label {
        font-size: 0.9rem;
        opacity: 0.8;
        margin-bottom: 0.25rem;
    }
    .prediction-value {
        font-size: 2.3rem;
        font-weight: 700;
        line-height: 1.15;
    }
    .prediction-sub {
        font-size: 0.92rem;
        opacity: 0.85;
        margin-top: 0.45rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def format_currency(value: float, symbol: str) -> str:
    """Format numeric price with optional currency prefix."""
    prefix = f"{symbol} " if symbol != "None" else ""
    return f"{prefix}{value:,.0f}"


@st.cache_resource
def get_default_bundle() -> dict:
    """Load pre-trained scikit-learn bundle or train if missing."""
    return load_or_train_bundle(DEFAULT_DATA_PATH)


@st.cache_data
def get_default_dataframe() -> pd.DataFrame:
    """Load validated default housing dataset."""
    return load_and_validate_data(DEFAULT_DATA_PATH)


def find_similar_houses(
    df: pd.DataFrame, user_input: dict, top_k: int = 5
) -> pd.DataFrame:
    """Return top-k closest houses in the dataset using standardized feature distance."""
    work = df.copy()
    for col in BINARY_COLS:
        work[f"_{col}"] = (work[col] == "yes").astype(float)

    compare_cols = NUMERIC_COLS + [f"_{col}" for col in BINARY_COLS]
    matrix = work[compare_cols].astype(float)
    stds = matrix.std().replace(0, 1.0)
    means = matrix.mean()

    query_vec = np.array(
        [float(user_input[col]) for col in NUMERIC_COLS]
        + [1.0 if user_input[col] == "yes" else 0.0 for col in BINARY_COLS],
        dtype=float,
    )
    norm_matrix = (matrix.to_numpy() - means.to_numpy()) / stds.to_numpy()
    norm_query = (query_vec - means.to_numpy()) / stds.to_numpy()

    distances = np.linalg.norm(norm_matrix - norm_query, axis=1)
    top_idx = np.argsort(distances)[:top_k]
    result = df.iloc[top_idx].copy()
    result.insert(1, "price_per_sqft", (result["price"] / result["area"]).round(0))
    return result.reset_index(drop=True)


def compute_amenity_what_if(
    pipeline, user_input: dict
) -> pd.DataFrame:
    """Estimate price delta from flipping each binary amenity."""
    base_df = pd.DataFrame([user_input])
    base_pred = float(pipeline.predict(base_df)[0])
    rows = []
    labels = {
        "mainroad": "Main Road Access",
        "guestroom": "Guest Room",
        "basement": "Basement",
        "hotwaterheating": "Hot Water Heating",
        "airconditioning": "Air Conditioning",
    }
    for col in BINARY_COLS:
        current = user_input[col]
        flipped = "no" if current == "yes" else "yes"
        alt_input = dict(user_input)
        alt_input[col] = flipped
        alt_pred = float(pipeline.predict(pd.DataFrame([alt_input]))[0])
        rows.append(
            {
                "Amenity": labels[col],
                "Current": current.upper(),
                "If Toggled To": flipped.upper(),
                "Price Change": alt_pred - base_pred,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    st.title("🏠 House Price Prediction")
    st.caption(
        "Interactive property valuation, model benchmarking, and market analytics built with **Python**, **scikit-learn**, and **Streamlit**."
    )

    if "custom_bundle" not in st.session_state:
        st.session_state["custom_bundle"] = None
    if "custom_df" not in st.session_state:
        st.session_state["custom_df"] = None

    with st.sidebar:
        st.header("⚙️ Configuration")
        currency_symbol = st.selectbox(
            "Currency Prefix",
            options=["₹", "$", "None"],
            index=0,
            help="Display prefix for house prices.",
        )

        uploaded_file = st.file_uploader(
            "Upload Custom CSV (optional)",
            type=["csv"],
            help="Must contain: price, area, bedrooms, bathrooms, stories, mainroad, guestroom, basement, hotwaterheating, airconditioning.",
        )

        if uploaded_file is not None:
            try:
                custom_df = load_and_validate_data(uploaded_file)
                if (
                    st.session_state["custom_df"] is None
                    or len(custom_df) != len(st.session_state["custom_df"])
                    or not custom_df.equals(st.session_state["custom_df"])
                ):
                    with st.spinner("Training scikit-learn models on uploaded CSV..."):
                        st.session_state["custom_df"] = custom_df
                        st.session_state["custom_bundle"] = train_and_evaluate(custom_df)
                    st.success(f"Trained on {len(custom_df)} rows!")
            except Exception as exc:
                st.error(f"Invalid CSV: {exc}")
        else:
            st.session_state["custom_df"] = None
            st.session_state["custom_bundle"] = None

        bundle = st.session_state["custom_bundle"] or get_default_bundle()
        df = st.session_state["custom_df"] if st.session_state["custom_df"] is not None else get_default_dataframe()

        model_names = list(bundle["pipelines"].keys())
        best_name = bundle["best_model_name"]
        default_idx = model_names.index(best_name) if best_name in model_names else 0

        selected_model = st.selectbox(
            "Scikit-Learn Model",
            options=model_names,
            index=default_idx,
            format_func=lambda name: f"{name} ★ (Best CV)" if name == best_name else name,
        )

        selected_metrics = bundle["metrics"][selected_model]
        st.divider()
        st.subheader("📊 Active Model Stats")
        col_a, col_b = st.columns(2)
        col_a.metric("Test R²", f"{selected_metrics['r2']:.3f}")
        col_b.metric("CV R²", f"{selected_metrics['cv_r2_mean']:.3f}")
        st.metric("Test MAE", format_currency(selected_metrics["mae"], currency_symbol))
        st.metric("Test RMSE", format_currency(selected_metrics["rmse"], currency_symbol))

        if uploaded_file is None and st.button("🔄 Retrain Default Models", width="stretch"):
            with st.spinner("Retraining models..."):
                new_bundle = train_from_csv(DEFAULT_DATA_PATH, save=True)
                save_bundle(new_bundle)
                get_default_bundle.clear()
                get_default_dataframe.clear()
            st.rerun()

    tab_predict, tab_perf, tab_explore = st.tabs(
        ["🔮 Predict Price", "📈 Model Performance", "🧭 Data Explorer"]
    )

    with tab_predict:
        left_col, right_col = st.columns([1.05, 1.25], gap="large")

        with left_col:
            st.subheader("Property Specifications")
            area_min = int(df["area"].min())
            area_max = int(df["area"].max())
            area_med = int(df["area"].median())

            area = st.slider(
                "Area (sq. ft.)",
                min_value=max(500, area_min),
                max_value=max(20000, area_max),
                value=area_med,
                step=50,
            )

            c1, c2, c3 = st.columns(3)
            with c1:
                bedrooms = st.number_input(
                    "Bedrooms", min_value=1, max_value=10, value=int(df["bedrooms"].median()), step=1
                )
            with c2:
                bathrooms = st.number_input(
                    "Bathrooms", min_value=1, max_value=8, value=int(df["bathrooms"].median()), step=1
                )
            with c3:
                stories = st.number_input(
                    "Stories", min_value=1, max_value=6, value=int(df["stories"].median()), step=1
                )

            st.markdown("#### Amenities & Location")
            a1, a2 = st.columns(2)
            with a1:
                mainroad = st.toggle("Main Road Access", value=True)
                guestroom = st.toggle("Guest Room", value=False)
                basement = st.toggle("Basement", value=False)
            with a2:
                hotwaterheating = st.toggle("Hot Water Heating", value=False)
                airconditioning = st.toggle("Air Conditioning", value=True)

        user_input = {
            "area": int(area),
            "bedrooms": int(bedrooms),
            "bathrooms": int(bathrooms),
            "stories": int(stories),
            "mainroad": "yes" if mainroad else "no",
            "guestroom": "yes" if guestroom else "no",
            "basement": "yes" if basement else "no",
            "hotwaterheating": "yes" if hotwaterheating else "no",
            "airconditioning": "yes" if airconditioning else "no",
        }
        input_df = pd.DataFrame([user_input])[FEATURE_COLS]
        active_pipeline = bundle["pipelines"][selected_model]
        predicted_price = float(active_pipeline.predict(input_df)[0])
        predicted_price = max(0.0, predicted_price)
        mae = selected_metrics["mae"]
        low_est = max(0.0, predicted_price - mae)
        high_est = predicted_price + mae
        price_per_sqft = predicted_price / max(1, area)

        with right_col:
            st.subheader("Valuation Estimate")
            st.markdown(
                f"""
                <div class="prediction-hero">
                    <div class="prediction-label">Estimated Market Price ({selected_model})</div>
                    <div class="prediction-value">{format_currency(predicted_price, currency_symbol)}</div>
                    <div class="prediction-sub">
                        Typical error band (±MAE): <b>{format_currency(low_est, currency_symbol)}</b> – <b>{format_currency(high_est, currency_symbol)}</b>
                        &nbsp;|&nbsp; Price / sq.ft.: <b>{format_currency(price_per_sqft, currency_symbol)}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("##### Cross-Model Comparison for This Property")
            model_preds = []
            for name, pipe in bundle["pipelines"].items():
                pred = max(0.0, float(pipe.predict(input_df)[0]))
                model_preds.append(
                    {
                        "Model": f"{name} ★" if name == best_name else name,
                        "Predicted Price": pred,
                        "Formatted": format_currency(pred, currency_symbol),
                        "Test R²": round(bundle["metrics"][name]["r2"], 4),
                    }
                )
            pred_table = pd.DataFrame(model_preds)
            st.dataframe(
                pred_table[["Model", "Formatted", "Test R²"]].rename(
                    columns={"Formatted": "Predicted Price"}
                ),
                width="stretch",
                hide_index=True,
            )

            st.markdown("##### What-If Amenity Impact")
            what_if_df = compute_amenity_what_if(active_pipeline, user_input)
            what_if_df["Formatted Impact"] = what_if_df["Price Change"].apply(
                lambda x: f"{'+' if x >= 0 else '-'}{format_currency(abs(x), currency_symbol)}"
            )
            st.dataframe(
                what_if_df[["Amenity", "Current", "If Toggled To", "Formatted Impact"]],
                width="stretch",
                hide_index=True,
            )

        st.divider()
        st.subheader("Comparable Properties in Dataset")
        comps = find_similar_houses(df, user_input, top_k=5)
        st.dataframe(comps, width="stretch", hide_index=True)

    with tab_perf:
        st.subheader("Scikit-Learn Model Benchmark")
        rows = []
        for name, m in bundle["metrics"].items():
            rows.append(
                {
                    "Model": f"{name} ★" if name == best_name else name,
                    "5-Fold CV R²": m["cv_r2_mean"],
                    "Test R²": m["r2"],
                    "Test MAE": m["mae"],
                    "Test RMSE": m["rmse"],
                    "MAPE (%)": m["mape"] * 100,
                }
            )
        bench_df = pd.DataFrame(rows).sort_values("5-Fold CV R²", ascending=False)
        st.dataframe(
            bench_df.style.format(
                {
                    "5-Fold CV R²": "{:.4f}",
                    "Test R²": "{:.4f}",
                    "Test MAE": "{:,.0f}",
                    "Test RMSE": "{:,.0f}",
                    "MAPE (%)": "{:.2f}%",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        p1, p2 = st.columns(2)
        with p1:
            actual = np.array(bundle["test_actual"])
            preds = np.array(bundle["test_predictions"][selected_model])
            eval_df = pd.DataFrame({"Actual": actual, "Predicted": preds})
            fig_scatter = px.scatter(
                eval_df,
                x="Actual",
                y="Predicted",
                title=f"Actual vs. Predicted Price ({selected_model})",
                opacity=0.75,
            )
            min_v = float(min(actual.min(), preds.min()))
            max_v = float(max(actual.max(), preds.max()))
            fig_scatter.add_trace(
                go.Scatter(
                    x=[min_v, max_v],
                    y=[min_v, max_v],
                    mode="lines",
                    name="Ideal Fit",
                    line=dict(dash="dash", color="crimson"),
                )
            )
            st.plotly_chart(fig_scatter, width="stretch")

        with p2:
            imp_rows = bundle["feature_importances"].get(selected_model, [])
            if imp_rows:
                imp_df = pd.DataFrame(imp_rows).sort_values("importance", ascending=True)
                fig_imp = px.bar(
                    imp_df,
                    x="importance",
                    y="feature",
                    orientation="h",
                    title=f"Relative Feature Importance ({selected_model})",
                    labels={"importance": "Normalized Importance", "feature": "Feature"},
                )
                st.plotly_chart(fig_imp, width="stretch")

    with tab_explore:
        st.subheader("Housing Market Dataset Overview")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Listings", f"{len(df):,}")
        k2.metric("Median Price", format_currency(float(df[TARGET_COL].median()), currency_symbol))
        k3.metric("Median Area", f"{int(df['area'].median()):,} sq.ft.")
        median_pps = float((df[TARGET_COL] / df["area"]).median())
        k4.metric("Median Price / sq.ft.", format_currency(median_pps, currency_symbol))

        e1, e2 = st.columns(2)
        with e1:
            fig_hist = px.histogram(
                df,
                x="price",
                nbins=30,
                title="Price Distribution",
                labels={"price": "Price"},
            )
            st.plotly_chart(fig_hist, width="stretch")

        with e2:
            color_by = st.selectbox(
                "Color Scatter Plot By",
                options=["airconditioning", "bedrooms", "stories", "mainroad", "basement"],
                index=0,
            )
            fig_area = px.scatter(
                df,
                x="area",
                y="price",
                color=color_by,
                hover_data=["bedrooms", "bathrooms", "stories"],
                title=f"Area vs. Price (colored by {color_by})",
            )
            st.plotly_chart(fig_area, width="stretch")

        amenity_rows = []
        for col in BINARY_COLS:
            grouped = df.groupby(col)[TARGET_COL].mean()
            for status in ["yes", "no"]:
                if status in grouped.index:
                    amenity_rows.append(
                        {
                            "Amenity": col,
                            "Has Feature": status.upper(),
                            "Average Price": float(grouped[status]),
                        }
                    )
        amenity_df = pd.DataFrame(amenity_rows)
        fig_amen = px.bar(
            amenity_df,
            x="Amenity",
            y="Average Price",
            color="Has Feature",
            barmode="group",
            title="Average House Price by Amenity",
        )
        st.plotly_chart(fig_amen, width="stretch")

        with st.expander("Browse Raw Dataset"):
            st.dataframe(df, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
