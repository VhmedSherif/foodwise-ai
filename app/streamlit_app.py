"""
FoodWiseAI — NTI Alexandria_AI_for_Business_14Nov
Clean, interactive Streamlit app covering:
1. EDA Summaries & Charts (M5 Walmart + Fresh & Rotten Fruits)
2. ML Model Comparison & Interactive Sales Prediction (XGBoost / Best Model)
3. Image Upload Classifier (Fresh vs. Rotten using trained CNN)
4. 4-Page Power BI Summary & Business Questions
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import streamlit as st

sns.set_theme(style="whitegrid")

# Paths relative to repo root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUMMARY_DIR = os.path.join(BASE_DIR, "data", "summaries")
MODELS_DIR = os.path.join(BASE_DIR, "models")

st.set_page_config(
    page_title="FoodWiseAI — Retail Sales & Fruit Quality",
    page_icon="🥦",
    layout="wide",
)


def load_csv(filename):
    path = os.path.join(SUMMARY_DIR, filename)
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


@st.cache_resource
def load_ml_model():
    model_path = os.path.join(MODELS_DIR, "best_ml_model.joblib")
    if os.path.exists(model_path):
        import joblib
        return joblib.load(model_path)
    return None


@st.cache_resource
def load_cnn_and_classes():
    model_path = os.path.join(MODELS_DIR, "best_cnn_fruits.keras")
    cls_path = os.path.join(MODELS_DIR, "class_names.json")
    if os.path.exists(model_path) and os.path.exists(cls_path):
        import tensorflow as tf
        model = tf.keras.models.load_model(model_path)
        with open(cls_path, "r", encoding="utf-8") as f:
            class_names = json.load(f)
        return model, class_names
    return None, None


# ------------------------------------------------------------------
# Header & Sidebar Status
# ------------------------------------------------------------------
st.title("🥦 FoodWiseAI — Walmart Sales & Fruit Quality Analytics")
st.caption(
    "NTI `Alexandria_AI_for_Business_14Nov` • End-to-End Project "
    "(EDA • Time-Based ML with XGBoost • ANN vs. CNN • 4-Page Power BI)"
)

with st.sidebar:
    st.header("Project Assets Status")
    expected_csvs = [
        "eda_m5_state_store_category.csv",
        "eda_m5_monthly_seasonality.csv",
        "eda_m5_day_of_week_snap.csv",
        "eda_fruits_class_counts.csv",
        "ml_model_comparison.csv",
        "ml_actual_vs_predicted_sample.csv",
        "ml_feature_importance.csv",
        "ml_top_error_items.csv",
        "dl_model_comparison.csv",
        "dl_per_class_metrics.csv",
        "dl_confusion_summary.csv",
    ]
    found_csvs = sum(os.path.exists(os.path.join(SUMMARY_DIR, f)) for f in expected_csvs)
    st.write(f"Summary CSVs found: **{found_csvs} / {len(expected_csvs)}**")
    st.write(
        "ML model (`best_ml_model.joblib`):",
        "✅ Ready" if os.path.exists(os.path.join(MODELS_DIR, "best_ml_model.joblib")) else "⏳ Run Notebook 02",
    )
    st.write(
        "CNN model (`best_cnn_fruits.keras`):",
        "✅ Ready" if os.path.exists(os.path.join(MODELS_DIR, "best_cnn_fruits.keras")) else "⏳ Run Notebook 03",
    )
    st.markdown("---")
    st.info(
        "Run the 3 Colab notebooks first, then copy the exported files from "
        "`FoodWiseAI/outputs/summaries/` into `data/summaries/` and model files into `models/`."
    )

tab1, tab2, tab3, tab4 = st.tabs([
    "1. EDA Overview",
    "2. ML Sales Forecasting",
    "3. Fruit Quality (CNN)",
    "4. Power BI Blueprint (4 Pages)",
])


# ------------------------------------------------------------------
# TAB 1: EDA SUMMARIES & CHARTS
# ------------------------------------------------------------------
with tab1:
    st.subheader("Exploratory Data Analysis — M5 Walmart & Fruits Dataset")

    ssc_df = load_csv("eda_m5_state_store_category.csv")
    monthly_df = load_csv("eda_m5_monthly_seasonality.csv")
    dow_df = load_csv("eda_m5_day_of_week_snap.csv")
    fruit_counts = load_csv("eda_fruits_class_counts.csv")

    if ssc_df is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Units Sold", f"{ssc_df['total_units_sold'].sum():,.0f}")
        c2.metric("Total Revenue", f"${ssc_df['total_revenue'].sum():,.0f}")
        c3.metric("Active Stores", f"{ssc_df['store_id'].nunique()}")

        col_a, col_b = st.columns(2)
        with col_a:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.barplot(data=ssc_df, x="state_id", y="total_revenue", estimator=sum, errorbar=None, ax=ax, palette="Blues_d")
            ax.set_title("Total Revenue by State")
            ax.set_ylabel("Revenue ($)")
            st.pyplot(fig)
        with col_b:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.barplot(data=ssc_df, x="cat_id", y="total_revenue", estimator=sum, errorbar=None, ax=ax, palette="Set2")
            ax.set_title("Total Revenue by Category")
            ax.set_ylabel("Revenue ($)")
            st.pyplot(fig)
    else:
        st.warning("Missing `data/summaries/eda_m5_state_store_category.csv`. Run `01_EDA_M5_and_Fruits.ipynb` in Colab first.")

    if monthly_df is not None:
        m_tot = monthly_df.groupby("year_month", as_index=False)["total_units_sold"].sum()
        fig, ax = plt.subplots(figsize=(10, 3.8))
        sns.lineplot(data=m_tot, x="year_month", y="total_units_sold", marker="o", color="teal", ax=ax)
        ax.set_title("Monthly Total Units Sold")
        ax.tick_params(axis="x", rotation=45)
        st.pyplot(fig)

    if dow_df is not None:
        weekday_order = ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
        fig, ax = plt.subplots(figsize=(9, 3.8))
        sns.barplot(data=dow_df, x="weekday", y="avg_daily_units", hue="snap_flag",
                    order=weekday_order, errorbar=None, ax=ax, palette="Paired")
        ax.set_title("Average Daily Units by Day of Week & SNAP Flag")
        st.pyplot(fig)

    st.markdown("### Fresh & Rotten Fruits (`bdd69gyhv8`) — Class Distribution")
    if fruit_counts is not None:
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(data=fruit_counts, y="class_name", x="image_count", hue="condition",
                    palette={"Fresh": "#2ecc71", "Rotten": "#e74c3c"}, dodge=False, ax=ax)
        ax.set_title("Original Image Counts Across All 16 Fruit Classes")
        st.pyplot(fig)
    else:
        st.warning("Missing `data/summaries/eda_fruits_class_counts.csv`. Run `01_EDA_M5_and_Fruits.ipynb` in Colab first.")


# ------------------------------------------------------------------
# TAB 2: ML COMPARISON & INTERACTIVE PREDICTION
# ------------------------------------------------------------------
with tab2:
    st.subheader("M5 Walmart Sales Forecasting — Model Comparison & Prediction")
    st.caption("Uses a strict chronological **time-based Train/Test split** before preprocessing (`Pipeline` + `ColumnTransformer`).")

    ml_comp = load_csv("ml_model_comparison.csv")
    ml_fi = load_csv("ml_feature_importance.csv")
    ml_avp = load_csv("ml_actual_vs_predicted_sample.csv")
    ml_err = load_csv("ml_top_error_items.csv")

    if ml_comp is not None:
        st.markdown("#### Model Leaderboard (Sorted by Lowest `RMSE`)")
        st.dataframe(ml_comp, use_container_width=True, hide_index=True)

        best_row = ml_comp.iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Best Model", str(best_row["model"]))
        c2.metric("RMSE", f"{best_row['RMSE']:.4f}")
        c3.metric("MAE", f"{best_row['MAE']:.4f}")
        c4.metric("R2", f"{best_row['R2']:.4f}")
    else:
        st.warning("Missing `data/summaries/ml_model_comparison.csv`. Run `02_ML_M5_Sales_Forecasting.ipynb` in Colab first.")

    col_l, col_r = st.columns(2)
    with col_l:
        if ml_avp is not None:
            daily = ml_avp.groupby("date", as_index=False)[["actual_sales", "predicted_sales"]].sum()
            fig, ax = plt.subplots(figsize=(6.5, 4))
            ax.plot(daily["date"], daily["actual_sales"], label="Actual", linewidth=2)
            ax.plot(daily["date"], daily["predicted_sales"], label="Predicted", linestyle="--", linewidth=2)
            ax.set_title("Actual vs. Predicted Daily Sales (Sample)")
            ax.tick_params(axis="x", rotation=45)
            ax.legend()
            st.pyplot(fig)
    with col_r:
        if ml_fi is not None:
            fig, ax = plt.subplots(figsize=(6.5, 4))
            sns.barplot(data=ml_fi.head(12), x="importance", y="feature", palette="viridis", ax=ax)
            ax.set_title("Top 12 Feature Importances")
            st.pyplot(fig)

    if ml_err is not None:
        with st.expander("View Top Highest-Error Items"):
            st.dataframe(ml_err.head(15), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("#### Interactive Daily Sales Prediction")
    ml_model = load_ml_model()
    if ml_model is None:
        st.info("Place `best_ml_model.joblib` inside `models/` (exported from Notebook 02) to enable live predictions.")
    else:
        with st.form("sales_pred_form"):
            p1, p2, p3 = st.columns(3)
            state_id = p1.selectbox("State", ["CA", "TX", "WI"])
            store_id = p2.selectbox("Store", ["CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3"])
            cat_id = p3.selectbox("Category", ["FOODS", "HOBBIES", "HOUSEHOLD"])

            p4, p5, p6 = st.columns(3)
            dept_id = p4.text_input("Department ID", value="FOODS_3")
            sell_price = p5.number_input("Sell Price ($)", min_value=0.1, value=3.50, step=0.25)
            month = p6.slider("Month", 1, 12, 6)

            p7, p8, p9 = st.columns(3)
            year = p7.selectbox("Year", [2015, 2016], index=1)
            dayofweek = p8.slider("Day of Week (0=Mon ... 6=Sun)", 0, 6, 5)
            snap_flag = p9.selectbox("SNAP Benefit Day?", [0, 1])

            p10, p11, p12 = st.columns(3)
            has_event = p10.selectbox("Public Event Day?", [0, 1])
            lag_7 = p11.number_input("Sales 7 Days Ago (lag_7)", min_value=0.0, value=4.0, step=1.0)
            lag_28 = p12.number_input("Sales 28 Days Ago (lag_28)", min_value=0.0, value=3.0, step=1.0)

            p13, p14 = st.columns(2)
            rolling_mean_7 = p13.number_input("7-Day Rolling Avg", min_value=0.0, value=4.2, step=0.5)
            rolling_mean_28 = p14.number_input("28-Day Rolling Avg", min_value=0.0, value=3.8, step=0.5)

            submitted = st.form_submit_button("Predict Daily Units Sold")

        if submitted:
            row = pd.DataFrame([{
                "sell_price": sell_price,
                "month": month,
                "year": year,
                "dayofweek": dayofweek,
                "is_weekend": int(dayofweek in [5, 6]),
                "snap_flag": snap_flag,
                "has_event": has_event,
                "lag_7": lag_7,
                "lag_28": lag_28,
                "rolling_mean_7": rolling_mean_7,
                "rolling_mean_28": rolling_mean_28,
                "state_id": state_id,
                "store_id": store_id,
                "cat_id": cat_id,
                "dept_id": dept_id,
            }])
            pred = max(0.0, float(ml_model.predict(row)[0]))
            st.success(f"Estimated Daily Sales: **{pred:.2f} units** (≈ **${pred * sell_price:.2f}** revenue)")


# ------------------------------------------------------------------
# TAB 3: FRUIT QUALITY CLASSIFIER (ANN VS CNN)
# ------------------------------------------------------------------
with tab3:
    st.subheader("Fresh & Rotten Fruits — `ANN` vs. `CNN` Classification")
    st.caption("Original images are split into Train / Val / Test **first**, and augmentation runs **only on Train**.")

    dl_comp = load_csv("dl_model_comparison.csv")
    dl_pc = load_csv("dl_per_class_metrics.csv")

    if dl_comp is not None:
        st.markdown("#### Model Comparison (`ANN` vs. `CNN`)")
        st.dataframe(dl_comp, use_container_width=True, hide_index=True)

        melted = dl_comp.melt(
            id_vars="model",
            value_vars=["test_accuracy", "macro_precision", "macro_recall", "macro_f1"],
            var_name="metric",
            value_name="score",
        )
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(data=melted, x="metric", y="score", hue="model", ax=ax, palette="Set2")
        ax.set_ylim(0, 1.05)
        ax.set_title("ANN vs. CNN Performance on Test Set")
        st.pyplot(fig)
    else:
        st.warning("Missing `data/summaries/dl_model_comparison.csv`. Run `03_DL_Fruits_ANN_vs_CNN.ipynb` in Colab first.")

    if dl_pc is not None:
        with st.expander("View Per-Class Precision / Recall / F1 (Lowest Recall First)"):
            st.dataframe(dl_pc, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("#### Upload a Fruit Image (`Fresh` vs. `Rotten` Prediction)")
    uploaded = st.file_uploader("Upload a fruit photo (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is not None:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, caption="Uploaded Image", width=280)

        cnn_model, class_names = load_cnn_and_classes()
        if cnn_model is None or class_names is None:
            st.info(
                "Place `best_cnn_fruits.keras` and `class_names.json` inside `models/` "
                "(exported from Notebook 03) to run live CNN predictions."
            )
        else:
            resized = img.resize((128, 128))
            arr = np.expand_dims(np.array(resized, dtype=np.float32) / 255.0, axis=0)
            probs = cnn_model.predict(arr, verbose=0)[0]
            top_idx = int(np.argmax(probs))
            pred_class = class_names[top_idx]
            confidence = float(probs[top_idx]) * 100
            status = "Rotten 🔴" if "rotten" in pred_class.lower() else "Fresh 🟢"

            st.success(f"Prediction: **{pred_class}** ({status}) — Confidence: **{confidence:.1f}%**")
            top3 = pd.DataFrame({
                "class_name": class_names,
                "probability_pct": np.round(probs * 100, 2),
            }).sort_values("probability_pct", ascending=False).head(3)
            st.dataframe(top3, use_container_width=True, hide_index=True)


# ------------------------------------------------------------------
# TAB 4: POWER BI BLUEPRINT (MAXIMUM 4 PAGES)
# ------------------------------------------------------------------
with tab4:
    st.subheader("Power BI Dashboard Summary — Maximum 4 Pages")
    st.write(
        "Full DAX measures are stored in `powerbi/DAX_Measures.dax`, and visual layouts "
        "are documented in `powerbi/POWER_BI_DASHBOARD_GUIDE.md`."
    )

    pages = [
        {
            "Page": "Page 1 — Executive Overview",
            "Business Question": "Which Walmart states, stores, and product categories drive the highest sales volume and revenue?",
            "Key KPIs": "Total Units Sold, Total Revenue, Avg Daily Units/Store, Avg Selling Price, Active Stores",
            "Main Visuals": "Revenue by State, Units by Store, Revenue Share by Category, State→Store→Category Matrix",
        },
        {
            "Page": "Page 2 — Time, Pricing & Events",
            "Business Question": "How do seasonality, day of week, selling prices, events, and SNAP benefits affect daily demand?",
            "Key KPIs": "Monthly Total Units, Monthly Avg Price, SNAP Uplift %, Event Day Avg Units",
            "Main Visuals": "Monthly Sales vs. Price Combo, Day-of-Week vs. SNAP, Event vs. Regular Day, Price vs. Units Scatter",
        },
        {
            "Page": "Page 3 — ML Forecast & Model Comparison",
            "Business Question": "Which ML model forecasts sales most accurately, what drives predictions, and which items have the highest error?",
            "Key KPIs": "Best Model RMSE, Best Model MAE, Best Model R2, Forecast Bias",
            "Main Visuals": "5-Model Leaderboard (incl. XGBoost), Actual vs. Predicted Line, Top 15 Feature Importances, Top Error Items",
        },
        {
            "Page": "Page 4 — Fruit Quality DL Summary",
            "Business Question": "How much better is CNN vs. ANN, which fruits are most misclassified or rot-prone, and how does this cut food waste?",
            "Key KPIs": "Best DL Test Accuracy, Best DL Macro F1, Accuracy Gain (CNN vs. ANN), Avg Rotten Recall, Waste Risk Score",
            "Main Visuals": "ANN vs. CNN Metrics Chart, 16-Class Image Balance, Confusion Error Matrix, Lowest-Recall Rotten Fruits",
        },
    ]
    st.dataframe(pd.DataFrame(pages), use_container_width=True, hide_index=True)
