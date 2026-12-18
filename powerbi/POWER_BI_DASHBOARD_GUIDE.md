# Power BI Dashboard Blueprint — FoodWiseAI (Maximum 4 Pages)

This guide maps the clean summary CSVs exported by the three Google Colab notebooks into a focused **4-page Power BI dashboard**. All DAX formulas are ready to paste from [`DAX_Measures.dax`](DAX_Measures.dax).

## Data Tables to Import (`data/summaries/`)

| CSV File | Source Notebook | Used On |
| :--- | :--- | :--- |
| `eda_m5_state_store_category.csv` | `01_EDA_M5_and_Fruits.ipynb` | Page 1 |
| `eda_m5_monthly_seasonality.csv` | `01_EDA_M5_and_Fruits.ipynb` | Page 2 |
| `eda_m5_day_of_week_snap.csv` | `01_EDA_M5_and_Fruits.ipynb` | Page 2 |
| `eda_fruits_class_counts.csv` | `01_EDA_M5_and_Fruits.ipynb` | Page 4 |
| `ml_model_comparison.csv` | `02_ML_M5_Sales_Forecasting.ipynb` | Page 3 |
| `ml_actual_vs_predicted_sample.csv` | `02_ML_M5_Sales_Forecasting.ipynb` | Page 3 |
| `ml_feature_importance.csv` | `02_ML_M5_Sales_Forecasting.ipynb` | Page 3 |
| `ml_top_error_items.csv` | `02_ML_M5_Sales_Forecasting.ipynb` | Page 3 |
| `dl_model_comparison.csv` | `03_DL_Fruits_ANN_vs_CNN.ipynb` | Page 4 |
| `dl_per_class_metrics.csv` | `03_DL_Fruits_ANN_vs_CNN.ipynb` | Page 4 |
| `dl_confusion_summary.csv` | `03_DL_Fruits_ANN_vs_CNN.ipynb` | Page 4 |

---

## Page 1: Executive Overview
**Business Question:** *Which Walmart states, stores, and product categories drive the highest sales volume and revenue?*

- **Top KPI Cards:** `Total Units Sold`, `Total Revenue`, `Avg Daily Units per Store`, `Avg Selling Price`, `Active Stores`
- **Visuals:**
  1. **Clustered Bar Chart:** `Total Revenue` by `state_id` (`CA`, `TX`, `WI`)
  2. **Column Chart:** `Total Units Sold` by `store_id` colored by `state_id`
  3. **Donut / Treemap:** `Revenue Share %` by `cat_id` (`FOODS`, `HOBBIES`, `HOUSEHOLD`)
  4. **Summary Matrix:** `state_id` → `store_id` → `cat_id` showing `Total Units Sold`, `Avg Daily Units`, and `Avg Selling Price`
- **Slicers:** `state_id`, `cat_id`, `store_id`

---

## Page 2: Time, Pricing & Events
**Business Question:** *How do seasonality, day of week, selling prices, public events, and SNAP benefits affect daily customer demand?*

- **Top KPI Cards:** `Monthly Total Units`, `Monthly Avg Price`, `SNAP Uplift %`, `Event Day Avg Units`
- **Visuals:**
  1. **Line & Clustered Column Chart:** Monthly `total_units_sold` (bars) vs. `avg_sell_price` (line) by `year_month`
  2. **Clustered Column Chart:** `avg_daily_units` by `weekday` (`Saturday` → `Friday`), legend = `snap_flag` (`0` vs. `1`)
  3. **Bar Chart:** `avg_daily_units` on Event Days vs. Regular Days (`has_event`)
  4. **Scatter Plot:** `avg_sell_price` (X) vs. `total_units_sold` (Y) colored by `cat_id`
- **Slicers:** `state_id`, `year`, `cat_id`, `snap_flag`

---

## Page 3: ML Forecast & Model Comparison
**Business Question:** *Which machine learning model forecasts Walmart daily sales most accurately, what drives predictions, and which products carry the highest forecast error?*

- **Top KPI Cards:** `Best Model RMSE`, `Best Model MAE`, `Best Model R2`, `Forecast Bias`
- **Visuals:**
  1. **Table / Leaderboard:** `model` ranked by `RMSE` (ascending) showing `MAE`, `RMSE`, and `R2` (including `Linear Regression`, `Decision Tree`, `Random Forest`, `Gradient Boosting`, and `XGBoost`)
  2. **Dual Line Chart:** `actual_sales` vs. `predicted_sales` across test `date` (from the best model)
  3. **Horizontal Bar Chart:** Top 15 `feature`s by `importance` (`ml_feature_importance`)
  4. **Bar Chart / Table:** Top 10 highest-error items (`item_id`, `cat_id`, `item_rmse`, `item_mae`) for inventory buffer planning
- **Slicers:** `model`, `state_id`, `cat_id`

---

## Page 4: Fruit Quality DL Summary
**Business Question:** *How much better does CNN detect fresh vs. rotten fruit compared to ANN, which fruits are most rot-prone or misclassified, and how does this reduce retail food waste?*

- **Top KPI Cards:** `Best DL Test Accuracy`, `Best DL Macro F1`, `Accuracy Gain (CNN vs ANN)`, `Avg Rotten Recall`, `Waste Risk Score`
- **Visuals:**
  1. **Grouped Column Chart:** `ANN` vs. `CNN` across `test_accuracy`, `macro_precision`, `macro_recall`, and `macro_f1`
  2. **Horizontal Bar Chart:** `class_name` image counts from `eda_fruits_class_counts` (highlights **Class Imbalance**)
  3. **Heatmap / Matrix:** `true_class` vs. `predicted_class` error pairs (`dl_confusion_summary`) showing the most frequently confused fruits
  4. **Table:** Lowest-`recall` rotten classes (`dl_per_class_metrics`) translated into **Actionable Waste-Reduction Priority** (inspect shelves earlier / automate sorting first)
- **Slicers:** `model` (`ANN` vs. `CNN`), `condition` (`Fresh` vs. `Rotten`), `fruit_type`
