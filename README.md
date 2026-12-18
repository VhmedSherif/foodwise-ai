# FoodWiseAI — Walmart Sales Forecasting & Fruit Quality Analytics

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/ML-XGBoost%20%2B%20Time--Based%20Split-0F3B2E)
![TensorFlow](https://img.shields.io/badge/DL-ANN%20vs%20CNN%20(Keras)-FF6F00?logo=tensorflow&logoColor=white)
![Power BI](https://img.shields.io/badge/Power%20BI-4--Page%20Dashboard-F2C811)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20App-FF4B4B?logo=streamlit&logoColor=white)

End-to-end retail analytics project built for the **NTI `Alexandria_AI_for_Business_14Nov`** course, combining **M5 Forecasting - Accuracy (Walmart)** daily sales forecasting with **Fresh & Rotten Fruits (`bdd69gyhv8`)** computer vision quality inspection, a **4-page Power BI blueprint**, and an interactive **Streamlit** app.

---

## 1. Repository Structure

```text
foodwise-ai/
├── notebooks/
│   ├── 01_EDA_M5_and_Fruits.ipynb       # Direct Google Drive EDA (both datasets)
│   ├── 02_ML_M5_Sales_Forecasting.ipynb # 5-model time-based ML + XGBoost GridSearchCV
│   └── 03_DL_Fruits_ANN_vs_CNN.ipynb    # Original-only split + ANN vs. CNN (Keras)
├── powerbi/
│   ├── POWER_BI_DASHBOARD_GUIDE.md      # 4-page dashboard layout, KPIs & business questions
│   └── DAX_Measures.dax                 # Ready-to-use DAX formulas
├── data/
│   └── summaries/                       # Lightweight exported CSVs for Power BI & Streamlit
├── models/                              # Trained .joblib / .keras models (ignored by Git)
├── app/
│   └── streamlit_app.py                 # Interactive EDA, ML, CNN & Power BI app
├── requirements.txt
├── .gitignore                           # Excludes raw data, huge CSVs, images & heavy weights
└── README.md
```

---

## 2. Data Sources (Google Drive Only — No Local Raw Downloads)

All raw files live in Google Drive under `FoodWiseAI/data/raw/`:

| Dataset | Drive Folder / Files | Used In | Anti-Leakage Rule |
| :--- | :--- | :--- | :--- |
| **M5 Forecasting - Accuracy (Walmart)** | `m5/`: `sales_train_validation.csv`, `calendar.csv`, `sell_prices.csv` | EDA, ML, Power BI | **Chronological time-based split** (80% earlier dates → Train, 20% later dates → Test) **before** scaling/encoding via `Pipeline` + `ColumnTransformer`. |
| **Fresh & Rotten Fruits (Mendeley `bdd69gyhv8`)** | `fruits/bdd69gyhv8-1/`: `Original Image.zip` (16 classes) | Image EDA, DL, Power BI | **Only `Original Image.zip`** is used (`Augmented Image.zip` is excluded). Images are split **70/15/15 first**, and augmentation is applied **only to the training set**. |

---

## 3. Core Project Stages

1. **EDA (`notebooks/01_EDA_M5_and_Fruits.ipynb`)**
   - M5: shape, missing values, duplicates, price IQR outliers, state/store/category comparisons, seasonality, day-of-week, events & `SNAP` impact.
   - Fruits: 16-class imbalance check, image dimension summary, and Fresh vs. Rotten visual grids.
2. **ML (`notebooks/02_ML_M5_Sales_Forecasting.ipynb`)**
   - Smart fast sample (250 items across 10 stores, last 365 days) with past-only lag/rolling features (`lag_7`, `lag_28`, `rolling_mean_7`, `rolling_mean_28`).
   - Compares **`Linear Regression`**, **`Decision Tree`**, **`Random Forest`**, **`Gradient Boosting`**, and **`XGBoost`** (lightweight `GridSearchCV` + `TimeSeriesSplit`).
   - Evaluated on **`RMSE`**, **`MAE`**, and **`R2`** + `Feature Importance` plot.
3. **DL (`notebooks/03_DL_Fruits_ANN_vs_CNN.ipynb`)**
   - Compares baseline **`ANN`** vs. **`CNN`** (`Conv2D` + `BatchNormalization` + `MaxPooling2D` + `Dropout` + `Adam`).
   - Evaluated on untouched Test set: `Accuracy`, `Precision`, `Recall`, `F1-Score`, `Confusion Matrix`, `Loss / Accuracy` curves, and correct/incorrect samples.
4. **Power BI (`powerbi/` — Maximum 4 Pages)**
   - **Page 1:** Executive Overview (states, stores, categories).
   - **Page 2:** Time, Pricing & Events (seasonality, price impact, day-of-week, events & `SNAP`).
   - **Page 3:** ML Forecast & Model Comparison (including `XGBoost`, actual vs. predicted, top error items).
   - **Page 4:** Fruit Quality DL Summary (`ANN` vs. `CNN`, misclassified/rot-prone fruits, waste reduction impact).

---

## 4. How to Run

### Step 1: Run Notebooks in Google Colab
1. Ensure the `FoodWiseAI` folder is available inside `MyDrive` (or update `DRIVE_ROOT` at the top of each notebook).
2. Open and run the notebooks in order in **Google Colab**:
   - `01_EDA_M5_and_Fruits.ipynb` (CPU)
   - `02_ML_M5_Sales_Forecasting.ipynb` (CPU)
   - `03_DL_Fruits_ANN_vs_CNN.ipynb` (**T4 GPU recommended**)
3. Copy the exported lightweight files from `FoodWiseAI/outputs/summaries/` into `data/summaries/`, and copy `best_ml_model.joblib`, `best_cnn_fruits.keras`, and `class_names.json` from `FoodWiseAI/outputs/models/` into `models/`.

### Step 2: Run the Streamlit App Locally
```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

### Step 3: Build / Refresh the 4-Page Power BI Dashboard
1. Import the CSVs from `data/summaries/` into Power BI Desktop.
2. Paste the measures from [`powerbi/DAX_Measures.dax`](powerbi/DAX_Measures.dax).
3. Follow the 4-page layout in [`powerbi/POWER_BI_DASHBOARD_GUIDE.md`](powerbi/POWER_BI_DASHBOARD_GUIDE.md).
