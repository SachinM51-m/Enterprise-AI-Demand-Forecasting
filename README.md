# AI-Powered Demand Forecasting & Inventory Optimization System

An enterprise-grade, end-to-end Python solution integrating Machine Learning demand forecasting with Operations Research inventory management models (similar to features found in SAP Integrated Business Planning (IBP) and Materials Management (MM) modules).

Developed using the Walmart Store Sales Forecasting dataset, this system predicts future product demand and automates purchasing/replenishment recommendations to minimize stockout probabilities and carrying costs.

---

## 🚀 Key Features
1. **Robust Feature Engineering Pipeline**: Preprocesses historical sales, store characteristics, and macroeconomic factors. Avoids time-series data leakage in multi-step lookaheads using **Seasonal Year-Over-Year Lags** (`lag_52`, `lag_53`) and rolling statistics.
2. **High-Performance ML Model**: Trains a tuned **XGBoost Regressor** on chronological splits to predict weekly demand.
3. **Operations Research Replenishment Logic**: Translates ML demand forecasts directly into operational parameters:
   - **Safety Stock (SS)**: Dynamic protection buffer using demand variance and lead times.
   - **Reorder Point (ROP)**: Triggers replenishment based on lead-time demand + safety stock.
   - **Economic Order Quantity (EOQ)**: Calculates cost-optimal replenishment sizes balancing order setup vs. carrying costs.
4. **Replenishment Dashboard**: Premium, interactive Streamlit frontend with Plotly visualizations, inventory cost curves, dynamic KPI cards, and reorder warnings.

---

## 🧮 Inventory Optimization Framework

The business logic implemented in `src/inventory_optimizer.py` mirrors enterprise ERP logic:

### 1. Safety Stock ($SS$)
Protects against stockouts caused by demand volatility during replenishment lead times:
$$SS = Z \times \sigma_{demand} \times \sqrt{L}$$
Where:
- $Z$: Service level factor (e.g., $1.645$ for 95% service fill rate).
- $\sigma_{demand}$: Standard deviation of demand (weekly sales variation).
- $L$: Replenishment lead time in weeks.

### 2. Reorder Point ($ROP$)
The inventory threshold that triggers a restock request:
$$ROP = (\bar{d} \times L) + SS$$
Where:
- $\bar{d}$: Projected weekly average demand.
- $L$: Lead time in weeks.
- $SS$: Safety Stock.

### 3. Economic Order Quantity ($EOQ$)
Calculates the optimal order size that minimizes total annual inventory costs (ordering setup costs + holding costs):
$$EOQ = \sqrt{\frac{2 \times D \times S}{H}}$$
Where:
- $D$: Annual demand ($D = \bar{d} \times 52$).
- $S$: Fixed cost to place an order (shipping, admin setup, transaction costs).
- $H$: Annual cost to hold one unit in inventory ($H = \text{unit\_price} \times \text{carrying\_cost\_rate}$).

---

## 📁 Project Structure

```text
demand_forecasting_system/
│
├── data/                         # Raw Kaggle data files
│   ├── train.csv                 # Historical weekly sales records
│   ├── features.csv              # Regional macroeconomic metrics
│   └── stores.csv                # Store departments metadata
│
├── models/                       # Directory for serialized models & metrics
│   ├── demand_forecast_model.pkl # Trained XGBoost model binary
│   ├── evaluation_metrics.json   # MAE, RMSE, R2, and WMAE records
│   ├── feature_importance.csv    # Feature importance analysis
│   └── store_dept_averages.csv   # Historical average demand per node
│
├── src/                          # Modular Python source code
│   ├── __init__.py
│   ├── utils.py                  # Standard logging & path helper
│   ├── data_preprocessing.py     # ETL pipeline, imputation, lag calculations
│   ├── model_training.py         # XGBoost model training and evaluation
│   └── inventory_optimizer.py    # Inventory math models (SS, ROP, EOQ)
│
├── app/                          # Interactive Streamlit dashboard
│   └── app.py
│
└── requirements.txt              # Project package requirements
```

---

## ⚙️ Installation & Execution

### 1. Environment Setup
Clone this repository and install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Run Data Preprocessing & Model Training
Execute the training pipeline. This processes the raw data, trains the XGBoost Regressor model, evaluates metrics, and serializes the model artifacts:
```bash
python src/model_training.py
```

### 3. Start the Interactive Dashboard
Launch the Streamlit web application:
```bash
streamlit run app/app.py
```

---

## 🧠 Resume Highlights (Tailored for SAP Labs)
*Copy and adapt these bullet points to customize your resume for enterprise/ERP roles:*

- **Developed an End-to-End Supply Chain Replenishment System**: Engineered a modular Python application integrating **XGBoost machine learning** demand forecasts with classical **Operations Research inventory models** (Safety Stock, Reorder Point, and Economic Order Quantity).
- **Prevented Time-Series Data Leakage**: Formulated a robust chronological feature engineering pipeline implementing **Seasonal Year-Over-Year Lags** (`lag_52`, `lag_53`) and rolling statistical windows, enabling stable multi-step ahead demand forecasting (30/90 days).
- **Aligned Modeling with Business Objectives**: Evaluated model performance using Walmart's competition metric, **Weighted Mean Absolute Error (WMAE)**, weighting holiday demand spikes 5x to ensure accuracy during critical retail promotions.
- **Built Interactive Decision Support System**: Designed a premium **Streamlit dashboard with Plotly** simulations, enabling supply chain planners to perform real-time sensitivity analysis on target fill-rates (80% - 99%), lead times, carrying cost rates, and setup costs.
- **Implemented Automated Replenishment Actions**: Mapped predictive demand outputs to inventory metrics to trigger restock warnings and calculate optimal order quantities, mimicking core functionality of **SAP IBP (Integrated Business Planning)**.
