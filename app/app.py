import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import joblib
import json
from pathlib import Path
from datetime import datetime

# Set page configuration with a premium theme
st.set_page_config(
    page_title="AI Demand Forecast & Inventory Optimizer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium styling (sleek fonts, card shadows, rounded corners)
st.markdown("""
<style>
    .reportview-container {
        background: #f8f9fa;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border: 1px solid #eef2f5;
        text-align: center;
    }
    .metric-label {
        font-size: 14px;
        color: #6c757d;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 5px;
    }
    .metric-value {
        font-size: 24px;
        color: #1a252c;
        font-weight: 700;
    }
    .metric-sub {
        font-size: 11px;
        color: #28a745;
        margin-top: 5px;
    }
    .highlight-card {
        background-color: #f8f9fa;
        border-left: 5px solid #0066cc;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to get paths
def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent

# Load model and data helpers
@st.cache_resource
def load_model_artifacts():
    project_root = get_project_root()
    model_dir = project_root / "models"
    
    model_path = model_dir / "demand_forecast_model.pkl"
    metadata_path = model_dir / "preprocessing_metadata.json"
    metrics_path = model_dir / "evaluation_metrics.json"
    averages_path = model_dir / "store_dept_averages.csv"
    std_devs_path = model_dir / "store_dept_std_devs.csv"
    val_results_path = model_dir / "validation_results.csv"
    
    # Check if files exist
    artifacts = {}
    if model_path.exists():
        artifacts["model"] = joblib.load(model_path)
    if metadata_path.exists():
        with open(metadata_path, 'r') as f:
            artifacts["metadata"] = json.load(f)
    if metrics_path.exists():
        with open(metrics_path, 'r') as f:
            artifacts["metrics"] = json.load(f)
    if averages_path.exists():
        artifacts["averages"] = pd.read_csv(averages_path)
    if std_devs_path.exists():
        artifacts["std_devs"] = pd.read_csv(std_devs_path)
    if val_results_path.exists():
        artifacts["val_results"] = pd.read_csv(val_results_path)
        
    return artifacts

# Load raw inputs for future feature reconstruction
@st.cache_data
def load_raw_inputs():
    project_root = get_project_root()
    data_dir = project_root / "data"
    
    train = pd.read_csv(data_dir / "train.csv")
    stores = pd.read_csv(data_dir / "stores.csv")
    features = pd.read_csv(data_dir / "features.csv")
    
    # Parse dates
    train['Date'] = pd.to_datetime(train['Date'])
    features['Date'] = pd.to_datetime(features['Date'])
    
    return train, stores, features

# App Title & Description
st.title("📊 Enterprise AI Demand Forecasting & Inventory Optimization System")
st.markdown("---")

# Load Artifacts
artifacts = load_model_artifacts()

if "model" not in artifacts or "metadata" not in artifacts:
    st.error("🚨 **Model Artifacts Not Found!**")
    st.info("Please run the model training pipeline first to train the XGBoost model and save metrics:\n\n"
            "```bash\npython src/model_training.py\n```")
    st.stop()

# Load Data
train, stores, features_df = load_raw_inputs()

# ----------------- SIDEBAR CONTROLS -----------------
st.sidebar.header("🎯 System Settings")

# 1. Product/Location Selection
st.sidebar.subheader("📍 Selection")
available_stores = sorted(train['Store'].unique())
selected_store = st.sidebar.selectbox(
    "Select Store Location", 
    available_stores, 
    index=0,
    format_func=lambda x: f"Store #{x}"
)

# Filter departments available in selected store
available_depts = sorted(train[train['Store'] == selected_store]['Dept'].unique())
selected_dept = st.sidebar.selectbox(
    "Select Department / Category", 
    available_depts, 
    index=0,
    format_func=lambda x: f"Dept #{x}"
)

# 2. Inventory State Input
st.sidebar.subheader("📦 Current Inventory State")
# Fetch last actual weekly sales for a realistic default current stock
hist_sales = train[(train['Store'] == selected_store) & (train['Dept'] == selected_dept)].sort_values('Date')
if not hist_sales.empty:
    last_sales = hist_sales.iloc[-1]['Weekly_Sales']
    default_stock = int(last_sales * 1.5)
else:
    default_stock = 5000

current_stock = st.sidebar.number_input(
    "Current Stock Level (Units)", 
    min_value=0, 
    value=default_stock, 
    step=100
)

# 3. Supply Chain Tuning Parameters (Safety Stock, EOQ parameters)
st.sidebar.subheader("⚙️ Supply Chain Tuning")
service_level = st.sidebar.select_slider(
    "Target Service Level (Cycle Fill Rate)",
    options=[0.80, 0.85, 0.90, 0.95, 0.98, 0.99],
    value=0.95,
    format_func=lambda x: f"{int(x * 100)}%"
)

lead_time_weeks = st.sidebar.slider(
    "Replenishment Lead Time (Weeks)",
    min_value=1.0,
    max_value=4.0,
    value=2.0,
    step=0.5
)

unit_price = st.sidebar.number_input(
    "Unit Purchase Cost ($)",
    min_value=1.0,
    max_value=500.0,
    value=15.0,
    step=1.0
)

carrying_cost_rate = st.sidebar.slider(
    "Annual Holding Cost Rate (%)",
    min_value=5,
    max_value=50,
    value=20,
    step=1
) / 100.0

ordering_setup_cost = st.sidebar.number_input(
    "Fixed Ordering Cost ($/Order)",
    min_value=1.0,
    max_value=1000.0,
    value=100.0,
    step=10.0
)

# ----------------- BUSINESS LOGIC INFERENCE -----------------
from src.inventory_optimizer import InventoryOptimizer

optimizer = InventoryOptimizer(
    service_level=service_level,
    lead_time_weeks=lead_time_weeks,
    setup_cost=ordering_setup_cost,
    holding_cost_pct=carrying_cost_rate,
    default_unit_price=unit_price
)

# Get historical standard deviation of demand
std_df = artifacts["std_devs"]
std_row = std_df[(std_df['Store'] == selected_store) & (std_df['Dept'] == selected_dept)]
demand_std = std_row.iloc[0]['Sales_Std_Dev'] if not std_row.empty else train['Weekly_Sales'].std()

# Get average historical demand
avg_df = artifacts["averages"]
avg_row = avg_df[(avg_df['Store'] == selected_store) & (avg_df['Dept'] == selected_dept)]
average_historical_demand = avg_row.iloc[0]['Average_Weekly_Sales'] if not avg_row.empty else train['Weekly_Sales'].mean()

# ----------------- FORECAST GENERATION FOR HORIZON (12 WEEKS / 90 DAYS) -----------------
# Generate dates for the next 12 weeks after the historical end (2012-10-26)
last_historical_date = pd.to_datetime("2012-10-26")
future_dates = [last_historical_date + pd.Timedelta(weeks=i) for i in range(1, 14)]

# Reconstruct features for future dates
future_df = pd.DataFrame({"Date": future_dates})
future_df["Store"] = selected_store
future_df["Dept"] = selected_dept

# Merge store details (Size, Type)
store_row = stores[stores['Store'] == selected_store].iloc[0]
future_df['Size'] = store_row['Size']
future_df['Type'] = store_row['Type']

# Merge future features (macro variables)
# We match by Store and Date
future_df = pd.merge(future_df, features_df.drop(columns=['IsHoliday'], errors='ignore'), on=['Store', 'Date'], how='left')

# Format date components
future_df['Year'] = future_df['Date'].dt.year
future_df['Month'] = future_df['Date'].dt.month
future_df['Week'] = future_df['Date'].dt.isocalendar().week.astype(int)
future_df['Day'] = future_df['Date'].dt.day
future_df['DayOfWeek'] = future_df['Date'].dt.dayofweek

# Reconstruct seasonal lags from training sales
# For a future date, lag 52 is the sales on Date - 52 weeks
hist_store_dept = hist_sales.copy()
hist_store_dept['Date'] = pd.to_datetime(hist_store_dept['Date'])

lag_52_sales = []
lag_53_sales = []
lag_52_rolling_4 = []

for future_date in future_dates:
    d52 = future_date - pd.Timedelta(weeks=52)
    d53 = future_date - pd.Timedelta(weeks=53)
    d54 = future_date - pd.Timedelta(weeks=54)
    d55 = future_date - pd.Timedelta(weeks=55)
    
    # Fetch from historical dataframe
    s52 = hist_store_dept[hist_store_dept['Date'] == d52]['Weekly_Sales'].values
    s53 = hist_store_dept[hist_store_dept['Date'] == d53]['Weekly_Sales'].values
    s54 = hist_store_dept[hist_store_dept['Date'] == d54]['Weekly_Sales'].values
    s55 = hist_store_dept[hist_store_dept['Date'] == d55]['Weekly_Sales'].values
    
    val_s52 = s52[0] if len(s52) > 0 else average_historical_demand
    val_s53 = s53[0] if len(s53) > 0 else average_historical_demand
    val_s54 = s54[0] if len(s54) > 0 else average_historical_demand
    val_s55 = s55[0] if len(s55) > 0 else average_historical_demand
    
    lag_52_sales.append(val_s52)
    lag_53_sales.append(val_s53)
    lag_52_rolling_4.append((val_s52 + val_s53 + val_s54 + val_s55) / 4.0)

future_df['Weekly_Sales_lag_52'] = lag_52_sales
future_df['Weekly_Sales_lag_53'] = lag_53_sales
future_df['Weekly_Sales_lag_52_rolling_mean_4'] = lag_52_rolling_4

# Map Store type to Type_Encoded
type_mapping = artifacts["metadata"]["type_mapping"]
future_df['Type_Encoded'] = future_df['Type'].map(type_mapping).fillna(0)

# Merge IsHoliday from features
features_holidays = features_df[['Store', 'Date', 'IsHoliday']]
future_df = pd.merge(future_df, features_holidays, on=['Store', 'Date'], how='left')
future_df['IsHoliday'] = future_df['IsHoliday'].astype(int)

# Fill NAs in macro columns
for col in ['CPI', 'Unemployment', 'Temperature', 'Fuel_Price']:
    future_df[col] = future_df[col].ffill().bfill().fillna(0)

# Select ML feature list
feature_cols = artifacts["metadata"]["features_list"]
X_future = future_df[feature_cols]

# Predict
model = artifacts["model"]
future_preds = model.predict(X_future)
future_preds = np.clip(future_preds, 0, None)
future_df['Predicted_Sales'] = future_preds

# Average forecasted demand over lead time (for reorder point calculations)
predicted_weekly_demand = float(np.mean(future_preds))

# Generate replenishment recommendations
rec = optimizer.generate_recommendations(
    current_stock=current_stock,
    predicted_weekly_demand=predicted_weekly_demand,
    demand_std=demand_std,
    unit_price=unit_price
)

# ----------------- DASHBOARD DISPLAY -----------------

# Row 1: KPI Metrics
kpi_cols = st.columns(4)

with kpi_cols[0]:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Avg Forecasted Demand</div>
        <div class="metric-value">{rec['predicted_weekly_demand']:,.0f} units/wk</div>
        <div class="metric-sub">Next 90 Days Average</div>
    </div>
    """, unsafe_allow_html=True)

with kpi_cols[1]:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Safety Stock (SS)</div>
        <div class="metric-value">{rec['safety_stock']:,.0f} units</div>
        <div class="metric-sub">{int(service_level*100)}% Service Level</div>
    </div>
    """, unsafe_allow_html=True)

with kpi_cols[2]:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Reorder Point (ROP)</div>
        <div class="metric-value">{rec['reorder_point']:,.0f} units</div>
        <div class="metric-sub">Trigger Level (LT = {lead_time_weeks} wks)</div>
    </div>
    """, unsafe_allow_html=True)

with kpi_cols[3]:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Optimal Order (EOQ)</div>
        <div class="metric-value">{rec['eoq']:,.0f} units</div>
        <div class="metric-sub">Minimizes Total Annual Cost</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Row 2: Inventory Actions & Alerts
if rec["reorder_required"]:
    st.error(
        f"⚠️ **RESTOCK ALERT:** Current stock ({current_stock:,.0f} units) is BELOW the Reorder Point ({rec['reorder_point']:,.0f} units).\n\n"
        f"👉 **Action Plan:** Order **{rec['recommended_order_quantity']:,.0f} units** (EOQ quantity) immediately to prevent inventory stockout. "
        f"Estimated coverage: **{rec['days_of_coverage']} days** of demand."
    )
elif current_stock < rec["safety_stock"]:
    st.warning(
        f"⚠️ **INVENTORY WARNING:** Current stock ({current_stock:,.0f} units) is below Safety Stock ({rec['safety_stock']:,.0f} units).\n\n"
        f"👉 **Action Plan:** System is highly vulnerable to demand spikes. Order replenishment of **{rec['eoq']:,.0f} units** soon."
    )
else:
    st.success(
        f"✅ **INVENTORY HEALTHY:** Current stock ({current_stock:,.0f} units) is sufficient. "
        f"No restock required. Estimated stock coverage: **{rec['days_of_coverage']} days**."
    )

st.markdown("<br>", unsafe_allow_html=True)

# Tabs for visual elements
tab1, tab2, tab3 = st.tabs(["📊 Demand Forecasting Visuals", "📉 Inventory Cost Optimization (EOQ)", "🧠 Model Metrics & Performance"])

with tab1:
    st.subheader("📈 Time Series Sales Forecast (90-Day Outlook)")
    
    # Fetch historical sales for the last 52 weeks for plotting
    hist_plot = hist_sales.tail(52).copy()
    
    # Combine historical sales and predictions
    hist_trace = go.Scatter(
        x=hist_plot['Date'],
        y=hist_plot['Weekly_Sales'],
        mode='lines',
        name='Historical Sales (Actual)',
        line=dict(color='#003366', width=2)
    )
    
    pred_trace = go.Scatter(
        x=future_df['Date'],
        y=future_df['Predicted_Sales'],
        mode='lines+markers',
        name='AI Forecast (Next 90 Days)',
        line=dict(color='#ff6600', width=2, dash='dash')
    )
    
    # ROP and Safety Stock lines
    rop_line = go.Scatter(
        x=hist_plot['Date'].tolist() + future_df['Date'].tolist(),
        y=[rec['reorder_point']] * (len(hist_plot) + len(future_df)),
        mode='lines',
        name='Reorder Point (ROP)',
        line=dict(color='#d9534f', width=1.5, dash='dot')
    )
    
    ss_line = go.Scatter(
        x=hist_plot['Date'].tolist() + future_df['Date'].tolist(),
        y=[rec['safety_stock']] * (len(hist_plot) + len(future_df)),
        mode='lines',
        name='Safety Stock (SS)',
        line=dict(color='#f0ad4e', width=1.5, dash='dot')
    )
    
    layout = go.Layout(
        title=dict(text=f"Store {selected_store} - Dept {selected_dept} Demand Forecast & Inventory Limits", font=dict(size=16)),
        xaxis=dict(title="Date"),
        yaxis=dict(title="Weekly Sales ($ / Units)"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=40, t=80, b=40),
        plot_bgcolor="white",
        paper_bgcolor="white"
    )
    
    fig = go.Figure(data=[hist_trace, pred_trace, rop_line, ss_line], layout=layout)
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='#eef2f5')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='#eef2f5')
    
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("📉 Economic Order Quantity Cost Curve Analysis")
    st.write(
        "Economic Order Quantity (EOQ) balances **Annual Ordering Setup Costs** (costs associated with transactions, shipping, shipping logistics) "
        "and **Annual Carrying/Holding Costs** (inventory storage, insurance, capital costs). The minimum point of the Total Cost curve represents the optimal order size."
    )
    
    # Simulate EOQ Curve
    eoq_calc = rec['eoq']
    order_quantities = np.linspace(max(int(eoq_calc * 0.2), 10), int(eoq_calc * 2.5), 100)
    
    annual_demand = predicted_weekly_demand * 52
    h_cost = max(unit_price * carrying_cost_rate, 0.50)
    
    ordering_costs = (annual_demand / order_quantities) * ordering_setup_cost
    holding_costs = (order_quantities / 2.0) * h_cost
    total_costs = ordering_costs + holding_costs
    
    fig_eoq = go.Figure()
    
    fig_eoq.add_trace(go.Scatter(x=order_quantities, y=ordering_costs, mode='lines', name='Annual Ordering Cost', line=dict(color='#5bc0de', width=2)))
    fig_eoq.add_trace(go.Scatter(x=order_quantities, y=holding_costs, mode='lines', name='Annual Holding Cost', line=dict(color='#f0ad4e', width=2)))
    fig_eoq.add_trace(go.Scatter(x=order_quantities, y=total_costs, mode='lines', name='Total Cost Curve', line=dict(color='#0066cc', width=3)))
    
    # Highlight EOQ point
    fig_eoq.add_trace(go.Scatter(
        x=[eoq_calc],
        y=[(annual_demand / eoq_calc) * ordering_setup_cost + (eoq_calc / 2.0) * h_cost],
        mode='markers+text',
        name=f'Optimal EOQ ({eoq_calc:.0f})',
        marker=dict(size=12, color='red', symbol='star'),
        text=[f" Optimal EOQ: {eoq_calc:.0f} units"],
        textposition="top center"
    ))
    
    fig_eoq.update_layout(
        title="Holding vs. Ordering Cost Tradeoff Curve",
        xaxis=dict(title="Order Quantity (Units)"),
        yaxis=dict(title="Annual Cost ($)"),
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="x unified",
        margin=dict(l=40, r=40, t=60, b=40)
    )
    
    fig_eoq.update_xaxes(showgrid=True, gridwidth=1, gridcolor='#eef2f5')
    fig_eoq.update_yaxes(showgrid=True, gridwidth=1, gridcolor='#eef2f5')
    
    st.plotly_chart(fig_eoq, use_container_width=True)
    
    # Mathematical Formulas Table
    st.markdown("### 🧮 Inventory Optimization Formulas (SAP ERP Mapping)")
    
    formula_cols = st.columns(3)
    with formula_cols[0]:
        st.info("**Safety Stock (SS)**\n\n$$SS = Z \\times \\sigma_{D} \\times \\sqrt{L}$$\n\n*Protects against stockouts due to demand variations during lead time.*")
    with formula_cols[1]:
        st.info("**Reorder Point (ROP)**\n\n$$ROP = (d \\times L) + SS$$\n\n*Triggers replenishment order when inventory reaches this limit.*")
    with formula_cols[2]:
        st.info("**Economic Order Quantity (EOQ)**\n\n$$EOQ = \\sqrt{\\frac{2 \\times D \\times S}{H}}$$\n\n*Finds order quantity that minimizes the sum of holding and ordering costs.*")

with tab3:
    st.subheader("🧠 XGBoost Model Evaluation & Performance Analytics")
    
    # Load metrics
    metrics = artifacts["metrics"]
    
    perf_cols = st.columns(2)
    
    with perf_cols[0]:
        st.write("#### Enterprise Evaluation Metrics")
        
        # Format metrics into tabular dataframe
        metrics_df = pd.DataFrame({
            "Validation Set (Chronological)": [
                f"{metrics['validation']['WMAE']:,.2f} $",
                f"{metrics['validation']['MAE']:,.2f} $",
                f"{metrics['validation']['RMSE']:,.2f} $",
                f"{metrics['validation']['R2']:.4f}"
            ],
            "Test Set (Out of Sample)": [
                f"{metrics['test']['WMAE']:,.2f} $",
                f"{metrics['test']['MAE']:,.2f} $",
                f"{metrics['test']['RMSE']:,.2f} $",
                f"{metrics['test']['R2']:.4f}"
            ]
        }, index=["WMAE (Weighted MAE)", "MAE (Mean Absolute Error)", "RMSE (Root MSE)", "R-squared (R2)"])
        
        st.table(metrics_df)
        st.markdown(
            "*(Note: WMAE weights Holiday weeks 5x and regular weeks 1x. This is Walmart's official forecasting target metric).* "
        )
        
    with perf_cols[1]:
        st.write("#### Feature Importance Profile")
        # Load feature importance
        feat_imp_path = get_project_root() / "models" / "feature_importance.csv"
        if feat_imp_path.exists():
            feat_df = pd.read_csv(feat_imp_path)
            # Take top 10 features
            feat_df_top = feat_df.head(10)
            
            fig_bar = px.bar(
                feat_df_top,
                x='Importance',
                y='Feature',
                orientation='h',
                title='Top 10 Feature Importance (XGBoost)',
                color='Importance',
                color_continuous_scale='Blues'
            )
            fig_bar.update_layout(yaxis=dict(autorange="reversed"), plot_bgcolor="white", paper_bgcolor="white", height=300, margin=dict(l=40, r=40, t=40, b=40))
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.info("Feature importance data not found.")

    # Validation predictions comparison
    st.write("#### Out-of-Sample Validation Predictions vs. Actuals")
    val_res = artifacts["val_results"]
    # Filter for selected store and dept
    val_filt = val_res[(val_res['Store'] == selected_store) & (val_res['Dept'] == selected_dept)].sort_values('Date')
    
    if not val_filt.empty:
        fig_val_comp = go.Figure()
        fig_val_comp.add_trace(go.Scatter(x=val_filt['Date'], y=val_filt['Weekly_Sales'], mode='lines+markers', name='Actual Sales', line=dict(color='#003366')))
        fig_val_comp.add_trace(go.Scatter(x=val_filt['Date'], y=val_filt['Predicted_Sales'], mode='lines+markers', name='XGBoost Prediction', line=dict(color='#e05300', dash='dash')))
        
        fig_val_comp.update_layout(
            title="Validation Period Comparisons",
            xaxis=dict(title="Date"),
            yaxis=dict(title="Sales ($)"),
            plot_bgcolor="white",
            paper_bgcolor="white",
            margin=dict(l=40, r=40, t=50, b=40)
        )
        fig_val_comp.update_xaxes(showgrid=True, gridwidth=1, gridcolor='#eef2f5')
        fig_val_comp.update_yaxes(showgrid=True, gridwidth=1, gridcolor='#eef2f5')
        st.plotly_chart(fig_val_comp, use_container_width=True)
    else:
        st.info("No validation predictions available for the selected Store/Dept. This combination might be absent in the evaluation window.")
