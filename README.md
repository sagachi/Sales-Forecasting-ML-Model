# Sales Forecasting & Inventory Optimization

A machine learning pipeline that predicts next-month sales using a Random Forest model, then uses those predictions to calculate optimal inventory metrics: **EOQ** (Economic Order Quantity), **Safety Stock**, and **ROP** (Reorder Point).


## Setup

### 1. Prerequisites

Make sure you have **Python 3.8+** installed. You can check with:

```bash
python --version
```

### 2. Install dependencies

It's recommended to use a virtual environment:

```bash
python -m venv venv

# Activate it:
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

Then install the required packages:

```bash
pip install -r requirements.txt
```

---

## Usage

### Step 1 — Prepare your dataset

The training script expects a CSV file named `test.csv` with the following columns:

| Column | Description |
|---|---|
| `sales_lag_7` | Sales from 7 days ago |
| `sales_lag_14` | Sales from 14 days ago |
| `sales_lag_30` | Sales from 30 days ago |
| `rolling_avg_7` | 7-day rolling average of sales |
| `rolling_avg_30` | 30-day rolling average of sales |
| `same_month_last_year` | Sales for the same month in the prior year |
| `day_of_week` | Day of week (0 = Monday, 6 = Sunday) |
| `month` | Month number (1–12) |
| `is_weekend` | 1 if weekend, 0 otherwise |
| `is_holiday` | 1 if holiday, 0 otherwise |
| `target_next_month_sales` | **Target variable** — actual next-month sales |

### Step 2 — Train the model

```bash
python train_model.py
```

This will:
- Load and split `test.csv` into training and validation sets (80/20)
- Train a Random Forest model (300 trees, max depth 12)
- Print the **validation MAE** (Mean Absolute Error)
- Save the trained model as `rf_sales_model.joblib`

Example output:
```
Validation MAE: 14.32
Model saved as rf_sales_model.joblib
```

### Step 3 — Run predictions and inventory calculations

```bash
python predict.py
```

This will load `rf_sales_model.joblib` and run a sample prediction using hardcoded input features, then calculate:

- **Predicted next-month sales**
- **EOQ** — how many units to order at a time to minimize cost
- **Reorder Point** — the inventory level at which a new order should be placed

Example output:
```
Predicted next month sales: 318
Recommended EOQ (units per order): 138
Reorder Point (units): 152
```

---

## How It Works

### Random Forest Model

The model is trained on historical sales features (lags, rolling averages, calendar features) to predict `target_next_month_sales`. It uses scikit-learn's `RandomForestRegressor`.

### EOQ (Economic Order Quantity)

Calculates the optimal order quantity that minimizes total ordering and holding costs:

```
EOQ = sqrt((2 * annual_demand * order_cost) / holding_cost)
```

Default values used in `predict.py`:
- `order_cost` = $50 per order
- `holding_cost` = $2 per unit per year

### Safety Stock

Accounts for variability in daily demand to prevent stockouts:

```
Safety Stock = Z * std(daily_sales) * sqrt(lead_time_days)
```

- `Z = 1.65` (95% service level)
- `lead_time_days = 7`

### Reorder Point (ROP)

The inventory level that triggers a new order:

```
ROP = (avg_daily_demand * lead_time_days) + safety_stock
```

---

## Customizing the Prediction Input

To predict for your own data, edit the input dictionary in `predict.py`:

```python
data = pd.DataFrame([{
    "sales_lag_7": 320,       # change these to your actual values
    "sales_lag_14": 300,
    "sales_lag_30": 280,
    "rolling_avg_7": 315,
    "rolling_avg_30": 295,
    "same_month_last_year": 270,
    "day_of_week": 1,
    "month": 5,
    "is_weekend": 0,
    "is_holiday": 0
}])
```

You can also adjust the inventory parameters at the bottom of `predict.py` to match your business costs:

```python
order_cost = 50          # cost per purchase order ($)
holding_cost = 2         # cost to hold one unit for a year ($)
lead_time_days = 7       # supplier lead time in days
service_level_z = 1.65   # 1.65 = 95%, 1.28 = 90%, 2.33 = 99%
```