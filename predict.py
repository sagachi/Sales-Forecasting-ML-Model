import pandas as pd
import joblib
import math
import numpy as np

def calculate_eoq(annual_demand, order_cost, holding_cost):
    return math.sqrt((2 * annual_demand * order_cost) / holding_cost)

def calculate_safety_stock(daily_sales, lead_time_days, z_score):
    sigma_d = np.std(daily_sales)
    return z_score * sigma_d * math.sqrt(lead_time_days)

def calculate_rop(daily_demand, lead_time_days, safety_stock):
    return (daily_demand * lead_time_days) + safety_stock

# Load trained model
model = joblib.load("rf_sales_model.joblib")

data = pd.DataFrame([{
    "sales_lag_7": 320,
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

prediction = model.predict(data)[0]
print(f"Predicted next month sales: {prediction:.0f}")

# EOQ formula
order_cost = 50
holding_cost = 2
annual_demand = prediction * 12
eoq = calculate_eoq(annual_demand, order_cost, holding_cost)
print(f"Recommended EOQ (units per order): {eoq:.0f}")

# ROP formula
lead_time_days = 7
service_level_z = 1.65
daily_sales_history = [
    280, 300, 295, 310, 290, 350, 370,
    275, 290, 285, 300, 310, 360, 380
]

daily_demand = prediction / 30
safety_stock = calculate_safety_stock(
    daily_sales_history,
    lead_time_days,
    service_level_z
)
rop = calculate_rop(daily_demand, lead_time_days, safety_stock)
print(f"Reorder Point (units): {rop:.0f}")
