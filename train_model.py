import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib

# 1. Load CSV
df = pd.read_csv("test.csv")

# 2. Split features and target
X = df.drop(columns=["target_next_month_sales"])
y = df["target_next_month_sales"]

# 3. Train / validation split
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 4. Create Random Forest model
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=3,
    random_state=42
)

# 5. Train model
model.fit(X_train, y_train)

# 6. Validate
predictions = model.predict(X_val)
mae = mean_absolute_error(y_val, predictions)

print(f"Validation MAE: {mae:.2f}")

# 7. Save trained model
joblib.dump(model, "rf_sales_model.joblib")

print("Model saved as rf_sales_model.joblib")
