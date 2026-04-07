# Project: Copper Extraction Optimization using Machine Learning
# Author: Vikas Nasale(241MT035)
# Run using: py copper_leaching_ml.py


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

# ── 1. Load dataset ──────────────────────────────────────────────────────────
df = pd.read_csv("leaching_data.csv")

X = df.drop(columns=["Extraction"])
y = df["Extraction"]

# ── 2. Train / test split ────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features (required for SVR; harmless for others)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── 3. Define models ─────────────────────────────────────────────────────────
models = {
    "Linear Regression"       : LinearRegression(),
    "Decision Tree Regressor" : DecisionTreeRegressor(random_state=42),
    "Random Forest Regressor" : RandomForestRegressor(n_estimators=100, random_state=42),
    "Support Vector Regressor": SVR(kernel="rbf"),
}

# ── 4. Train, predict, evaluate ──────────────────────────────────────────────
results = {}

for name, model in models.items():
    # SVR benefits from scaled input; tree-based models are scale-invariant
    X_tr = X_train_scaled if name == "Support Vector Regressor" else X_train
    X_te = X_test_scaled  if name == "Support Vector Regressor" else X_test

    model.fit(X_tr, y_train)
    y_pred = model.predict(X_te)
    results[name] = mean_absolute_error(y_test, y_pred)


    best_rf = models["Random Forest Regressor"]

# ── 5. Print comparison ───────────────────────────────────────────────────────
print("\n" + "=" * 45)
print(f"{'Model':<30} {'MAE':>10}")
print("=" * 45)

best_model = min(results, key=results.get)
for name, mae in results.items():
    marker = "  best" if name == best_model else ""
    print(f"{name:<30} {mae:>10.4f}{marker}")

print("=" * 45)
print(f"\nTest set size : {len(y_test)} samples")
print(f"Train set size: {len(y_train)} samples")




import pandas as pd
import itertools

# Feature names (IMPORTANT → fixes warning)
columns = X.columns

# Reduce search size (faster but still good)
temp_range = [30, 40, 50]
h2so4_range = [2, 2.5, 3]
h2o2_range = [1.5, 2, 2.5]
slr_range = [0.05, 0.075, 0.1]
particle_range = [100, 150, 200]
stirring_range = [300, 400, 500]

best_score = -1
best_conditions = None

# Generate combinations smartly
for combo in itertools.product(
    temp_range, h2so4_range, h2o2_range,
    slr_range, particle_range, stirring_range
):
    input_df = pd.DataFrame([combo], columns=columns)
    pred = best_rf.predict(input_df)[0]

    if pred > best_score:
        best_score = pred
        best_conditions = combo

# Print result
print("\n" + "=" * 45)
print("OPTIMAL CONDITIONS (MAX EXTRACTION)")
print("=" * 45)

print(f"Temperature        : {best_conditions[0]} C")
print(f"H2SO4              : {best_conditions[1]} mol/L")
print(f"H2O2               : {best_conditions[2]} mL/L")
print(f"Solid-liquid ratio : {best_conditions[3]} g/mL")
print(f"Particle size      : {best_conditions[4]} mesh")
print(f"Stirring speed     : {best_conditions[5]} rpm")

print(f"\nPredicted Extraction: {best_score:.2f} %")
print("=" * 45)