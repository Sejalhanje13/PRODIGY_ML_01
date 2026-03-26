import pandas as pd
import pickle
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv('train.csv')

# Feature Engineering
df['TotalArea'] = df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF']
df['HouseAge'] = df['YrSold'] - df['YearBuilt']
df['BathPerBed'] = df['FullBath'] / (df['BedroomAbvGr'] + 1)

# Select features
features = ['TotalArea', 'BedroomAbvGr', 'FullBath', 'HouseAge', 'BathPerBed']
df = df[features + ['SalePrice']]

# Handle missing values
df = df.fillna(df.median())

X = df.drop('SalePrice', axis=1)
y = df['SalePrice']

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Model 1 : Linear Regression
# -----------------------------
lr = LinearRegression()
lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)
lr_score = r2_score(y_test, lr_pred)

print("Linear Regression R²:", lr_score)

# -----------------------------
# Model 2 : Random Forest
# -----------------------------
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)
rf_score = r2_score(y_test, rf_pred)

print("Random Forest R²:", rf_score)

# -----------------------------
# Actual vs Predicted Graph
# -----------------------------
plt.scatter(y_test, rf_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Prices")
plt.show()

# -----------------------------
# Feature Importance Graph
# -----------------------------
importance = rf.feature_importances_

plt.barh(X.columns, importance)
plt.title("Feature Importance")
plt.show()

# Save best model
pickle.dump(rf, open('model.pkl', 'wb'))

print("Best model saved (Random Forest)")