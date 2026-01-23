from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
import psycopg2
import pandas as pd

conn = psycopg2.connect(
    dbname="weatherdb",
    user="user",
    password="password",
    host="postgres",
    port=5432
)

df = pd.read_sql("SELECT temperature FROM weather_data;", conn)

df["target"] = df["temperature"].shift(-1)
df = df.dropna()

X = df[["temperature"]]
y = df["target"]

model = XGBRegressor(n_estimators=100)
model.fit(X, y)

pred = model.predict(X)

print("MAE:", mean_absolute_error(y, pred))
