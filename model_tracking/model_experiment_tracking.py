import datetime

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from sklearn.metrics import mean_absolute_percentage_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("xgb_car_price")
mlflow.enable_system_metrics_logging()

data = pd.read_csv("cars24-car-price-cleaned-new.csv")
pd.set_option('display.expand_frame_repr', False)
print(data.head())

X = data[['km_driven','mileage','age','Petrol','Diesel','Electric']]
y = data[['selling_price']]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

now = datetime.datetime.now()
with mlflow.start_run(run_name=f"Inference Id {now}") as run:
    n_estimators =100
    learning_rate =0.03
    max_depth =7
    xgb_model = XGBRegressor(
        n_estimators = n_estimators,
        learning_rate = learning_rate,
        max_depth = max_depth
    )

    xgb_model.fit(X_train,y_train)
    y_pred = xgb_model.predict(X_test)

    mape = mean_absolute_percentage_error(y_test,y_pred)
    rmse = root_mean_squared_error(y_test,y_pred)

    # LOG HYPERPARAMS
    mlflow.log_param("max depth", max_depth)
    mlflow.log_param("learning rate", learning_rate)
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("script version", "v3.0")
    # LOG Metrics
    mlflow.log_param("mape", mape)
    mlflow.log_param("rmse", rmse)

    residuals = y_test.values.flatten() - y_pred
    plt.figure(figsize=(10,6))
    plt.scatter(y_test,residuals)
    plt.title("prediction vs residual")
    plt.xlabel("Actual Values")
    plt.ylabel("Residuals")
    plt.show()

    plt.savefig("Prediction.V.Residual.png")
    mlflow.log_artifact("Prediction.V.Residual.png")
    mlflow.log_artifact("cars24-car-price-cleaned-new.csv")

    mlflow.xgboost.log_model(xgb_model)