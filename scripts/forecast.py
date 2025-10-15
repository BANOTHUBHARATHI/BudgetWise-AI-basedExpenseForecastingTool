import os
import joblib
import pandas as pd
import numpy as np
from datetime import timedelta
from scripts.preprocess import load_and_preprocess

MODEL_PATH = 'models/budgetwise_rf.pkl'

def forecast_next_months(monthly, model, n_periods=3):
    """
    Forecast next n months using a trained model.
    
    Args:
        monthly: DataFrame with 'date' and 'total_amount'
        model: trained RandomForest or other model
        n_periods: int, number of months to forecast

    Returns:
        DataFrame with 'date' and 'predicted_total'
    """
    last = monthly.copy().reset_index(drop=True)
    preds = []
    last_date = last['date'].max()

    for i in range(n_periods):
        next_month = last_date + pd.DateOffset(months=1)
        # create features
        lag_1 = last['total_amount'].iloc[-1]
        lag_2 = last['total_amount'].iloc[-2] if len(last) >= 2 else lag_1
        rolling_3 = last['total_amount'].tail(3).mean()
        X = pd.DataFrame([{
            'month': next_month.month,
            'year': next_month.year,
            'lag_1': lag_1,
            'lag_2': lag_2,
            'rolling_3': rolling_3
        }])
        pred = model.predict(X)[0]
        preds.append({'date': next_month, 'predicted_total': float(pred)})

        # Append to 'last' DataFrame using pd.concat (instead of .append)
        new_row = pd.DataFrame([{'date': next_month, 'total_amount': pred}])
        last = pd.concat([last, new_row], ignore_index=True)

        last_date = next_month

    return pd.DataFrame(preds)


# Optional test
if __name__ == "__main__":
    raw, monthly = load_and_preprocess('data/sample_expenses.csv')
    if os.path.exists(MODEL_PATH):
        m = joblib.load(MODEL_PATH)
    else:
        from scripts.train_model import train_rf
        m = train_rf(monthly)
    print(forecast_next_months(monthly, m, n_periods=3))
