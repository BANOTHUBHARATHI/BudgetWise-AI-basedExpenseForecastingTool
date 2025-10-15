import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from scripts.preprocess import load_and_preprocess

MODEL_PATH = 'models/budgetwise_rf.pkl'

def create_features(monthly):
    monthly = monthly.copy()
    monthly['month'] = monthly['date'].dt.month
    monthly['year'] = monthly['date'].dt.year
    monthly['lag_1'] = monthly['total_amount'].shift(1).fillna(method='bfill')
    monthly['lag_2'] = monthly['total_amount'].shift(2).fillna(method='bfill')
    monthly['rolling_3'] = monthly['total_amount'].rolling(3, min_periods=1).mean()
    monthly = monthly.dropna().reset_index(drop=True)
    return monthly

def train_rf(monthly):
    df = create_features(monthly)
    X = df[['month','year','lag_1','lag_2','rolling_3']]
    y = df['total_amount']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Ensure the models/ folder exists
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    
    # Save the trained model
    joblib.dump(model, MODEL_PATH)
    score = model.score(X_test, y_test)
    print(f"Saved RF model to {MODEL_PATH}. Test R^2: {score:.3f}")
    return model

if __name__ == '__main__':
    import sys
    raw, monthly = load_and_preprocess(sys.argv[1])
    train_rf(monthly)
