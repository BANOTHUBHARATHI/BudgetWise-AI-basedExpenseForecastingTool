import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import streamlit as st
import pandas as pd
import os
import joblib
from scripts.preprocess import load_and_preprocess
from scripts.train_model import train_rf
from scripts.forecast import forecast_next_months
import matplotlib.pyplot as plt

MODEL_PATH = 'models/budgetwise_rf.pkl'

st.set_page_config(page_title='BudgetWise', layout='wide')

st.title('BudgetWise — Expense Forecasting')
st.markdown('Upload your expenses CSV (columns: date, category, amount) or use sample data.')

uploaded = st.file_uploader('Upload CSV', type=['csv'])
use_sample = st.button('Use sample data')

if uploaded:
    df_raw, monthly = load_and_preprocess(uploaded)
elif use_sample:
    df_raw, monthly = load_and_preprocess('data/sample_expenses.csv')
else:
    st.stop()

st.subheader('Monthly totals')
st.dataframe(monthly)

col1, col2 = st.columns(2)
with col1:
    st.subheader('Trend')
    fig, ax = plt.subplots()
    ax.plot(monthly['date'], monthly['total_amount'], marker='o')
    ax.set_xlabel('Date')
    ax.set_ylabel('Total Amount')
    st.pyplot(fig)

with col2:
    st.subheader('Category breakdown (last 6 months)')
    recent = df_raw.copy()
    recent['month'] = recent['date'].dt.to_period('M').dt.to_timestamp()
    last6 = recent[recent['month'] >= recent['month'].max() - pd.offsets.MonthBegin(5)]
    cat = last6.groupby('category')['amount'].sum().reset_index()
    st.bar_chart(cat.set_index('category'))

# Train or load model
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    st.success('Loaded saved model.')
else:
    st.info('No saved model found — training a quick RandomForest model (for demo).')
    model = train_rf(monthly)

st.subheader('Forecast')
h = st.selectbox('Forecast horizon (months)', [1,3,6,12], index=1)
if st.button('Predict'):
    preds = forecast_next_months(monthly, model, n_periods=int(h))
    st.dataframe(preds)
    fig2, ax2 = plt.subplots()
    ax2.plot(monthly['date'], monthly['total_amount'], label='history',marker='o')
    ax2.plot(preds['date'], preds['predicted_total'], label='forecast', marker='o')
    ax2.legend()
    st.pyplot(fig2)
    total_next = preds['predicted_total'].sum()
    st.success(f"Expected total for next {h} months: ₹{total_next:,.2f}")
    # simple insight
    last_avg = monthly['total_amount'].tail(3).mean()
    change = (total_next / (last_avg * int(h)) - 1) * 100
    if change > 5:
        st.warning(f"Spending seems to be increasing by {change:.1f}% compared to recent months.")
    else:
        st.info(f"Spending roughly stable ({change:.1f}% change).")

st.markdown('---')
st.markdown('**Export / Next steps**: You can run `python scripts/train_model.py data/sample_expenses.csv` to train and save a model, or integrate ARIMA/XGBoost into `scripts/train_model.py` for improved accuracy.')
