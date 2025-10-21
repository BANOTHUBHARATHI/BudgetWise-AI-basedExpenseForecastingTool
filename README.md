# BudgetWise — AI-based Expense Forecasting System

**What this is:** A complete starter project for forecasting personal expenses with a Streamlit UI.

**Contents**
- `data/sample_expenses.csv` - sample data you can upload
- `app/streamlit_app.py` - Streamlit frontend
- `scripts/preprocess.py` - data preprocessing utilities
- `scripts/train_model.py` - training script (ARIMA + XGBoost hybrid skeleton)
- `scripts/forecast.py` - forecasting helper
- `requirements.txt` - required Python packages
- `BudgetWise_Presentation.md` - slide content (also a PPT generated if python-pptx available)

## How to run

1. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # Linux/macOS
   venv\Scripts\activate    # Windows
   pip install -r requirements.txt
   cd app
   ```

2. Run the Streamlit app:
   ```bash
   streamlit run streamlit_app.py
   ```

3. Upload `data/sample_expenses.csv` or your own CSV with columns: `date,category,amount`

## Notes
- This scaffold uses a simple RandomForest fallback for quick demos. To use ARIMA or XGBoost properly, install `pmdarima` and `xgboost` (in requirements).
- The training script saves models under `models/`. The Streamlit app will train models if no saved model found.

Enjoy — ask me to customize any part (UI, models, or PPT).
