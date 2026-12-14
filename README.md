# Housing Price Exploration

Fair price checker for Bengaluru homes: EDA, feature engineering, model comparison and a Streamlit app.

## Run
    pip install -r requirements.txt
    python eda.py      # charts and VIF
    python train.py    # trains and saves model.joblib
    streamlit run app.py

## Data
Bengaluru house price data (public Kaggle dataset, copy taken from the codebasics/py GitHub repository).

## Limits
Old listing prices, not sale prices. No house age, floor or amenities. Error is large for costly homes.
