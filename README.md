# Bengaluru House Fair Price Checker
 
**Is that asking price reasonable?** Enter a home's details and get an estimated price, a likely range and a clear verdict on the asking price.
 
`Python` · `pandas` · `scikit-learn` · `Streamlit`
 
**Live demo:** _add your streamlit.app link here_
 
## The problem
 
Home buyers often have only the seller's word for what a house is worth. This project uses past Bengaluru listings to give them a second reference point before they negotiate.
 
## Features
 
- Price estimate with a likely range, in lakhs
- Verdict: above, within or below the usual range
- Median price of similar listings in the same location
- Input checks that reject unrealistic details
 
## How it works
 
```mermaid
flowchart LR
    A[Raw CSV] --> B[Cleaning] --> C[EDA and VIF] --> D[Model comparison] --> E[Streamlit app]
```
 
1. **Cleaning:** area ranges are averaged, BHK is extracted from text and implausible rows are removed.
2. **Outliers:** extreme price per sq ft values are trimmed within each location, on training data only.
3. **Features:** one-hot encoding for location and area type, with rare locations grouped. The target is log price.
4. **Models:** Linear Regression, Ridge and Random Forest, compared with 5-fold cross validation.
 
## Results
 
| Model | CV R² (log price) |
|---|---|
| Linear Regression | 0.607 |
| Ridge | 0.606 |
| **Random Forest** | **0.772** |
 
Random Forest on the held-out test set:
 
| Measure | Value |
|---|---|
| Median percentage error | 18.2% |
| Mean absolute error | ₹34.5 lakhs |
| R² (price in lakhs) | 0.559 |
| Actual prices inside the predicted range | 79% |
 
## Exploratory analysis
 
| Price distribution | Log price distribution |
|---|---|
| ![Price distribution](charts/price.png) | ![Log price distribution](charts/log_price.png) |
| **Area vs price** | **Top locations** |
| ![Area vs price](charts/area_vs_price.png) | ![Top 10 locations](charts/locations.png) |
 
Multicollinearity check: BHK (VIF 3.96) and bathrooms (VIF 4.02) are related, but below the common limit of 5.
 
## Run it locally
 
```bash
git clone https://github.com/RAGULG19/Housing-Price-Exploration.git
cd Housing-Price-Exploration
pip install -r requirements.txt
python eda.py      # charts and VIF
python train.py    # trains and saves model.joblib
streamlit run app.py
```
 
## Project structure
 
```
├── data/              dataset
├── charts/            EDA plots
├── prep.py            cleaning and outlier handling
├── eda.py             plots and VIF
├── train.py           model comparison and training
├── app.py             Streamlit app
└── model.joblib       trained model
```
 
## Limitations
 
- Uses old listing prices, not final sale prices.
- No house age, floor or amenities.
- Errors are larger for expensive homes.
 
This is a learning project and should not be the only basis for buying a property.
 
## Future work
 
- Add recent sale data
- Try gradient boosting and hyperparameter tuning
- Include more property features
 
## Data and licence
 
Bengaluru house price data, a public Kaggle dataset (copy taken from the [codebasics/py](https://github.com/codebasics/py) repository). See `LICENSE` for the code licence.
 
