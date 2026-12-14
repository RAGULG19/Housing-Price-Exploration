import numpy as np
import pandas as pd

NUM = ["total_sqft", "bhk", "bath", "balcony"]
CAT = ["location", "area_type"]


def to_sqft(x):
    # some rows are ranges like "1200 - 1500", some are in other units
    try:
        parts = [float(p) for p in str(x).split("-")]
        return sum(parts) / len(parts)
    except ValueError:
        return np.nan


def load(path="data/bengaluru_house_prices.csv"):
    df = pd.read_csv(path).drop_duplicates()
    df["total_sqft"] = df["total_sqft"].apply(to_sqft)
    df["bhk"] = df["size"].str.extract(r"(\d+)", expand=False).astype(float)
    df["location"] = df["location"].str.strip()
    df["area_type"] = df["area_type"].str.split().str.join(" ")
    df = df.dropna(subset=["total_sqft", "bhk", "bath", "location"])
    # sanity rules: tiny rooms or too many bathrooms are data entry errors
    df = df[(df.total_sqft / df.bhk >= 300) & (df.bath <= df.bhk + 2)]
    return df[NUM + CAT + ["price"]]


def trim_outliers(df):
    # training data only: drop extreme price per sqft inside each location
    rate = df.price / df.total_sqft
    low = rate.groupby(df.location).transform("quantile", 0.02)
    high = rate.groupby(df.location).transform("quantile", 0.98)
    return df[(rate >= low) & (rate <= high)]
