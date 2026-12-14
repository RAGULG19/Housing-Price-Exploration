import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from prep import load, trim_outliers, NUM, CAT


def build(model):
    numeric = Pipeline([("fill", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    category = OneHotEncoder(min_frequency=10, handle_unknown="infrequent_if_exist")
    pre = ColumnTransformer([("num", numeric, NUM), ("cat", category, CAT)])
    return Pipeline([("pre", pre), ("model", model)])


def fit(model, data):
    data = trim_outliers(data)
    return build(model).fit(data[NUM + CAT], np.log(data.price))


def predict(pipe, data):
    return np.exp(pipe.predict(data[NUM + CAT]))


train, test = train_test_split(load(), test_size=0.2, random_state=42)

models = {
    "Linear": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=3,
                                           random_state=42, n_jobs=-1),
}

# compare with 5 fold cross validation on the training part only
scores, errors = {}, {}
for name, model in models.items():
    r2, ratio = [], []
    for a, b in KFold(5, shuffle=True, random_state=42).split(train):
        val = train.iloc[b]
        pred = predict(fit(model, train.iloc[a]), val)
        r2.append(r2_score(np.log(val.price), np.log(pred)))
        ratio.extend(val.price / pred)
    scores[name], errors[name] = np.mean(r2), ratio
    print(f"{name:14s} CV R2 (log price) = {scores[name]:.3f}")

best = max(scores, key=scores.get)
pipe = fit(models[best], train)
pred = predict(pipe, test)
mae = mean_absolute_error(test.price, pred)
r2 = r2_score(test.price, pred)
# fair range: middle 80% of (actual / predicted) seen during validation
low, high = np.quantile(errors[best], [0.1, 0.9])
inside = np.mean((test.price >= pred * low) & (test.price <= pred * high))
print(f"Best: {best} | test MAE {mae:.1f} lakhs | R2 {r2:.3f} | inside range {inside:.0%}")

joblib.dump({"pipe": pipe, "low": low, "high": high, "name": best,
             "mae": mae, "r2": r2}, "model.joblib", compress=3)
print(f"Median error {np.median(np.abs(pred - test.price) / test.price):.1%} | "
      f"R2 on log price {r2_score(np.log(test.price), np.log(pred)):.3f}")
