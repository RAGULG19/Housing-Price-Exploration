import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from prep import load, NUM

os.makedirs("charts", exist_ok=True)
df = load()


def save(name, title):
    plt.title(title)
    plt.tight_layout()
    plt.savefig(f"charts/{name}.png")
    plt.close()


df.price.plot.hist(bins=60, range=(0, 500))
save("price", "Price (lakhs)")
np.log(df.price).plot.hist(bins=60)
save("log_price", "Log of price")
plt.scatter(df.total_sqft, df.price, s=4)
plt.xlim(0, 8000)
plt.ylim(0, 800)
save("area_vs_price", "Area vs price")
df.location.value_counts().head(10).plot.barh()
save("locations", "Top 10 locations by listings")

# multicollinearity check (VIF)
x = df[NUM].dropna()
vif = np.diag(np.linalg.inv(x.corr().values))
for col, v in zip(NUM, vif):
    print(f"{col:12s} VIF = {v:.2f}")
