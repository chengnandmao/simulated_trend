import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)
data_dir = Path("D:/QQQ_simulated_trend/data")

def generate_price_data(name, start_date, end_date, start_price, drift, volatility, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, end=end_date)
    n = len(dates)
    dt = 1.0 / 252
    returns = rng.normal(drift * dt, volatility * np.sqrt(dt), n)
    price = start_price * np.exp(np.cumsum(returns))
    df = pd.DataFrame({"Date": dates, "Close": price})
    return df

datasets = [
    {"name": "csi300", "start_date": "2010-01-01", "end_date": "2026-07-09", "start_price": 3500, "drift": 0.02, "volatility": 0.25, "seed": 1},
    {"name": "qqq", "start_date": "2010-01-01", "end_date": "2026-07-09", "start_price": 45, "drift": 0.12, "volatility": 0.20, "seed": 2},
    {"name": "btc", "start_date": "2015-01-01", "end_date": "2026-07-09", "start_price": 400, "drift": 0.25, "volatility": 0.50, "seed": 3},
    {"name": "kcb50", "start_date": "2020-01-01", "end_date": "2026-07-09", "start_price": 1400, "drift": -0.02, "volatility": 0.30, "seed": 4},
    {"name": "spy", "start_date": "2010-01-01", "end_date": "2026-07-09", "start_price": 115, "drift": 0.10, "volatility": 0.18, "seed": 5},
    {"name": "eth", "start_date": "2016-01-01", "end_date": "2026-07-09", "start_price": 10, "drift": 0.35, "volatility": 0.60, "seed": 6},
]

for ds in datasets:
    df = generate_price_data(**ds)
    path = data_dir / f"{ds['name']}.csv"
    df.to_csv(path, index=False)
    print(f"Generated {path.name}: {len(df)} rows, {ds['start_price']} -> {df['Close'].iloc[-1]:.2f}")

print("All data generated!")
