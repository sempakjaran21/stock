from trading_logic import TradingBot
import logging
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO)
bot = TradingBot()
ticker = "BBCA.JK"
print(f"Testing local signal for {ticker}...")

# Fetch data manually to check size
data = bot.fetch_stock_data(ticker, period="14d", interval="5m")
print(f"Data size: {len(data)}")

x, y, cols = bot._prepare_dataset(data, is_scalp=True)
if x is not None:
    print(f"Dataset size (after feature engineering and dropping NaNs): {len(x)}")
    print(f"Class distribution:\n{y.value_counts()}")
else:
    print("Dataset is None!")

plan = bot.get_trade_plan(ticker=ticker)
print("\n--- Trade Plan ---")
for k, v in plan.items():
    if k != 'accuracy_report':
        print(f"{k}: {v}")
print("\n--- Accuracy Report ---")
for k, v in plan.get('accuracy_report', {}).items():
    print(f"{k}: {v}")
