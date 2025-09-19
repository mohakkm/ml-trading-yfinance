import pandas as pd
import numpy as np

def add_features(df):
    df["return"] = df["Close"].pct_change()
    df["ma5"] = df["Close"].rolling(5).mean()
    df["ma20"] = df["Close"].rolling(20).mean()
    df["volatility"] = df["return"].rolling(10).std()

    # RSI
    delta = df["Close"].diff()
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    avg_gain = pd.Series(gain.squeeze()).rolling(14).mean()
    avg_loss = pd.Series(loss.squeeze()).rolling(14).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    df["rsi"] = 100 - (100 / (1 + rs))

    # Target: 1 if next day up, else 0
    df["target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

    return df.dropna()
