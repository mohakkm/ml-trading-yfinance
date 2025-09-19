from src.data_loader import get_data
from src.features import add_features
from src.model import train_models, evaluate
from src.backtest import backtest

# Load Data
df = get_data("AAPL")
df = add_features(df)

# Split
X = df[["ma5", "ma20", "volatility", "rsi", "return"]]
y = df["target"]
split = int(0.8 * len(X))
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# Train
rf, gb = train_models(X_train, y_train)

# Evaluate + Backtest
acc_rf, preds_rf = evaluate(rf, X_test, y_test)
acc_gb, preds_gb = evaluate(gb, X_test, y_test)

print("RF Accuracy:", acc_rf)
print("GB Accuracy:", acc_gb)

backtest(df.iloc[split:], preds_rf, "RF")
backtest(df.iloc[split:], preds_gb, "GB")
