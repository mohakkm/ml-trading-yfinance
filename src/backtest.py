import matplotlib.pyplot as plt

def backtest(df, preds, model_name):
    df[f"pred_{model_name}"] = preds
    df[f"strategy_{model_name}"] = df[f"pred_{model_name}"] * df["return"]

    df[["return", f"strategy_{model_name}"]].cumsum().plot(figsize=(12,6), title=f"{model_name} Strategy vs Market")
    plt.savefig(f"results/{model_name}_equity_curve.png")
    plt.show()
