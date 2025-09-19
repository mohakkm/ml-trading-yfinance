import yfinance as yf

def get_data(ticker="AAPL", start="2018-01-01", end="2023-01-01", interval="1d"):
    df = yf.download(ticker, start=start, end=end, interval=interval)
    df.to_csv("data")
    return df
    

