import json
import threading
import time
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objs as go
import statsmodels.api as sm
import streamlit as st
from websocket import WebSocketApp

# -----------------------------
# CONFIG
# -----------------------------
SYMBOLS = ["BTCUSDT", "ETHUSDT"]
WINDOW = 60
ALERT_Z = 2.0

# -----------------------------
# SHARED STATE
# -----------------------------
tick_data = {s: [] for s in SYMBOLS}
lock = threading.Lock()

# -----------------------------
# BINANCE WEBSOCKET
# -----------------------------
def on_message(ws, message):
    data = json.loads(message)
    symbol = data["s"]
    price = float(data["p"])
    ts = pd.to_datetime(data["T"], unit="ms")

    with lock:
        tick_data[symbol].append((ts, price))
        tick_data[symbol] = tick_data[symbol][-2000:]


def start_ws():
    streams = "/".join([f"{s.lower()}@trade" for s in SYMBOLS])
    url = f"wss://stream.binance.com:9443/stream?streams={streams}"

    ws = WebSocketApp(
        url,
        on_message=lambda ws, msg: on_message(ws, json.loads(msg)["data"]),
    )
    ws.run_forever()


threading.Thread(target=start_ws, daemon=True).start()

# -----------------------------
# ANALYTICS
# -----------------------------
def compute_analytics(df1, df2):
    df = pd.concat([df1, df2], axis=1).dropna()
    df.columns = ["p1", "p2"]

    X = sm.add_constant(df["p2"])
    model = sm.OLS(df["p1"], X).fit()
    hedge_ratio = model.params[1]

    spread = df["p1"] - hedge_ratio * df["p2"]
    z = (spread - spread.rolling(WINDOW).mean()) / spread.rolling(WINDOW).std()

    corr = df["p1"].rolling(WINDOW).corr(df["p2"])

    return hedge_ratio, spread, z, corr


# -----------------------------
# STREAMLIT UI
# -----------------------------
st.set_page_config(layout="wide")
st.title("📈 Cryptocurrency Pairs Trading Monitor")

symbol1 = st.sidebar.selectbox("Symbol 1", SYMBOLS, index=0)
symbol2 = st.sidebar.selectbox("Symbol 2", SYMBOLS, index=1)
window = st.sidebar.slider("Rolling Window", 20, 200, WINDOW)
alert_z = st.sidebar.slider("Z-Score Alert", 1.0, 4.0, ALERT_Z)

placeholder = st.empty()

while True:
    with lock:
        if len(tick_data[symbol1]) < window or len(tick_data[symbol2]) < window:
            time.sleep(1)
            continue

        df1 = pd.DataFrame(tick_data[symbol1], columns=["time", "price"]).set_index("time")
        df2 = pd.DataFrame(tick_data[symbol2], columns=["time", "price"]).set_index("time")

    hedge, spread, z, corr = compute_analytics(df1["price"], df2["price"])

    latest_z = z.iloc[-1]
    alert_active = abs(latest_z) > alert_z

    with placeholder.container():
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Hedge Ratio", f"{hedge:.3f}")
        col2.metric("Z-Score", f"{latest_z:.2f}")
        col3.metric("Spread", f"{spread.iloc[-1]:.2f}")
        col4.metric("Alert", "ACTIVE 🚨" if alert_active else "Normal")

        # Price Chart
        fig_price = go.Figure()
        fig_price.add_trace(go.Scatter(x=df1.index, y=df1["price"], name=symbol1))
        fig_price.add_trace(go.Scatter(x=df2.index, y=df2["price"], name=symbol2))
        fig_price.update_layout(title="Price Chart")

        # Spread & Z
        fig_spread = go.Figure()
        fig_spread.add_trace(go.Scatter(x=spread.index, y=spread, name="Spread"))
        fig_spread.add_trace(go.Scatter(x=z.index, y=z, name="Z-Score", yaxis="y2"))
        fig_spread.update_layout(
            title="Spread & Z-Score",
            yaxis2=dict(overlaying="y", side="right"),
        )

        # Correlation
        fig_corr = go.Figure()
        fig_corr.add_trace(go.Scatter(x=corr.index, y=corr, name="Rolling Corr"))
        fig_corr.update_layout(title="Rolling Correlation")

        st.plotly_chart(fig_price, use_container_width=True)
        st.plotly_chart(fig_spread, use_container_width=True)
        st.plotly_chart(fig_corr, use_container_width=True)

        # Export
        export_df = pd.DataFrame(
            {
                "price1": df1["price"],
                "price2": df2["price"],
                "spread": spread,
                "zscore": z,
                "correlation": corr,
            }
        ).dropna()

        st.download_button(
            "⬇️ Download CSV",
            export_df.to_csv().encode(),
            "analytics.csv",
            "text/csv",
        )

    time.sleep(1)
