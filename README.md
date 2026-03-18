📈 Automated Futures Trading Strategy (Kite Connect)

This repository contains a fully automated trading system built using the Kite Connect API. The system scans futures instruments, applies multi-timeframe technical strategies, and executes trades programmatically with robust error handling and state persistence.

📄 Source file:

🚀 Features

🔄 Fully Automated Trading Loop

⏱️ Time-controlled execution (starts after market open)

📊 Multi-timeframe strategy (5-min + 15-min)

📉 Adaptive Trend Detection (custom Pine Script translation)

⚡ ZLEMA + ATR-based volatility bands

📦 Basket Order Execution

🧠 State Persistence (auto-recovery on crash)

🔁 Auto-Restart on API / Network Failures

📲 Telegram Notifications for events & failures

🛑 Manual override support for trades

🧠 Strategy Overview
1. Indicator Layer (5-Minute Data)

ZLEMA (Zero Lag EMA)

ATR-based Volatility Bands

Adaptive Trend Flow

Detects trend direction (+1 / -1)

Generates:

buy_signal

sell_signal

2. Confirmation Layer (15-Minute Data)

Re-validates signals using:

ZLEMA

ATR bands

Trend confirmation

3. Execution Logic

Trades only when:

Trend flip occurs (BUY ↔ SELL)

Multi-timeframe alignment is satisfied

Orders are grouped into basket executions

🏗️ Architecture
Market Data (Kite API)
        ↓
5-min Strategy Engine
        ↓
Signal Detection (Adaptive Trend)
        ↓
15-min Confirmation
        ↓
Trade Decision Engine
        ↓
Order Basket Builder
        ↓
Execution via Kite API
📂 Key Components
🔹 adaptive_trend_flow

Core strategy logic

Generates trend + buy/sell signals

🔹 ZLEMAX

Zero-lag EMA calculation

🔹 atr

Volatility measurement

🔹 strategy()

Main execution loop

Handles:

Data fetching

Signal generation

Order preparation

Exception handling

🔹 State Management

save_loop_state()

load_loop_state()

Ensures recovery after crashes

🔹 Error Handling

Handles:

Network failures

Kite API errors

Timeouts

Permission issues

Auto-restarts script and resumes from last state.

⏰ Execution Flow

Script waits until 9:15 AM

Fetches all tradable instruments

Filters:

Futures only

Valid expiry

Runs strategy per instrument:

Generate signals

Validate conditions

Builds order basket

Executes trades

Sends notifications

⚙️ Requirements

Install dependencies:

pip install kiteconnect pandas numpy ta requests psutil scipy python-dateutil
🔐 Configuration

You must configure:

Kite API credentials

Telegram Bot Token & Chat ID

Trading parameters:

Timeframes (interval_5, interval_15)

Date ranges

Sensitivity parameters

📲 Telegram Integration

The system sends alerts for:

Restart events

Errors

Trading completion

Profit updates

⚠️ Risk Disclaimer

This project is for educational and research purposes only.

Automated trading involves significant financial risk

Use paper trading before live deployment

Ensure proper risk management and capital allocation

🧩 Future Improvements

🔮 Integration with ML / QSVM / LSTM models (your pipeline direction)

📊 Performance analytics dashboard

⚡ Async execution for faster scanning

🧪 Backtesting framework

🛡️ Better risk management (SL/TP engine)

🤝 Contribution

Feel free to fork and improve:

Strategy enhancements

Execution optimization

New indicators

👨‍💻 Author

Developed as part of an advanced hybrid trading system combining:

Classical Technical Analysis

Algorithmic Execution

Future integration with Quantum + ML models
