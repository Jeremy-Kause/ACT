# Crypto Algorithmic Trading - Execution and Evaluation

This document outlines the architecture, logic, and operational details of the realtime execution engine and the historical evaluation scripts for the Crypto Algorithmic Trading (ACT) project.

## 1. Realtime Trading Engine (`src/scripts/realtime.py`)

The `realtime.py` script serves as the core trading engine for Phase 4 (Production/Paper Trading). It handles real-time data fetching, model inference, portfolio management, and position lifecycle management.

### 1.1. Dynamic Model Selection
To optimize performance across different types of assets, the trading engine employs a dynamic model selection strategy in the `LiveTrader.load_models()` function:
- **Combined Model (`COMBINED_entry_model.pkl`)**: Used for highly volatile altcoins (e.g., SOL, XRP). The combined model aggregates data across multiple coins to better generalize patterns in high-volatility environments.
- **Individual Models (`[COIN]_entry_model.pkl`)**: Used for established "blue-chip" coins (e.g., BTC, BNB). If an individual model is missing for a specific coin, the system gracefully falls back to the Combined Model.

### 1.2. Static Exit Rules (SL/TP)
The execution engine enforces strict risk management using fixed threshold exit rules.
- **Stop Loss (SL)**: 2%
- **Take Profit (TP)**: 3%

These are evaluated continuously (or on the 1-hour candle) in the `check_exit_signal()` function by comparing the current low to the calculated SL price and the current high to the calculated TP price. A maximum holding period of 64 hours (`max_hold_1h = 16 * 4`) acts as a time-based stop.

### 1.3. Portfolio and Regime-Aware Sizing
The `Portfolio` class governs capital allocation and ensures global risk limits:
- **Regime-Aware Sizing**: Position sizing adapts to the macro regime identified by the models. It allocates a larger percentage of available equity (up to 25%) during bearish trending/choppy regimes and a smaller percentage (12.5%) during bullish regimes.
- **Global Constraints**: The system strictly limits the total capital usage to 60% of the total portfolio equity to avoid overexposure.

### 1.4. Key Functions
- `fetch_live_data()`: Connects to the Binance Spot API via `ccxt` to fetch 1d, 4h, and 1h OHLCV data. It calculates necessary indicators (EMA, ADX, macro-trend) and constructs the final feature set required by the XGBoost models.
- `run_single_step()`: Executed continuously in a loop. It orchestrates the flow of fetching data, checking entry probabilities (`prob >= 0.55`), opening positions (`execute_buy`), monitoring open trades against SL/TP (`check_exit_signal`), and closing positions (`execute_sell`).
- `print_dashboard()`: Renders a real-time terminal dashboard containing the portfolio state, running trades, unrealized/realized P&L, and event logs.

---

## 2. Evaluation Scripts

The evaluation scripts are designed to backtest and analyze the performance of the trained Machine Learning models against historical, unseen test data.

### 2.1. `evaluate_comparison.py` (Compounding Dollar Test)
This script performs a robust head-to-head comparison between the Individual models and the Combined model across all traded coins.
- **Compound Dollar Testing**: Instead of just evaluating percentages, it starts with a simulated capital of $100 per coin. When a trade is won, the profit is compounded and added to the balance for the next trade (`balance *= (1 + t_prof)`).
- **Simulation Logic**: The `simulate_trade()` function projects forward from the 4-hour entry signal to the subsequent 1-hour candles. It checks if the 1-hour `low` hits the 2% SL, or if the 1-hour `high` hits the 3% TP.
- **Output**: The script prints a comparative table showing the end balance, total trades, and win rate for both the Individual and Combined models, declaring a "winner" for each coin based on the final compounded balance.

### 2.2. `evaluate_all.py` (Hybrid Model Evaluation)
This script is focused purely on evaluating the overall performance of the SMC Hybrid (Combined) Model on unseen test sets across all coins.
- **Metrics Calculated**: Computes the Total Trades, Total Wins, Total Losses, Win Rate (WR%), and cumulative (uncompounded) Profit%.
- **Exit Logic**: Inherits the same strict 2% SL and 3% TP rules as the comparison script, ensuring backtest consistency with the real-time execution parameters.
- **Execution**: Easily run from the terminal to gain a high-level overview of the global model's expected performance in live market conditions.
