import os
import time
import logging
import pickle
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import ccxt
import xgboost as xgb
from stable_baselines3 import PPO

from src.core.indicators import calculate_all_indicators, calculate_ema, calculate_adx, calculate_atr
from src.core.features import BINARY_FEATURES, SELECTED_FEATURES

# ==============================================================================
# CRYPTO AI — REALTIME TRADING ENGINE (Phase 4 - Production/Paper Trading)
# ==============================================================================

# File logger for technical issues and raw logs
logging.basicConfig(
    filename="reports/technical_debug.log",
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

class Portfolio:
    def __init__(self, initial_usdt):
        self.initial_usdt = initial_usdt
        self.balance_usdt = initial_usdt
        self.open_positions = {} # symbol -> current_market_value
        
    def update_position(self, symbol, value):
        self.open_positions[symbol] = value
        
    def remove_position(self, symbol):
        if symbol in self.open_positions:
            del self.open_positions[symbol]
            
    def get_equity(self):
        return self.balance_usdt + sum(self.open_positions.values())
        
    def get_used_capital(self):
        return sum(self.open_positions.values())

    def deduct(self, regime):
        equity = self.get_equity()
        
        # Regime-aware sizing: 25% max for bearish, 12.5% max for bullish
        if "Bearish Trending" in regime or "Bearish Choppy" in regime:
            target_alloc_pct = 0.25
        else:
            target_alloc_pct = 0.125
            
        requested_amount = equity * target_alloc_pct
        used_capital = self.get_used_capital()
        max_allowed_total = 0.60 * equity
        
        if used_capital + requested_amount > max_allowed_total:
            return False, 0.0, f"Global limit 60% reached (Eq: ${equity:.2f}, Used: ${used_capital:.2f})"
            
        if requested_amount > self.balance_usdt:
            return False, 0.0, f"Insufficient cash (Need: ${requested_amount:.2f}, Cash: ${self.balance_usdt:.2f})"
            
        self.balance_usdt -= requested_amount
        return True, requested_amount, "Success"

    def add(self, amount):
        self.balance_usdt += amount


class LiveTrader:
    def __init__(self, coin="BTC", portfolio=None):
        self.coin = coin
        self.symbol = f"{coin}/USDT"
        self.portfolio = portfolio
        self.trade_cost_usdt = 0.0
        
        self.exchange = ccxt.binance({
            'enableRateLimit': True,
            'options': {
                'defaultType': 'spot',
                'fetchMarkets': ['spot'], 
            },
        })
        self.exchange.urls['api']['public'] = 'https://data-api.binance.vision/api/v3'
        self.exchange.urls['api']['sapi'] = 'https://data-api.binance.vision/sapi/v1'
        self.exchange.urls['api']['wapi'] = 'https://data-api.binance.vision/wapi/v3'
        self.exchange.urls['api']['fapiPublic'] = 'https://fapi.binance.com/fapi/v1'
        self.exchange.urls['api']['dapiPublic'] = 'https://dapi.binance.com/dapi/v1'
        
        self.in_position = False
        self.entry_price = 0.0
        self.amount_held = 0.0
        self.max_unrealized_pnl = 0.0
        self.candles_held_1h = 0
        self.entry_features_4h = None
        self.current_trade_info = {} 
        
        self.max_hold_1h = 16 * 4 
        
        self.load_models()
        
    def load_models(self):
        scaler_path = f"data/ml/features/{self.coin}_scaler.pkl"
        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)
            
        xgb_path = "models/ml/COMBINED_entry_model.json"
        self.xgb_model = xgb.XGBClassifier()
        self.xgb_model.load_model(xgb_path)
        
        rl_path = f"models/rl/{self.coin}_ppo_exit.zip"
        self.rl_model = PPO.load(rl_path)

    def log_trade_event(self, event_type, **kwargs):
        log_file = "reports/live_trading_log.csv"
        os.makedirs("reports", exist_ok=True)
        file_exists = os.path.exists(log_file)
        
        expected_wr = {
            "Bearish Trending": 62.2, "Bearish Choppy": 55.8,
            "Bullish Choppy": 52.1, "Bullish Trending": 47.3
        }
        
        now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        if event_type == "ENTRY":
            regime = kwargs.get("regime", "Unknown")
            prob = kwargs.get("prob", 0.0)
            price = kwargs.get("price", 0.0)
            
            with open(log_file, "a", encoding='utf-8') as f:
                if not file_exists:
                    f.write("timestamp,coin,event,regime,confidence,price,exit_reason,actual_pnl_pct,expected_wr\n")
                f.write(f"{now},{self.symbol},ENTRY,{regime},{prob*100:.1f}%,{price},,,\n")
                
        elif event_type == "EXIT":
            regime = self.current_trade_info.get("regime", "Unknown")
            prob = self.current_trade_info.get("prob", 0.0)
            reason = kwargs.get("reason", "Unknown")
            pnl_pct = kwargs.get("pnl_pct", 0.0)
            exp_wr = expected_wr.get(regime, 0.0)
            
            result_tag = "TP" if pnl_pct > 0 else "SL"
            if reason == "Timeout":
                result_tag = "Timeout"
                
            with open(log_file, "a", encoding='utf-8') as f:
                f.write(f"{now},{self.symbol},EXIT,{regime},{prob*100:.1f}%,,{reason} ({result_tag}),{pnl_pct:.2f}%,{exp_wr}%\n")

    def _fetch_binance_ohlcv(self, timeframe, limit=300):
        data = self.exchange.fetch_ohlcv(self.symbol, timeframe=timeframe, limit=limit)
        df = pd.DataFrame(data, columns=['open_time', 'open', 'high', 'low', 'close', 'volume'])
        df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
        return df

    def fetch_live_data(self):
        try:
            df_1d = self._fetch_binance_ohlcv('1d', limit=200)
            df_4h = self._fetch_binance_ohlcv('4h', limit=200)
            df_1h = self._fetch_binance_ohlcv('1h', limit=200)
            
            df_1d['ema_50'] = calculate_ema(df_1d, 50)
            adx_1d = calculate_adx(df_1d, 14)
            df_1d['adx'] = adx_1d['adx']
            
            is_bullish = (df_1d['close'] > df_1d['ema_50']) & (df_1d['adx'] > 20)
            df_1d['is_macro_bullish'] = is_bullish.astype(int)
            df_1d['is_macro_bullish'] = df_1d['is_macro_bullish'].shift(1)
            df_macro = df_1d[['open_time', 'is_macro_bullish']].dropna()
            
            df_4h = pd.merge_asof(df_4h, df_macro, on="open_time", direction="backward")
            df_4h['is_macro_bullish'] = df_4h['is_macro_bullish'].fillna(0)
            
            df_4h['returns'] = df_4h['close'].pct_change()
            df_4h['range_pct'] = (df_4h['high'] - df_4h['low']) / df_4h['open'] * 100
            df_4h['body_pct'] = (df_4h['close'] - df_4h['open']) / df_4h['open'] * 100
            df_4h = calculate_all_indicators(df_4h)
            
            last_closed_4h = df_4h.iloc[-2].copy()
            features_dict = {feat: [last_closed_4h[feat]] for feat in SELECTED_FEATURES}
            df_features = pd.DataFrame(features_dict)
            
            scale_cols = [f for f in SELECTED_FEATURES if f not in BINARY_FEATURES]
            df_features[scale_cols] = self.scaler.transform(df_features[scale_cols])
            
            last_closed_1h = df_1h.iloc[-2]
            df_1h['atr_14'] = calculate_atr(df_1h, 14)
            current_atr = df_1h.iloc[-2]['atr_14']
            current_close = last_closed_1h['close']
            
            c_str = "Choppy" if last_closed_4h['choppiness'] > 50 else "Trending"
            m_str = "Bullish" if last_closed_4h['is_macro_bullish'] == 1 else "Bearish"
            current_regime = f"{m_str} {c_str}"
            
            return df_features.values[0], current_close, current_atr, current_regime
            
        except Exception as e:
            logging.error(f"Error fetching live data for {self.symbol}: {e}")
            return None, None, None, None

    def check_entry_signal(self, features_4h):
        feat_matrix = np.array([features_4h])
        prob_buy = self.xgb_model.predict_proba(feat_matrix)[0][1]
        return prob_buy >= 0.60, prob_buy

    def check_exit_signal(self, current_close, current_atr):
        unrealized_pnl = ((current_close - self.entry_price) / self.entry_price) * 100
        if unrealized_pnl > self.max_unrealized_pnl:
            self.max_unrealized_pnl = unrealized_pnl
            
        candles_held_norm = self.candles_held_1h / self.max_hold_1h
        
        obs = np.append(
            self.entry_features_4h, 
            [unrealized_pnl, candles_held_norm, self.max_unrealized_pnl]
        ).astype(np.float32)
        
        action, _ = self.rl_model.predict(obs, deterministic=True)
        return action == 1, unrealized_pnl

    def execute_buy(self, current_price, features_4h, prob, regime, allocation):
        self.trade_cost_usdt = allocation
        amount = allocation / current_price
        
        self.in_position = True
        self.entry_price = current_price
        self.amount_held = amount
        self.max_unrealized_pnl = 0.0
        self.candles_held_1h = 0
        self.entry_features_4h = features_4h 
        
        self.portfolio.update_position(self.symbol, allocation)
        
        self.current_trade_info = {
            "prob": prob,
            "regime": regime
        }
        
        self.log_trade_event("ENTRY", prob=prob, regime=regime, price=current_price)

    def execute_sell(self, current_price, reason="RL Action"):
        pnl_pct = ((current_price - self.entry_price) / self.entry_price) * 100
        pnl_val = self.trade_cost_usdt * (pnl_pct / 100)
        return_amount = self.trade_cost_usdt + pnl_val
        
        self.portfolio.add(return_amount)
        self.portfolio.remove_position(self.symbol)
        
        self.log_trade_event("EXIT", pnl_pct=pnl_pct, reason=reason)
        
        self.in_position = False
        self.entry_price = 0.0
        self.amount_held = 0.0
        self.entry_features_4h = None
        self.current_trade_info = {}
        
        return pnl_pct, pnl_val

    def run_single_step(self):
        logs = []
        state = {
            "coin": self.symbol,
            "regime": "-",
            "confidence": "-",
            "signal": "-",
            "alloc_val": 0.0,
            "alloc_pct": 0.0,
            "unrealized_val": 0.0,
            "unrealized_pct": 0.0,
            "realized_pct": 0.0,
            "realized_val": 0.0
        }
        
        features_4h, current_close, current_atr, current_regime = self.fetch_live_data()
        
        if features_4h is None:
            logs.append(f"[WARN] {self.symbol} API Fetch Failed")
            return state, logs
            
        state["regime"] = current_regime
        
        if not self.in_position:
            signal, prob = self.check_entry_signal(features_4h)
            state["confidence"] = f"{prob*100:.1f}%"
            
            if signal:
                success, amount, reason = self.portfolio.deduct(current_regime)
                if success:
                    self.execute_buy(current_close, features_4h, prob, current_regime, amount)
                    state["signal"] = "BUY"
                    state["alloc_val"] = amount
                    state["alloc_pct"] = (amount / self.portfolio.get_equity()) * 100
                    logs.append(f"[BUY] {self.symbol} | {current_regime} | Conf: {prob*100:.1f}% | Alloc: ${amount:.2f} (Limit Check OK)")
                else:
                    state["signal"] = "SKIP"
                    logs.append(f"[SKIP] {self.symbol} Limit Reached | Reason: {reason}")
            else:
                state["signal"] = "WAIT"
                logs.append(f"[WAIT] {self.symbol} Conf {prob*100:.1f}% < 60.0%")
        else:
            self.candles_held_1h += 1
            current_value = self.amount_held * current_close
            self.portfolio.update_position(self.symbol, current_value)
            
            unrealized_pct = ((current_close - self.entry_price) / self.entry_price) * 100
            unrealized_val = current_value - self.trade_cost_usdt
            
            state["confidence"] = f"{self.current_trade_info['prob']*100:.1f}%"
            state["alloc_val"] = self.trade_cost_usdt
            state["alloc_pct"] = (self.trade_cost_usdt / self.portfolio.get_equity()) * 100
            state["unrealized_val"] = unrealized_val
            state["unrealized_pct"] = unrealized_pct
            
            sl_price = self.entry_price - (1.5 * current_atr)
            if current_close <= sl_price:
                pnl_pct, pnl_val = self.execute_sell(current_close, reason="Hard SL")
                state["signal"] = "SELL"
                state["realized_pct"] = pnl_pct
                state["realized_val"] = pnl_val
                logs.append(f"[SELL] {self.symbol} Hard SL | Realized: {pnl_pct:+.2f}% (${pnl_val:+.2f})")
            elif self.candles_held_1h >= self.max_hold_1h:
                pnl_pct, pnl_val = self.execute_sell(current_close, reason="Timeout")
                state["signal"] = "SELL"
                state["realized_pct"] = pnl_pct
                state["realized_val"] = pnl_val
                logs.append(f"[SELL] {self.symbol} Timeout | Realized: {pnl_pct:+.2f}% (${pnl_val:+.2f})")
            else:
                sell_signal, current_pnl = self.check_exit_signal(current_close, current_atr)
                if sell_signal:
                    pnl_pct, pnl_val = self.execute_sell(current_close, reason="RL Exit")
                    state["signal"] = "SELL"
                    state["realized_pct"] = pnl_pct
                    state["realized_val"] = pnl_val
                    logs.append(f"[SELL] {self.symbol} RL Exit | Realized: {pnl_pct:+.2f}% (${pnl_val:+.2f})")
                else:
                    state["signal"] = "OPEN"
                    logs.append(f"[OPEN] {self.symbol} Hold hour {self.candles_held_1h} | Unrealized: {unrealized_pct:+.2f}% (${unrealized_val:+.2f})")
                    
        return state, logs


def print_dashboard(portfolio, states, all_logs, next_time):
    # Bersihkan layar untuk rewrite dashboard baru
    os.system('cls' if os.name == 'nt' else 'clear')
    
    equity = portfolio.get_equity()
    used_cap = portfolio.get_used_capital()
    cash = portfolio.balance_usdt
    used_pct = (used_cap / equity) * 100 if equity > 0 else 0
    
    print("=" * 115)
    print(f" ACT LIVE TRADING DASHBOARD | Scan Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 115)
    
    # KARTU RINGKASAN
    print(f" [PORTFOLIO] Initial: ${portfolio.initial_usdt:,.2f} | Equity: ${equity:,.2f} | Cash: ${cash:,.2f}")
    print(f" [LIMITS]    Used: ${used_cap:,.2f} / ${equity*0.60:,.2f} (Limit 60%) | Usage: {used_pct:.1f}%")
    print("-" * 115)
    
    # TABEL
    header = f" {'COIN':<10} | {'REGIME':<20} | {'CONF':<7} | {'SIGNAL':<6} | {'ALLOCATION':<15} | {'UNREALIZED P&L':<18} | {'REALIZED P&L':<15}"
    print(header)
    print("-" * 115)
    
    for s in states:
        alloc_str = f"${s['alloc_val']:.2f} ({s['alloc_pct']:.1f}%)" if s['alloc_val'] > 0 else "-"
        unrealized_str = f"${s['unrealized_val']:+.2f} ({s['unrealized_pct']:+.2f}%)" if s['signal'] == 'OPEN' else "-"
        realized_str = f"${s['realized_val']:+.2f} ({s['realized_pct']:+.2f}%)" if s['signal'] == 'SELL' else "-"
        
        row = f" {s['coin']:<10} | {s['regime']:<20} | {s['confidence']:<7} | {s['signal']:<6} | {alloc_str:<15} | {unrealized_str:<18} | {realized_str:<15}"
        print(row)
        
    print("=" * 115)
    print(" DETAILED LOGS:")
    for log in all_logs:
        print(f"  {log}")
    print("=" * 115)
    print(f" [SLEEP] Menunggu menuju candle 1 jam berikutnya. Next Scan: {next_time.strftime('%H:%M:00')}")
    print("=" * 115)

def sleep_until_next_hour():
    now = datetime.now()
    minutes_to_next_hour = 59 - now.minute
    seconds_to_next_minute = 60 - now.second
    sleep_seconds = (minutes_to_next_hour * 60) + seconds_to_next_minute
    
    target_time = now + timedelta(seconds=sleep_seconds)
    time.sleep(sleep_seconds)
    return target_time

if __name__ == "__main__":
    COINS = ["BTC", "BNB", "SOL", "XRP", "ETH"]
    INITIAL_USDT = 200.0
    
    portfolio = Portfolio(INITIAL_USDT)
    bots = []
    
    print("Menginisialisasi bot dan memuat model AI...")
    for coin in COINS:
        try:
            bot = LiveTrader(coin=coin, portfolio=portfolio)
            bots.append(bot)
        except Exception as e:
            logging.error(f"Gagal memuat AI untuk {coin}: {e}")
            
    if not bots:
        print("[ERROR] Tidak ada satupun bot yang berhasil dimuat. Berhenti.")
        exit()
        
    while True:
        states = []
        all_logs = []
        
        for bot in bots:
            state, logs = bot.run_single_step()
            states.append(state)
            all_logs.extend(logs)
            time.sleep(1) # Hindari rate limit API
            
        now = datetime.now()
        target_time = now + timedelta(seconds=((59 - now.minute) * 60 + (60 - now.second)))
        
        print_dashboard(portfolio, states, all_logs, target_time)
        sleep_until_next_hour()
