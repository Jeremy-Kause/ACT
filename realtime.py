import os
import time
import logging
import pickle
from datetime import datetime
import pandas as pd
import numpy as np
import ccxt
import xgboost as xgb
from stable_baselines3 import PPO

# Import komponen dari project
from indicators import calculate_all_indicators, calculate_ema, calculate_adx, calculate_atr
from features import BINARY_FEATURES, SELECTED_FEATURES

# ==============================================================================
# CRYPTO AI — REALTIME TRADING ENGINE (Phase 3)
# ==============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s │ %(levelname)s │ %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

class LiveTrader:
    def __init__(self, coin="BTC", trade_usdt=100.0, paper_trading=True):
        self.coin = coin
        self.symbol = f"{coin}/USDT"
        self.trade_usdt = trade_usdt
        self.paper_trading = paper_trading
        
        # 1. Inisialisasi Bursa (Binance)
        self.exchange = ccxt.binance({
            'enableRateLimit': True,
            'options': {
                'defaultType': 'spot',
                'fetchMarkets': ['spot'], # [PENTING] Mencegah CCXT menarik data Futures (fapi)
            },
        })
        
        # Mengganti endpoint default ke Binance Vision agar tidak di-block ISP Indonesia
        self.exchange.urls['api']['public'] = 'https://data-api.binance.vision/api/v3'
        self.exchange.urls['api']['sapi'] = 'https://data-api.binance.vision/sapi/v1'
        self.exchange.urls['api']['wapi'] = 'https://data-api.binance.vision/wapi/v3'
        # Membelokkan juga trafik fapi/dapi (walau seharusnya sudah di-skip oleh opsi fetchMarkets)
        self.exchange.urls['api']['fapiPublic'] = 'https://fapi.binance.com/fapi/v1'
        self.exchange.urls['api']['dapiPublic'] = 'https://dapi.binance.com/dapi/v1'
        
        # 2. Status Portofolio & State RL
        self.in_position = False
        self.entry_price = 0.0
        self.amount_held = 0.0
        self.max_unrealized_pnl = 0.0
        self.candles_held_1h = 0
        self.entry_features_4h = None
        
        # Parameter statis
        self.max_hold_1h = 16 * 4  # Maksimum hold (1H) mengikuti RL
        
        self.load_models()
        
    def load_models(self):
        logging.info(f"Memuat otak AI untuk {self.symbol}...")
        
        # 1. Load Scaler
        scaler_path = f"data/features/{self.coin}_scaler.pkl"
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler tidak ditemukan di {scaler_path}")
        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)
            
        # 2. Load Entry Model (XGBoost)
        xgb_path = "models/COMBINED_entry_model.json"
        if not os.path.exists(xgb_path):
            raise FileNotFoundError(f"Model XGBoost tidak ditemukan di {xgb_path}")
        self.xgb_model = xgb.XGBClassifier()
        self.xgb_model.load_model(xgb_path)
        
        # 3. Load RL Agent Model (PPO)
        rl_path = f"models/rl/{self.coin}_ppo_exit.zip"
        if not os.path.exists(rl_path):
            raise FileNotFoundError(f"Model RL Exit tidak ditemukan di {rl_path}")
        self.rl_model = PPO.load(rl_path)
        
        logging.info("✅ Semua model (Scaler, XGBoost, PPO) berhasil dimuat.")

    def _fetch_binance_ohlcv(self, timeframe, limit=300):
        data = self.exchange.fetch_ohlcv(self.symbol, timeframe=timeframe, limit=limit)
        df = pd.DataFrame(data, columns=['open_time', 'open', 'high', 'low', 'close', 'volume'])
        df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
        return df

    def fetch_live_data(self):
        """Menarik data terkini dari Binance dan menghitung 19 Fitur Machine Learning."""
        try:
            # 1. Fetch data
            df_1d = self._fetch_binance_ohlcv('1d', limit=200)
            df_4h = self._fetch_binance_ohlcv('4h', limit=200)
            df_1h = self._fetch_binance_ohlcv('1h', limit=200)
            
            # 2. Macro Gatekeeper (1D)
            df_1d['ema_50'] = calculate_ema(df_1d, 50)
            adx_1d = calculate_adx(df_1d, 14)
            df_1d['adx'] = adx_1d['adx']
            
            is_bullish = (df_1d['close'] > df_1d['ema_50']) & (df_1d['adx'] > 20)
            df_1d['is_macro_bullish'] = is_bullish.astype(int)
            df_1d['is_macro_bullish'] = df_1d['is_macro_bullish'].shift(1) # Prevent lookahead
            df_macro = df_1d[['open_time', 'is_macro_bullish']].dropna()
            
            # 3. Hitung 4H Features
            df_4h = pd.merge_asof(df_4h, df_macro, on="open_time", direction="backward")
            df_4h['is_macro_bullish'] = df_4h['is_macro_bullish'].fillna(0)
            
            df_4h['returns'] = df_4h['close'].pct_change()
            df_4h['range_pct'] = (df_4h['high'] - df_4h['low']) / df_4h['open'] * 100
            df_4h['body_pct'] = (df_4h['close'] - df_4h['open']) / df_4h['open'] * 100
            df_4h = calculate_all_indicators(df_4h)
            
            # Ambil candle 4H terakhir yang sudah DITUTUP (-2. Indeks -1 masih berjalan)
            last_closed_4h = df_4h.iloc[-2].copy()
            
            # Ekstrak 19 fitur
            features_dict = {feat: [last_closed_4h[feat]] for feat in SELECTED_FEATURES}
            df_features = pd.DataFrame(features_dict)
            
            # Scaling fitur
            scale_cols = [f for f in SELECTED_FEATURES if f not in BINARY_FEATURES]
            df_features[scale_cols] = self.scaler.transform(df_features[scale_cols])
            
            # 4. Info 1H untuk RL Agent (hanya butuh close dan ATR terkini)
            last_closed_1h = df_1h.iloc[-2]
            df_1h['atr_14'] = calculate_atr(df_1h, 14)
            current_atr = df_1h.iloc[-2]['atr_14']
            current_close = last_closed_1h['close']
            
            return df_features.values[0], current_close, current_atr
            
        except Exception as e:
            logging.error(f"Gagal menarik data API: {e}")
            return None, None, None

    def check_entry_signal(self, features_4h):
        """Mengevaluasi kondisi 4H saat ini dengan model XGBoost."""
        # Fitur perlu dibentuk ke matrix 2D untuk XGBoost
        feat_matrix = np.array([features_4h])
        # Prediksi probabilitas (kelas 1 = BUY)
        prob_buy = self.xgb_model.predict_proba(feat_matrix)[0][1]
        
        logging.info(f"Probabilitas BUY XGBoost: {prob_buy * 100:.1f}%")
        
        # Threshold (bisa disesuaikan)
        return prob_buy >= 0.50

    def check_exit_signal(self, current_close, current_atr):
        """Mengevaluasi kondisi menahan koin saat ini dengan model RL PPO (1H)."""
        # Hitung Unrealized PnL
        unrealized_pnl = ((current_close - self.entry_price) / self.entry_price) * 100
        if unrealized_pnl > self.max_unrealized_pnl:
            self.max_unrealized_pnl = unrealized_pnl
            
        candles_held_norm = self.candles_held_1h / self.max_hold_1h
        
        # Menyusun state (observation array) sesuai bentuk RL Env
        # State: [19 Fitur 4H Statis] + [Unrealized PnL] + [Candles Held Norm] + [Max PnL Reached]
        obs = np.append(
            self.entry_features_4h, 
            [unrealized_pnl, candles_held_norm, self.max_unrealized_pnl]
        ).astype(np.float32)
        
        # Prediksi RL Agent
        action, _ = self.rl_model.predict(obs, deterministic=True)
        return action == 1, unrealized_pnl # Jika action == 1 berarti SELL

    def execute_buy(self, current_price, features_4h):
        amount = self.trade_usdt / current_price
        logging.info(f"🟢 [EKSEKUSI BUY] {amount:.4f} {self.coin} di harga ${current_price:,.2f}")
        
        self.in_position = True
        self.entry_price = current_price
        self.amount_held = amount
        self.max_unrealized_pnl = 0.0
        self.candles_held_1h = 0
        self.entry_features_4h = features_4h # Simpan fitur masuk untuk dibaca RL Exit nanti

    def execute_sell(self, current_price, reason="RL Action"):
        pnl_pct = ((current_price - self.entry_price) / self.entry_price) * 100
        pnl_usdt = (current_price - self.entry_price) * self.amount_held
        
        logging.info(f"🔴 [EKSEKUSI SELL] ({reason}) {self.amount_held:.4f} {self.coin} di harga ${current_price:,.2f}")
        logging.info(f"💰 Trade Selesai! PnL: {pnl_pct:+.2f}% ({pnl_usdt:+.2f} USDT)")
        
        self.in_position = False
        self.entry_price = 0.0
        self.amount_held = 0.0
        self.entry_features_4h = None

    def run_single_step(self):
        """Menjalankan satu siklus pengecekan (bukan infinite loop)."""
        try:
            # 1. Fetch live data
            features_4h, current_close, current_atr = self.fetch_live_data()
            
            if features_4h is None:
                return
            
            # 2. State Machine Trading
            if not self.in_position:
                # Tanya XGBoost (4H)
                logging.info(f"[{self.symbol}] Mencari Setup BUY (4H). Harga penutupan: ${current_close:,.2f}")
                signal = self.check_entry_signal(features_4h)
                
                if signal:
                    self.execute_buy(current_close, features_4h)
            else:
                self.candles_held_1h += 1
                
                # Hard Stop Loss Filter (Pelindung berlapis jika RL gagal cutloss cepat)
                sl_price = self.entry_price - (1.5 * current_atr)
                if current_close <= sl_price:
                    self.execute_sell(current_close, reason="Hard Stop Loss Hit")
                elif self.candles_held_1h >= self.max_hold_1h:
                    self.execute_sell(current_close, reason="Timeout Max Hold")
                else:
                    # Tanya RL Agent (1H)
                    sell_signal, current_pnl = self.check_exit_signal(current_close, current_atr)
                    logging.info(f"[{self.symbol}] HOLDING | Jam ke-{self.candles_held_1h} | PnL: {current_pnl:+.2f}% | Max PnL Sblmny: {self.max_unrealized_pnl:+.2f}%")
                    
                    if sell_signal:
                        self.execute_sell(current_close, reason="RL Agent Decision")
            
        except Exception as e:
            logging.error(f"Terjadi kesalahan di siklus {self.symbol}: {e}")

if __name__ == "__main__":
    COINS = ["BTC", "BNB", "SOL", "XRP", "ETH"]
    TRADE_USDT = 100.0
    
    logging.info(f"🚀 Memulai Live Trading Engine untuk {len(COINS)} Koin: {', '.join(COINS)}...")
    bots = []
    
    # Inisialisasi bot untuk masing-masing koin
    for coin in COINS:
        try:
            bot = LiveTrader(coin=coin, trade_usdt=TRADE_USDT, paper_trading=True)
            bots.append(bot)
        except Exception as e:
            logging.error(f"Gagal memuat AI untuk {coin}: {e}")
            
    if not bots:
        logging.error("Tidak ada satupun bot yang berhasil dimuat. Berhenti.")
        exit()
        
    # Infinite Loop (Round-Robin Multi-Coin)
    while True:
        logging.info("=" * 60)
        logging.info(f"Mulai Siklus Pemindaian Pukul: {datetime.now().strftime('%H:%M:%S')}")
        logging.info("=" * 60)
        
        for bot in bots:
            bot.run_single_step()
            time.sleep(2) # Jeda antar-koin agar tidak kena Rate Limit Binance
            
        logging.info("\nSiklus selesai. Tidur selama 60 menit menunggu penutupan candle 1 jam berikutnya...\n")
        time.sleep(3600)
