"""
================================================================================
CRYPTO AI — REINFORCEMENT LEARNING EXIT AGENT (Phase 2)
================================================================================
Modul  : rl_exit.py
Tujuan : Melatih agen Reinforcement Learning (PPO) untuk Manajemen Exit Dinamis.
         Agen belajar secara iteratif kapan harus HOLD dan kapan harus SELL
         menggunakan sistem Reward & Punishment di dalam simulasi Trading Gym.

Arsitektur RL:
- Environment : CryptoExitEnv (Custom Gymnasium Env)
- State (Obs) : 16 Fitur Teknikal + Unrealized PnL + Normalized Candles Held
- Action      : 0 = HOLD, 1 = SELL
- Reward      : % Return trade saat SELL/Timeout/SL (-0.01 penalty per HOLD)

Usage:
    python rl_exit.py --coin BTC --timesteps 100000
    python rl_exit.py --combined --timesteps 500000
================================================================================
"""

import argparse
import io
import json
import os
import sys
import warnings
from pathlib import Path

# Fix Windows console encoding
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True
    )
    sys.stderr = io.TextIOWrapper(
        sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True
    )

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv

# Import modul proyek
from src.core.features import FEATURES_DIR, load_features
from src.core.labeling import LABELED_DIR
from src.core.get_data import load_coin_data
from src.core.indicators import calculate_atr

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ============================================================================
# KONFIGURASI
# ============================================================================

from src.core.labeling import MAX_HOLD, SL_MULT

COINS      = ["BTC", "BNB", "SOL", "XRP", "ETH"]
INTERVAL   = "4h"
MODEL_DIR  = Path("models/rl")
LOG_DIR    = Path("reports/rl_tensorboard")
REPORT_DIR = Path("reports/ml/training_exit")

MAX_HOLD_4H = MAX_HOLD
MAX_HOLD_1H = MAX_HOLD_4H * 4  # (Misal 20 * 4 = 80 jam)


# ============================================================================
# DATA PREPARATION
# ============================================================================

def load_rl_data(coin: str, split: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load fitur 4H dan harga raw 1H untuk Micro Sniper."""
    # 1. Load Features 4H
    X_4h, _ = load_features(coin, split)
    
    # 2. Load Meta 4H
    meta_path = FEATURES_DIR / f"{coin.upper()}_meta_{split}.parquet"
    meta_4h = pd.read_parquet(meta_path)
    
    # 3. Load 1H Raw Prices
    df_1h = load_coin_data(coin, "1h")
    df_1h = df_1h.sort_values("open_time").reset_index(drop=True)
    df_1h["atr_14"] = calculate_atr(df_1h, 14)
    
    return X_4h, meta_4h, df_1h


# ============================================================================
# CUSTOM GYM ENVIRONMENT
# ============================================================================

class CryptoExitEnv(gym.Env):
    """
    Lingkungan simulasi Micro Sniper 1H.
    Agen masuk berdasarkan setup 4H, lalu memantau dan keluar tiap 1H.
    """
    def __init__(self, X_4h: pd.DataFrame, meta_4h: pd.DataFrame, df_1h: pd.DataFrame, is_training: bool = True):
        super().__init__()
        self.df_features = X_4h.values
        self.meta_4h = meta_4h.reset_index(drop=True)
        self.df_1h = df_1h.reset_index(drop=True)
        self.is_training = is_training
        
        self.max_hold_1h = MAX_HOLD_1H
        self.sl_mult = SL_MULT
        
        # Mapping open_time -> index 1H dengan aman (termasuk nearest match)
        meta_times = pd.to_datetime(self.meta_4h['open_time']).astype('int64').values
        raw_times = pd.to_datetime(self.df_1h['open_time']).astype('int64').values
        
        time_to_idx_1h = {t: i for i, t in enumerate(raw_times)}
        self.meta_to_1h_idx = []
        
        for t in meta_times:
            if t in time_to_idx_1h:
                self.meta_to_1h_idx.append(time_to_idx_1h[t])
            else:
                diffs = np.abs(raw_times - t)
                self.meta_to_1h_idx.append(int(np.argmin(diffs)))
        
        # Cari titik entry 4H yang label=1 dan punya cukup data 1H di masa depan
        valid_indices = []
        for i in range(len(self.meta_4h)):
            if self.meta_4h.loc[i, 'label'] == 1:
                idx_1h = self.meta_to_1h_idx[i]
                if idx_1h < len(self.df_1h) - self.max_hold_1h:
                    valid_indices.append(i)
                        
        if len(valid_indices) == 0:
            # Fallback jika tidak ada label 1
            for i in range(len(self.meta_4h)):
                idx_1h = self.meta_to_1h_idx[i]
                if idx_1h < len(self.df_1h) - self.max_hold_1h:
                    valid_indices.append(i)
                        
        self.valid_entry_indices_4h = valid_indices
        self.eval_idx = 0

        # Action: 0 = HOLD, 1 = SELL
        self.action_space = spaces.Discrete(2)
        
        # Observation: Fitur 4H + Unrealized PnL + Time Held + Max PnL Reached
        self.n_features = self.df_features.shape[1]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=(self.n_features + 3,), dtype=np.float32
        )

        # State Variables
        self.entry_idx_4h = 0
        self.entry_idx_1h = 0
        self.current_idx_1h = 0
        self.entry_price = 0.0
        self.entry_atr = 0.0
        self.max_unrealized_pnl = 0.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        if self.is_training:
            self.entry_idx_4h = self.np_random.choice(self.valid_entry_indices_4h)
        else:
            self.entry_idx_4h = self.valid_entry_indices_4h[self.eval_idx]
            self.eval_idx = (self.eval_idx + 1) % len(self.valid_entry_indices_4h)
            
        self.entry_idx_1h = self.meta_to_1h_idx[self.entry_idx_4h]
        self.current_idx_1h = self.entry_idx_1h
        
        self.entry_price = self.df_1h.loc[self.entry_idx_1h, 'close']
        self.entry_atr = self.df_1h.loc[self.entry_idx_1h, 'atr_14']
        self.max_unrealized_pnl = 0.0
        
        return self._get_obs(), {}

    def _get_obs(self):
        feats = self.df_features[self.entry_idx_4h]  # Fitur statis 4H saat entry
        candles_held_norm = (self.current_idx_1h - self.entry_idx_1h) / self.max_hold_1h
        current_close = self.df_1h.loc[self.current_idx_1h, 'close']
        
        unrealized_pnl = ((current_close - self.entry_price) / self.entry_price) * 100
        if unrealized_pnl > self.max_unrealized_pnl:
            self.max_unrealized_pnl = unrealized_pnl
            
        obs = np.append(feats, [unrealized_pnl, candles_held_norm, self.max_unrealized_pnl])
        return obs.astype(np.float32)

    def step(self, action):
        self.current_idx_1h += 1
        
        candles_held = self.current_idx_1h - self.entry_idx_1h
        current_close = self.df_1h.loc[self.current_idx_1h, 'close']
        current_low = self.df_1h.loc[self.current_idx_1h, 'low']
        
        # Hard Stop Loss Check (Pelindung mutlak)
        sl_price = self.entry_price - (self.sl_mult * self.entry_atr)
        hit_sl = current_low <= sl_price
        
        done = False
        reward = 0.0
        
        if action == 1 or hit_sl or candles_held >= self.max_hold_1h:
            done = True
            
            if hit_sl:
                actual_exit_price = min(current_close, sl_price) 
            else:
                actual_exit_price = current_close
                
            trade_return_pct = ((actual_exit_price - self.entry_price) / self.entry_price) * 100
            
            reward = trade_return_pct
            
            # 🚨 REWARD SYSTEM EVALUASI 2: PENALTI TRAILING STOP
            # Jika agen pernah floating profit tinggi tapi ngebiarin sampai loss
            if self.max_unrealized_pnl > 1.0 and trade_return_pct < 0:
                reward -= 5.0  # Hukuman super berat karena serakah
                
            if hit_sl:
                reward -= 0.5  # Hukuman kena SL statis
        else:
            # Action: HOLD
            # Hukuman waktu decay per jam
            reward = -0.005

        info = {
            "return_pct": trade_return_pct if done else 0.0,
            "candles_held": candles_held,
            "hit_sl": hit_sl,
            "action_taken": "SELL" if action == 1 else "HOLD",
            "max_pnl": self.max_unrealized_pnl
        }
        
        return self._get_obs(), reward, done, False, info


# ============================================================================
# EVALUASI & CALLBACKS
# ============================================================================

class EvaluateAgentCallback(BaseCallback):
    """Callback untuk mencatat metrik kustom (Average PnL) ke Tensorboard."""
    def __init__(self, eval_env, verbose=0):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.best_mean_reward = -np.inf

    def _on_step(self) -> bool:
        if self.n_calls % 10000 == 0:
            returns = []
            obs, _ = self.eval_env.reset()
            for _ in range(500): # Simulasi 500 trade
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, done, _, info = self.eval_env.step(action)
                if done:
                    returns.append(info['return_pct'])
                    obs, _ = self.eval_env.reset()
            
            mean_return = np.mean(returns) if returns else 0
            self.logger.record("eval/mean_trade_return_pct", mean_return)
            
            if mean_return > self.best_mean_reward:
                self.best_mean_reward = mean_return
                if self.verbose > 0:
                    print(f"[{self.n_calls} steps] New best mean return: {mean_return:.2f}%")
                    
        return True

def evaluate_rl_vs_baseline(model, val_env, n_trades=1000):
    """Bandingkan performa agen RL dengan Static Baseline."""
    rl_returns = []
    static_returns = []
    
    obs, _ = val_env.reset()
    for _ in range(n_trades):
        # 1. RL Agent Trade
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, _, info = val_env.step(action)
            if done:
                rl_returns.append(info['return_pct'])
                
                # 2. Static Baseline Trade (Simulasi)
                entry_idx_1h = val_env.unwrapped.entry_idx_1h
                entry_price = val_env.unwrapped.entry_price
                entry_atr = val_env.unwrapped.entry_atr
                
                tp_price = entry_price + (2.0 * entry_atr)
                sl_price = entry_price - (1.5 * entry_atr)
                
                static_ret = 0.0
                df_p = val_env.unwrapped.df_1h
                for i in range(1, MAX_HOLD_1H + 1):
                    fut_idx = entry_idx_1h + i
                    if fut_idx >= len(df_p):
                        break
                    
                    fut_high = df_p.loc[fut_idx, 'high']
                    fut_low = df_p.loc[fut_idx, 'low']
                    fut_close = df_p.loc[fut_idx, 'close']
                    
                    if fut_high >= tp_price:
                        static_ret = ((tp_price - entry_price) / entry_price) * 100
                        break
                    elif fut_low <= sl_price:
                        actual_sl = min(fut_close, sl_price)
                        static_ret = ((actual_sl - entry_price) / entry_price) * 100
                        break
                    
                    if i == MAX_HOLD_1H:
                        static_ret = ((fut_close - entry_price) / entry_price) * 100
                        
                static_returns.append(static_ret)
                obs, _ = val_env.reset()
                break
                
    rl_mean = np.mean(rl_returns)
    static_mean = np.mean(static_returns)
    rl_winrate = sum(r > 0 for r in rl_returns) / len(rl_returns) * 100
    static_winrate = sum(r > 0 for r in static_returns) / len(static_returns) * 100
    
    print("\n  🏆 Hasil Evaluasi: RL Agent vs Static Triple Barrier")
    print(f"     RL Agent Mean PnL  : {rl_mean:>6.2f}% | Winrate: {rl_winrate:.1f}%")
    print(f"     Static Mean PnL    : {static_mean:>6.2f}% | Winrate: {static_winrate:.1f}%")
    print(f"     Alpha (RL - Static): {rl_mean - static_mean:>6.2f}%\n")


# ============================================================================
# PIPELINE PELATIHAN RL
# ============================================================================

def train_rl_agent(coin: str, timesteps: int):
    print(f"\n{'='*60}")
    print(f"▶ Training RL Exit Agent (PPO) for {coin}")
    print(f"{'='*60}")
    
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Load Data
    print("  📦 Loading Environment Data...")
    try:
        X_train, meta_train, p_train = load_rl_data(coin, "train")
        X_val, meta_val, p_val       = load_rl_data(coin, "val")
    except Exception as e:
        print(f"  ✗ Gagal meload data: {e}")
        return

    # 2. Setup Gym Environments
    train_env = CryptoExitEnv(X_train, meta_train, p_train, is_training=True)
    val_env = CryptoExitEnv(X_val, meta_val, p_val, is_training=False)
    
    # Vectorize env for PPO
    vec_train_env = DummyVecEnv([lambda: train_env])
    
    # 3. Setup Model PPO
    # Policy MlpPolicy artinya Neural Network multilayer perceptron
    model = PPO(
        "MlpPolicy", 
        vec_train_env, 
        learning_rate=0.0003,
        n_steps=2048,
        batch_size=64,
        gamma=0.99, # Discount factor
        ent_coef=0.01, # Mendorong agen untuk berani eksplorasi di awal
        tensorboard_log=str(LOG_DIR),
        verbose=0
    )
    
    # 4. Train Model
    print(f"  🤖 Memulai simulasi PPO ({timesteps:,} timesteps)...")
    callback = EvaluateAgentCallback(val_env, verbose=1)
    
    model.learn(total_timesteps=timesteps, callback=callback, tb_log_name=f"ppo_{coin}")
    
    # 5. Save Model
    model_path = MODEL_DIR / f"{coin}_ppo_exit.zip"
    model.save(str(model_path))
    print(f"  ✅ RL Agent tersimpan di {model_path}")
    
    # 6. Final Evaluation
    evaluate_rl_vs_baseline(model, val_env, n_trades=500)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crypto AI — RL Exit Agent")
    parser.add_argument("--coin", type=str, default="BTC", help="Proses koin tertentu.")
    parser.add_argument("--timesteps", type=int, default=100000, help="Jumlah langkah simulasi RL.")
    args = parser.parse_args()

    train_rl_agent(args.coin.upper(), args.timesteps)
    
    print("✅ Proses Training RL selesai!")
