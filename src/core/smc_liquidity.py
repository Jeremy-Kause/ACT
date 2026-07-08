import pandas as pd
import numpy as np

def calculate_smc_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Menghitung fitur Smart Money Concepts (SMC):
    1. Liquidity Sweeps (Stop Hunts)
    2. Fair Value Gaps (FVG)
    """
    df_smc = pd.DataFrame(index=df.index)
    
    # 1. Liquidity Sweeps (Deteksi Jarum/Wick yang menyapu level penting)
    # Rolling min/max 20 periode (sebelum candle saat ini)
    rolling_low = df['low'].shift(1).rolling(20).min()
    rolling_high = df['high'].shift(1).rolling(20).max()
    
    # Sweep Low: Harga turun melewati support 20 periode, tapi ditarik naik (close di atas open)
    # Ini indikasi institusi menjemput likuiditas (stop loss) retail di bawah support lalu memborong beli.
    df_smc['sweep_low'] = ((df['low'] < rolling_low) & (df['close'] > rolling_low) & (df['close'] > df['open'])).astype(int)
    
    # Sweep High: Harga naik menembus resistance 20 periode, tapi dibanting turun (close di bawah open)
    df_smc['sweep_high'] = ((df['high'] > rolling_high) & (df['close'] < rolling_high) & (df['close'] < df['open'])).astype(int)
    
    # 2. Fair Value Gaps (FVG)
    # Bullish FVG: Gap kosong antara High(i-2) dan Low(i)
    # Menandakan lonjakan pesanan beli (buy orders) yang agresif.
    df_smc['bullish_fvg'] = (df['low'] > df['high'].shift(2)).astype(int)
    
    # Bearish FVG: Gap kosong antara Low(i-2) dan High(i)
    # Menandakan lonjakan pesanan jual (sell orders) yang agresif.
    df_smc['bearish_fvg'] = (df['high'] < df['low'].shift(2)).astype(int)
    
    # 3. Premium / Discount Zone (Diskon vs Mahal)
    # 0 = Sangat murah (Discount), 1 = Sangat mahal (Premium)
    recent_range_high = df['high'].rolling(50).max()
    recent_range_low = df['low'].rolling(50).min()
    range_dist = recent_range_high - recent_range_low
    # Hindari division by zero
    range_dist = range_dist.replace(0, np.nan)
    
    df_smc['discount_premium'] = ((df['close'] - recent_range_low) / range_dist).fillna(0.5)

    return df_smc
