import time
import requests
import numpy as np
import pandas as pd
import streamlit as st

BASE = "https://api.gateio.ws/api/v4"
QUOTE = "USDT"
TIMEOUT = 15
EXCLUDE_BASES = {
    "USDT", "USDC", "BUSD", "TUSD", "FDUSD", "DAI", "USDE", "USDD",
    "USTC", "EURT", "PAXG", "XAUT"
}

st.set_page_config(page_title="Signal Crypto AI V5.2", page_icon="📊", layout="wide")
st.title("📊 Signal Crypto AI V5.2 – Bullish & Dump Risk Scanner")
st.caption("Gate.io • Bullish Scanner + High Dump Risk Scanner • 4H utama, konfirmasi 1H dan 15M")
st.warning("TP/SL dan skor risiko adalah estimasi teknikal berbasis candle/ATR, bukan kepastian atau instruksi transaksi. Tidak menghitung biaya, slippage, funding, leverage, maupun risiko likuidasi.")

@st.cache_data(ttl=60)
def get_pairs():
    r = requests.get(f"{BASE}/spot/currency_pairs", timeout=TIMEOUT)
    r.raise_for_status()
    data = r.json()
    pairs = []
    for x in data:
        name = x.get("id", "")
        if not name.endswith("_USDT") or x.get("trade_status") != "tradable":
            continue
        base = name[:-5].upper()
        if base in EXCLUDE_BASES or any(tag in base for tag in ("3L", "3S", "5L", "5S")):
            continue
        # Filter common fiat/stablecoin and tokenized-asset symbols
        if base.endswith(("USD", "EUR", "GBP")) or base.startswith(("WB", "ST")) and base in {"WBTC"}:
            continue
        pairs.append(name)
    return sorted(set(pairs))

@st.cache_data(ttl=45)
def get_ticker_volumes():
    """Volume quote 24 jam dalam USDT untuk pemeringkatan likuiditas."""
    try:
        r = requests.get(f"{BASE}/spot/tickers", timeout=TIMEOUT)
        r.raise_for_status()
        data = r.json()
        return {
            item.get("currency_pair"): float(item.get("quote_volume", 0) or 0)
            for item in data if item.get("currency_pair")
        }
    except Exception:
        # Scanner tetap berjalan jika endpoint ticker sementara gagal.
        return {}

@st.cache_data(ttl=45)
def candles(pair, interval, limit=220):
    """Ambil candle Gate.io dan normalkan respons 6/7 kolom."""
    r = requests.get(
        f"{BASE}/spot/candlesticks",
        params={
            "currency_pair": pair,
            "interval": interval,
            "limit": limit,
        },
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    raw = r.json()

    if not isinstance(raw, list) or not raw:
        raise ValueError("Respons candle Gate.io kosong atau tidak valid")

    # Gate.io mengirim [timestamp, quote_volume, close, high, low, open,
    # base_volume]. Untuk indikator, enam kolom pertama sudah cukup.
    rows = []
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) >= 6:
            rows.append(item[:6])

    if not rows:
        raise ValueError("Format candle Gate.io tidak dikenali")

    df = pd.DataFrame(
        rows,
        columns=["ts", "volume", "close", "high", "low", "open"],
    )

    for col in ["ts", "volume", "close", "high", "low", "open"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["ts"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    df = (
        df.dropna(subset=["ts", "volume", "close", "high", "low", "open"])
        .sort_values("ts")
        .drop_duplicates(subset=["ts"])
        .reset_index(drop=True)
    )

    # Gate.io timestamp candle adalah waktu pembukaan candle. Buang candle
    # terakhir jika intervalnya belum selesai agar sinyal tidak berubah-ubah.
    interval_seconds = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800,
                        "1h": 3600, "4h": 14400, "1d": 86400}.get(interval)
    if interval_seconds is None:
        raise ValueError(f"Interval tidak didukung: {interval}")
    now = pd.Timestamp.now(tz="UTC")
    df = df[df["ts"] + pd.to_timedelta(interval_seconds, unit="s") <= now]

    if len(df) < 205:
        raise ValueError(f"Candle tertutup valid tidak cukup: {len(df)} dari minimal 205")

    return df

def indicators(df):
    d = df.copy()
    c, h, l = d.close, d.high, d.low
    d["ema9"] = c.ewm(span=9, adjust=False).mean()
    d["ema21"] = c.ewm(span=21, adjust=False).mean()
    d["ema200"] = c.ewm(span=200, adjust=False).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["rsi"] = 100 - (100 / (1 + rs))
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    d["macd"] = ema12 - ema26
    d["macd_signal"] = d.macd.ewm(span=9, adjust=False).mean()
    tr = pd.concat([(h-l), (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()
    up = h.diff()
    down = -l.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0), index=d.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0), index=d.index)
    atr = tr.ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    d["adx"] = dx.ewm(alpha=1/14, adjust=False).mean()
    d["plus_di"], d["minus_di"] = plus_di, minus_di
    d["vol_ma20"] = d.volume.rolling(20).mean()
    d["rel_volume"] = d.volume / d.vol_ma20.replace(0, np.nan)
    d["vol_std20"] = d.volume.rolling(20).std()
    d["vol_zscore"] = (d.volume - d.vol_ma20) / d.vol_std20.replace(0, np.nan)
    d["body_pct"] = (d.close - d.open) / (d.high - d.low).replace(0, np.nan)
    return d

def candle_pattern(d):
    x = d.iloc[-1]
    body = abs(x.close - x.open)
    rng = max(x.high - x.low, 1e-12)
    lower = min(x.open, x.close) - x.low
    upper = x.high - max(x.open, x.close)
    # Prioritaskan engulfing agar tidak tertutup klasifikasi wick candle.
    if len(d) >= 2:
        p = d.iloc[-2]
        prev_body = abs(p.close - p.open)
        if (x.close > x.open and p.close < p.open
                and x.close >= p.open and x.open <= p.close
                and body >= prev_body * 0.9):
            return "Bullish engulfing"
        if (x.close < x.open and p.close > p.open
                and x.close <= p.open and x.open >= p.close
                and body >= prev_body * 0.9):
            return "Bearish engulfing"
    if body / rng < 0.08:
        return "Doji / indecision"
    if lower > body * 2 and upper < body * 1.2 and x.close > x.open:
        return "Hammer bullish"
    if upper > body * 2 and lower < body * 1.2 and x.close < x.open:
        return "Shooting star"
    return "Netral"

def score_tf(d):
    x = d.iloc[-1]
    score = 0
    score += 2 if x.close > x.ema21 else -2
    score += 2 if x.ema9 > x.ema21 else -2
    score += 1 if x.close > x.ema200 else -1
    score += 1 if x.macd > x.macd_signal else -1
    score += 1 if x.plus_di > x.minus_di else -1
    if x.adx >= 25:
        score += 1 if x.plus_di > x.minus_di else -1
    if x.volume > x.vol_ma20 * 1.2:
        score += 1 if x.close > x.open else -1
    return int(score)


def bearish_divergence(d, lookback=30):
    """Simple swing-high comparison; heuristic only, not a full pivot algorithm."""
    if len(d) < lookback + 5:
        return False
    recent = d.tail(lookback).reset_index(drop=True)
    mid = len(recent) // 2
    first, second = recent.iloc[:mid], recent.iloc[mid:]
    p1_idx, p2_idx = first.high.idxmax(), second.high.idxmax()
    p1, p2 = first.loc[p1_idx], second.loc[p2_idx]
    return bool(p2.high > p1.high and pd.notna(p1.rsi) and pd.notna(p2.rsi) and p2.rsi < p1.rsi - 2)


def dump_risk(frames):
    """Risk score 0-100 for a bullish setup; each component is explainable."""
    d4, d1, d15 = frames["4h"], frames["1h"], frames["15m"]
    a, b, c = d4.iloc[-1], d1.iloc[-1], d15.iloc[-1]
    score, reasons = 0, []

    def flag(condition, points, label):
        nonlocal score
        if bool(condition):
            score += points
            reasons.append(label)

    flag(a.rsi >= 70, 18, "RSI 4H overbought")
    flag(b.rsi >= 75, 15, "RSI 1H sangat tinggi")
    flag(c.rsi >= 78, 8, "RSI 15M sangat tinggi")

    # Momentum fading: MACD histogram contracts over consecutive candles.
    hist4 = d4.macd - d4.macd_signal
    hist1 = d1.macd - d1.macd_signal
    flag(len(hist4) >= 4 and hist4.iloc[-1] > 0 and hist4.iloc[-1] < hist4.iloc[-3], 12,
         "Histogram MACD 4H menyusut")
    flag(len(hist1) >= 4 and hist1.iloc[-1] > 0 and hist1.iloc[-1] < hist1.iloc[-3], 8,
         "Histogram MACD 1H menyusut")

    # Price extension from EMA21 relative to ATR.
    if pd.notna(a.atr) and a.atr > 0:
        extension = (a.close - a.ema21) / a.atr
        flag(extension >= 2.5, 12, "Harga terlalu jauh di atas EMA21 4H")
        flag(extension >= 3.5, 6, "Ekstensi harga sangat tinggi")

    flag(pd.notna(a.adx) and len(d4) >= 4 and a.adx < d4.adx.iloc[-3] - 3,
         7, "ADX 4H melemah")
    flag(a.volume > a.vol_ma20 * 1.5 and a.close < a.open,
         12, "Volume jual meningkat pada candle 4H")
    flag(candle_pattern(d4) in ("Shooting star", "Bearish engulfing"),
         10, "Pola candle bearish 4H")
    flag(bearish_divergence(d4), 15, "Indikasi bearish divergence RSI 4H")

    score = int(np.clip(score, 0, 100))
    level = ("SANGAT TINGGI" if score >= 71 else
             "TINGGI" if score >= 51 else
             "SEDANG" if score >= 31 else "RENDAH")
    return score, level, reasons


def bearish_pressure_score(frames):
    """Skor tekanan bearish/dump 0-100 dari struktur 4H dan konfirmasi 1H/15M."""
    d4, d1, d15 = frames["4h"], frames["1h"], frames["15m"]
    a, b, c = d4.iloc[-1], d1.iloc[-1], d15.iloc[-1]
    score, reasons = 0, []
    def add(cond, pts, reason):
        nonlocal score
        if bool(cond):
            score += pts
            reasons.append(reason)
    add(a.close < a.ema21, 12, "Harga 4H di bawah EMA21")
    add(a.ema9 < a.ema21, 10, "EMA9 di bawah EMA21 pada 4H")
    add(a.close < a.ema200, 12, "Harga 4H di bawah EMA200")
    add(a.macd < a.macd_signal, 10, "MACD 4H bearish")
    add(a.plus_di < a.minus_di, 8, "DI- mengungguli DI+ pada 4H")
    add(b.close < b.ema21 and b.macd < b.macd_signal, 10, "Konfirmasi bearish 1H")
    add(c.close < c.ema21 and c.macd < c.macd_signal, 8, "Konfirmasi bearish 15M")
    add(a.volume > a.vol_ma20 * 1.5 and a.close < a.open, 12, "Volume jual 4H meningkat")
    add(pd.notna(a.rsi) and a.rsi < 45, 6, "RSI 4H di bawah 45")
    support = float(d4.low.tail(21).iloc[:-1].min()) if len(d4) > 2 else np.nan
    add(np.isfinite(support) and a.close < support, 12, "Harga menembus support 20 candle 4H")
    score = int(np.clip(score, 0, 100))
    level = "SANGAT TINGGI" if score >= 70 else "TINGGI" if score >= 50 else "SEDANG" if score >= 30 else "RENDAH"
    confirmed = (a.close < a.ema21 and a.macd < a.macd_signal and
                 b.close < b.ema21 and c.close < c.ema21 and score >= 60)
    return score, level, reasons, confirmed


def bullish_strength(frames, scores):
    """Skor kekuatan tren 0-100; komposit teknikal, bukan probabilitas."""
    d4, d1, d15 = frames["4h"], frames["1h"], frames["15m"]
    a, b, c = d4.iloc[-1], d1.iloc[-1], d15.iloc[-1]
    s4, s1, s15 = scores
    # Skor tren lintas timeframe dinormalisasi ke 0-100.
    trend = np.clip(((s4 * 2 + s1 + s15) + 36) / 72 * 100, 0, 100)
    quality = 0
    quality += 10 if a.close > a.ema200 else 0
    quality += 8 if a.ema9 > a.ema21 else 0
    quality += 7 if a.macd > a.macd_signal else 0
    quality += 5 if a.plus_di > a.minus_di else 0
    quality += 5 if 18 <= a.adx <= 45 else 0
    quality += 5 if a.volume >= a.vol_ma20 else 0
    quality += 5 if b.close > b.ema21 else 0
    quality += 5 if c.close > c.ema21 else 0
    return int(np.clip(trend * 0.55 + quality, 0, 100))


def exit_warning(frames):
    """Peringatan pelemahan posisi bullish yang dapat dijelaskan."""
    d4, d1 = frames["4h"], frames["1h"]
    a, b = d4.iloc[-1], d1.iloc[-1]
    flags = []
    h4 = d4.macd - d4.macd_signal
    h1 = d1.macd - d1.macd_signal
    if len(h4) >= 3 and h4.iloc[-1] < h4.iloc[-2] < h4.iloc[-3]:
        flags.append("MACD 4H turun 3 candle")
    if len(h1) >= 2 and h1.iloc[-1] < h1.iloc[-2]:
        flags.append("MACD 1H melemah")
    if a.close < a.ema9:
        flags.append("Harga 4H di bawah EMA9")
    if a.ema9 < a.ema21:
        flags.append("EMA9 4H di bawah EMA21")
    if b.plus_di < b.minus_di:
        flags.append("Tekanan jual 1H dominan")
    if candle_pattern(d4) in ("Shooting star", "Bearish engulfing"):
        flags.append("Pola candle bearish 4H")
    level = "TINGGI" if len(flags) >= 4 else "WASPADA" if len(flags) >= 2 else "RENDAH"
    return level, flags


def calculate_trade_levels(price, atr, direction="LONG", support=np.nan, resistance=np.nan):
    """ATR-based planning levels; estimates only, no order execution."""
    if not np.isfinite(price) or price <= 0:
        return (np.nan,) * 6
    atr = atr if np.isfinite(atr) and atr > 0 else price * 0.02
    entry_low, entry_high = price - atr * 0.25, price + atr * 0.10
    entry = (entry_low + entry_high) / 2
    risk = atr * 1.5
    if direction == "LONG":
        # Support terdekat hanya dipakai bila jaraknya masih wajar.
        if np.isfinite(support) and support < entry:
            candidate = support - atr * 0.20
            distance = entry - candidate
            if atr * 0.8 <= distance <= atr * 2.2:
                risk = distance
        sl = entry - risk
        return entry_low, entry_high, sl, entry + risk * 1.5, entry + risk * 2, entry + risk * 3
    if np.isfinite(resistance) and resistance > entry:
        candidate = resistance + atr * 0.20
        distance = candidate - entry
        if atr * 0.8 <= distance <= atr * 2.2:
            risk = distance
    sl = entry + risk
    return entry_low, entry_high, sl, entry - risk * 1.5, entry - risk * 2, entry - risk * 3



def smart_volume_status(d):
    """Klasifikasi volume relatif; volume tinggi tanpa arah harga bukan konfirmasi."""
    x = d.iloc[-1]
    rv = float(x.rel_volume) if pd.notna(x.rel_volume) else 0.0
    z = float(x.vol_zscore) if pd.notna(x.vol_zscore) else 0.0
    if rv >= 2.5 and z >= 2 and x.close > x.open:
        return "AKUMULASI / VOLUME BELI KUAT", rv
    if rv >= 2.5 and z >= 2 and x.close < x.open:
        return "DISTRIBUSI / VOLUME JUAL KUAT", rv
    if rv >= 1.5 and x.close > x.open:
        return "VOLUME BELI MENINGKAT", rv
    if rv >= 1.5 and x.close < x.open:
        return "VOLUME JUAL MENINGKAT", rv
    return "NORMAL", rv


def early_pump_warning(frames):
    """Deteksi awal momentum naik, bukan prediksi atau jaminan pump."""
    a, b, c = (frames[k].iloc[-1] for k in ("4h", "1h", "15m"))
    flags = []
    if b.close > b.ema9 > b.ema21:
        flags.append("Struktur EMA 1H bullish")
    if c.close > c.ema9 and c.macd > c.macd_signal:
        flags.append("Momentum 15M menguat")
    if a.close > a.ema21 and a.macd > a.macd_signal:
        flags.append("Arah 4H mendukung bullish")
    if pd.notna(b.rel_volume) and b.rel_volume >= 1.5 and b.close > b.open:
        flags.append("Volume beli 1H meningkat")
    if pd.notna(c.rel_volume) and c.rel_volume >= 1.8 and c.close > c.open:
        flags.append("Lonjakan volume beli 15M")
    return len(flags), flags



def precision_confirmation(frames, scores, direction):
    """Skor keselarasan lintas TF 0-100; bukan probabilitas keberhasilan."""
    weights = {"4h": 0.50, "1h": 0.30, "15m": 0.20}
    aligned = 0.0
    for tf, score in zip(("4h", "1h", "15m"), scores):
        if (direction == "BULLISH" and score > 0) or (direction == "BEARISH" and score < 0):
            aligned += weights[tf] * 100

    d4 = frames["4h"].iloc[-1]
    quality = 0
    if pd.notna(d4.adx):
        quality += 10 if d4.adx >= 25 else 5 if d4.adx >= 18 else 0
    if pd.notna(d4.rel_volume):
        quality += 10 if d4.rel_volume >= 1.5 else 5 if d4.rel_volume >= 1.0 else 0
    if direction == "BULLISH" and d4.close > d4.ema200:
        quality += 5
    if direction == "BEARISH" and d4.close < d4.ema200:
        quality += 5
    return int(np.clip(aligned * 0.75 + quality, 0, 100))


def reversal_detection(frames):
    """Peringatan perubahan momentum; bukan prediksi pembalikan harga."""
    d4, d1, d15 = frames["4h"], frames["1h"], frames["15m"]
    a, b, c = d4.iloc[-1], d1.iloc[-1], d15.iloc[-1]
    flags = []
    if len(d4) >= 3:
        h4 = d4.macd - d4.macd_signal
        if h4.iloc[-1] < 0 < h4.iloc[-2]:
            flags.append("MACD 4H baru beralih negatif")
        elif h4.iloc[-1] > 0 > h4.iloc[-2]:
            flags.append("MACD 4H baru beralih positif")
    if b.ema9 < b.ema21 and c.ema9 < c.ema21:
        flags.append("EMA 1H dan 15M bearish")
    elif b.ema9 > b.ema21 and c.ema9 > c.ema21:
        flags.append("EMA 1H dan 15M bullish")
    if a.close < a.ema21 and b.close < b.ema21:
        flags.append("Harga di bawah EMA21 pada 4H dan 1H")
    elif a.close > a.ema21 and b.close > b.ema21:
        flags.append("Harga di atas EMA21 pada 4H dan 1H")
    return "; ".join(flags) if flags else "Belum ada perubahan struktur yang jelas"


def abnormal_volume_alert(frames):
    """Mendeteksi volume candle yang tidak biasa; tidak mengidentifikasi wallet/whale."""
    alerts = []
    for tf in ("4h", "1h", "15m"):
        x = frames[tf].iloc[-1]
        rv = float(x.rel_volume) if pd.notna(x.rel_volume) else 0.0
        z = float(x.vol_zscore) if pd.notna(x.vol_zscore) else 0.0
        if rv >= 3.0 and z >= 2.5:
            side = "beli" if x.close > x.open else "jual" if x.close < x.open else "netral"
            alerts.append(f"{tf.upper()}: volume abnormal ({rv:.1f}x MA20), candle {side}")
    return " | ".join(alerts) if alerts else "Tidak ada lonjakan volume ekstrem"

def analyze(pair):
    frames = {}
    for tf in ("4h", "1h", "15m"):
        frames[tf] = indicators(candles(pair, tf))
    d4, d1, d15 = frames["4h"], frames["1h"], frames["15m"]
    x = d4.iloc[-1]
    s4, s1, s15 = score_tf(d4), score_tf(d1), score_tf(d15)
    total = s4 * 2 + s1 + s15
    bullish = total >= 8 and s4 >= 3
    bearish = total <= -8 and s4 <= -3
    rsi = float(x.rsi)
    precision_bull = precision_confirmation(frames, (s4, s1, s15), "BULLISH")
    precision_bear = precision_confirmation(frames, (s4, s1, s15), "BEARISH")
    reversal_note = reversal_detection(frames)
    abnormal_volume = abnormal_volume_alert(frames)

    risk_score, risk_level, risk_reasons = dump_risk(frames)
    bear_score, bear_level, bear_reasons, bear_confirmed = bearish_pressure_score(frames)
    strength = bullish_strength(frames, (s4, s1, s15))
    pump_score, pump_reasons = early_pump_warning(frames)
    volume_status, rel_volume = smart_volume_status(d4)
    exit_level, exit_reasons = exit_warning(frames)
    quote_vol = get_ticker_volumes().get(pair, 0.0)
    if bullish and risk_score >= 51:
        signal, category = "WAIT", "Bullish tetapi risiko dump tinggi"
    elif bullish and risk_score >= 31:
        signal, category = "WAIT", "Bullish tetapi momentum melemah"
    elif bullish and rsi >= 70:
        signal, category = "WAIT", "Bullish tetapi overbought"
    elif bearish and rsi <= 30:
        signal, category = "WAIT", "Bearish tetapi oversold"
    elif bullish and 45 <= rsi < 70:
        signal, category = "BUY", "Bullish trend / pullback"
    elif bearish and 30 < rsi <= 60:
        signal, category = "SELL", "Bearish terkonfirmasi / tekanan dump"
    elif bullish:
        signal, category = "WAIT", "Bullish belum ideal"
    elif bearish:
        signal, category = "WAIT", "Bearish belum ideal"
    else:
        signal, category = "WAIT", "Belum ada konfirmasi"

    # Filter sinyal palsu: BUY/SELL hanya dipertahankan jika 1H dan 15M
    # searah dengan 4H, konfirmasi komposit cukup, dan ADX tidak terlalu lemah.
    if signal == "BUY":
        if s1 <= 0 or s15 <= 0 or precision_bull < 65:
            signal, category = "WAIT", "Bullish belum terkonfirmasi pada semua timeframe"
        elif pd.notna(x.adx) and x.adx < 15:
            signal, category = "WAIT", "Tren 4H terlalu lemah (ADX < 15)"
    elif signal == "SELL":
        if s1 >= 0 or s15 >= 0 or precision_bear < 65:
            signal, category = "WAIT", "Bearish belum terkonfirmasi pada semua timeframe"
        elif pd.notna(x.adx) and x.adx < 15:
            signal, category = "WAIT", "Tren 4H terlalu lemah (ADX < 15)"

    price = float(x.close)
    atr = float(x.atr) if pd.notna(x.atr) else price * 0.02
    # TP/SL are shown for all confirmed bullish structures, including WAIT/overbought.
    # A high dump-risk score is a warning, not a short-entry signal.
    support = float(d4.low.tail(20).iloc[:-1].min()) if len(d4) > 2 else np.nan
    resistance = float(d4.high.tail(20).iloc[:-1].max()) if len(d4) > 2 else np.nan
    if bullish:
        entry_low, entry_high, sl, tp1, tp2, tp3 = calculate_trade_levels(price, atr, "LONG", support=support)
    elif bearish:
        entry_low, entry_high, sl, tp1, tp2, tp3 = calculate_trade_levels(price, atr, "SHORT", resistance=resistance)
    else:
        entry_low = entry_high = sl = tp1 = tp2 = tp3 = np.nan

    pattern = candle_pattern(d4)
    early_warning = ("WASPADA DUMP" if bullish and risk_score >= 51 else
                     "Momentum melemah" if bullish and risk_score >= 31 else
                     "Belum ada peringatan utama" if bullish else "—")
    return {
        "Pair": pair.replace("_", "/"), "Sinyal": signal, "Kategori": category,
        "Skor": total, "Bullish Strength": strength, "Skor 4H": s4, "Skor 1H": s1, "Skor 15M": s15,
        "Volume 24J (USDT)": quote_vol,
        "Smart Volume 4H": volume_status,
        "Rel Volume 4H": rel_volume,
        "Early Pump Score": pump_score,
        "Early Pump Reasons": "; ".join(pump_reasons) if pump_reasons else "Belum ada konfirmasi awal",
        "Precision Bullish": precision_bull,
        "Precision Bearish": precision_bear,
        "Deteksi Reversal": reversal_note,
        "Abnormal Volume Alert": abnormal_volume,
        "Exit Warning": exit_level if bullish else ("Tekanan bearish" if bearish else "—"),
        "Alasan Exit": "; ".join(exit_reasons) if exit_reasons else "Belum ada pelemahan kuat",
        "Harga": price, "RSI 4H": rsi, "RSI 1H": float(d1.iloc[-1].rsi),
        "ADX 4H": float(x.adx), "Pola 4H": pattern,
        "Risiko Dump": risk_score if bullish else np.nan,
        "Dump Risk Score": bear_score, "Dump Risk Level": bear_level,
        "Dump Risk Confirmed": "YA" if bear_confirmed else "BELUM",
        "Alasan Dump Risk": "; ".join(bear_reasons) if bear_reasons else "Belum ada tekanan bearish kuat",
        "Level Risiko": risk_level if bullish else "—",
        "Peringatan Dini": early_warning,
        "Peringatan": "; ".join(risk_reasons) if bullish and risk_reasons else ("Tidak ada pemicu utama" if bullish else "—"),
        "Support 4H": support if bullish else np.nan,
        "Entry bawah": entry_low, "Entry atas": entry_high,
        "Stop loss": sl, "TP1": tp1, "TP2": tp2, "TP3": tp3,
        "Volume vs MA": float(x.volume / x.vol_ma20) if x.vol_ma20 and pd.notna(x.vol_ma20) else np.nan
    }

def fmt_price(v):
    if pd.isna(v): return "—"
    if abs(v) >= 100: return f"{v:,.3f}"
    if abs(v) >= 1: return f"{v:.5f}"
    return f"{v:.8f}".rstrip("0").rstrip(".")

with st.sidebar:
    st.header("Pengaturan Scanner")
    mode = st.radio("Cakupan", ["Top volume (disarankan)", "Semua pair USDT"])
    max_pairs = st.slider("Jumlah pair yang dipindai", 10, 100, 30, 10)
    min_score = st.slider("Ambang skor absolut", 4, 14, 8)
    min_volume = st.number_input("Volume minimum 24J (USDT)", min_value=0, value=100000, step=50000)
    refresh = st.button("🔄 Hapus cache & refresh")
    st.caption("Data publik Gate.io. Tidak memerlukan API key.")
if refresh:
    st.cache_data.clear()

try:
    pairs = get_pairs()
    vols = get_ticker_volumes()
    pairs = sorted(pairs, key=lambda p: vols.get(p, 0), reverse=True)
    if mode == "Semua pair USDT":
        pairs = sorted(pairs)
    selected = pairs[:max_pairs]
    st.info(f"{len(pairs)} pair USDT memenuhi filter. Memindai {len(selected)} pair pertama.")
    progress = st.progress(0)
    status = st.empty()
    rows, errors = [], []
    for i, pair in enumerate(selected, 1):
        status.write(f"Menganalisis {pair} ({i}/{len(selected)})")
        try:
            rows.append(analyze(pair))
        except Exception as e:
            errors.append(f"{pair}: {str(e)[:100]}")
        progress.progress(i / len(selected))
        time.sleep(0.04)
    status.empty()
    progress.empty()
    if rows:
        df = pd.DataFrame(rows)
        df = df[(df["Skor"].abs() >= min_score) | (df["Sinyal"] != "WAIT")].copy()
        df = df[pd.to_numeric(df["Volume 24J (USDT)"], errors="coerce") >= min_volume].copy()
        raw_df = df.copy()
        buys = int((raw_df["Sinyal"] == "BUY").sum())
        sells = int((raw_df["Sinyal"] == "SELL").sum())
        high_risk = int((pd.to_numeric(raw_df["Dump Risk Score"], errors="coerce") >= 70).sum())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("BUY kandidat", buys)
        c2.metric("SELL / bearish", sells)
        c3.metric("WAIT", int((raw_df["Sinyal"] == "WAIT").sum()))
        c4.metric("Dump risk sangat tinggi", high_risk)
        st.caption("Smart Volume mengukur volume candle 4H terhadap rata-rata 20 candle. Volume tinggi harus dibaca bersama arah penutupan candle, bukan dianggap sinyal beli otomatis.")

        def display_frame(frame):
            view = frame.copy()
            if "Harga" in view:
                view["Harga"] = view["Harga"].map(fmt_price)
            for col in ["Entry bawah", "Entry atas", "Stop loss", "TP1", "TP2", "TP3", "Support 4H"]:
                if col in view:
                    view[col] = view[col].map(fmt_price)
            for col in ["RSI 4H", "RSI 1H", "ADX 4H", "Volume vs MA"]:
                if col in view:
                    view[col] = pd.to_numeric(view[col], errors="coerce").round(2)
            if "Volume 24J (USDT)" in view:
                view["Volume 24J (USDT)"] = pd.to_numeric(view["Volume 24J (USDT)"], errors="coerce").map(lambda v: f"{v:,.0f}" if pd.notna(v) else "—")
            return view

        bullish_df = raw_df[raw_df["Sinyal"].isin(["BUY", "WAIT"]) & raw_df["Bullish Strength"].notna()].copy()
        buy_candidates = bullish_df[(bullish_df["Sinyal"] == "BUY") & (bullish_df["Risiko Dump"] < 31)].sort_values(["Bullish Strength", "Skor"], ascending=False).head(15)
        dump_df = bullish_df.sort_values("Risiko Dump", ascending=False).head(15)
        wait_df = raw_df[raw_df["Sinyal"] == "WAIT"].sort_values("Bullish Strength", ascending=False).head(20)
        exit_df = bullish_df[bullish_df["Exit Warning"].isin(["WASPADA", "TINGGI"])].sort_values(["Exit Warning", "Risiko Dump"], ascending=False)

        dump_risk_df = raw_df[(raw_df["Dump Risk Score"] >= 50) | (raw_df["Sinyal"] == "SELL")].sort_values(["Dump Risk Score", "Volume 24J (USDT)"], ascending=False).head(25)
        sell_df = raw_df[(raw_df["Sinyal"] == "SELL") & (raw_df["Dump Risk Confirmed"] == "YA")].sort_values(["Precision Bearish", "Dump Risk Score"], ascending=False)
        tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(["🟢 BULLISH SCANNER", "🔴 HIGH DUMP RISK", "📉 SELL TERKONFIRMASI", "🟡 WAIT ZONE", "⚠️ EXIT WARNING", "⚡ EARLY PUMP", "📡 VOLUME & REVERSAL"])
        with tab1:
            st.caption("Kandidat bullish dengan konfirmasi lintas timeframe dan risiko koreksi relatif rendah.")
            st.dataframe(display_frame(buy_candidates), use_container_width=True, hide_index=True)
        with tab2:
            st.caption("Pemeringkatan tekanan bearish 0–100. Skor tinggi adalah peringatan risiko, bukan otomatis perintah short.")
            st.dataframe(display_frame(dump_risk_df), use_container_width=True, hide_index=True)
        with tab3:
            st.caption("SELL hanya ditampilkan bila struktur 4H bearish dan 1H/15M ikut mengonfirmasi; tetap bukan jaminan harga turun.")
            st.dataframe(display_frame(sell_df), use_container_width=True, hide_index=True)
        with tab4:
            st.dataframe(display_frame(wait_df), use_container_width=True, hide_index=True)
        with tab5:
            st.caption("Peringatan pelemahan momentum untuk evaluasi; bukan perintah otomatis menjual.")
            st.dataframe(display_frame(exit_df), use_container_width=True, hide_index=True)
        with tab6:
            pump_df = raw_df[raw_df["Early Pump Score"] >= 3].sort_values(["Early Pump Score", "Volume 24J (USDT)"], ascending=False).head(20)
            st.caption("Daftar pantauan awal berdasarkan struktur EMA, momentum dan volume lintas timeframe. Bukan sinyal entry otomatis.")
            st.dataframe(display_frame(pump_df), use_container_width=True, hide_index=True)
        with tab7:
            volume_df = raw_df[
                raw_df["Abnormal Volume Alert"] != "Tidak ada lonjakan volume ekstrem"
            ].sort_values(["Volume 24J (USDT)"], ascending=False)
            st.caption("Lonjakan volume abnormal bukan bukti transaksi whale atau akumulasi wallet tertentu.")
            st.dataframe(display_frame(volume_df), use_container_width=True, hide_index=True)
            reversal_df = raw_df[
                raw_df["Deteksi Reversal"] != "Belum ada perubahan struktur yang jelas"
            ].copy()
            st.subheader("Pantauan perubahan momentum")
            st.dataframe(display_frame(reversal_df), use_container_width=True, hide_index=True)

        st.subheader("Ringkasan seluruh sinyal")
        raw_df["Precision Score"] = np.where(
            raw_df["Sinyal"].eq("SELL"),
            raw_df["Precision Bearish"],
            raw_df["Precision Bullish"]
        )
        sorted_df = raw_df.sort_values(
            ["Precision Score", "Volume 24J (USDT)", "Bullish Strength"],
            ascending=[False, False, False], na_position="last"
        )
        st.dataframe(display_frame(sorted_df.head(20)), use_container_width=True, hide_index=True)
        st.download_button("⬇️ Unduh hasil CSV", raw_df.to_csv(index=False).encode("utf-8"), "signal_crypto_v5_2.csv", "text/csv")
        with st.expander("Semua hasil mentah"):
            st.dataframe(display_frame(sorted_df), use_container_width=True, hide_index=True)
    else:
        st.warning("Belum ada data yang berhasil dianalisis. Coba refresh atau kurangi jumlah pair.")
    if errors:
        with st.expander(f"Pair gagal dianalisis ({len(errors)})"):
            st.write("\n".join(errors[:30]))
except Exception as e:
    st.error(f"Gagal mengambil data Gate.io: {e}")
    st.caption("Periksa koneksi internet atau coba beberapa saat lagi.")

st.divider()
st.caption("V5.1: Precision Confirmation, Reversal Detection, Abnormal Volume Alert. Smart Volume dan Early Pump merupakan filter heuristik; skor bukan probabilitas. Bullish Strength adalah skor komposit teknikal 0–100, bukan probabilitas. Exit Warning merangkum pelemahan MACD, EMA, DI, dan pola candle. Risiko dump: 0–30 rendah, 31–50 sedang, 51–70 tinggi, 71–100 sangat tinggi. Pada risiko dump >=31, sinyal bullish diturunkan menjadi WAIT.")
st.caption("TP1/TP2/TP3 memakai rasio risiko/imbalan 1,5R/2R/3R dari entry tengah; SL mengacu ATR dan dapat menyesuaikan support/resistance terdekat bila jaraknya wajar. Angka bersifat indikatif. Uji dengan data historis/paper trading; risiko leverage dan likuidasi tidak dihitung.")
