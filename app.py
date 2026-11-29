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

st.set_page_config(page_title="Signal Crypto AI V4", page_icon="📊", layout="wide")
st.title("📊 Signal Crypto AI V4.4")
st.caption("Gate.io • Closed-candle confirmation • Dump-risk filter • ATR TP/SL • 4H utama, konfirmasi 1H dan 15M")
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

    risk_score, risk_level, risk_reasons = dump_risk(frames)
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
    elif bearish and 30 < rsi <= 55:
        signal, category = "SELL", "Bearish trend / rebound"
    elif bullish:
        signal, category = "WAIT", "Bullish belum ideal"
    elif bearish:
        signal, category = "WAIT", "Bearish belum ideal"
    else:
        signal, category = "WAIT", "Belum ada konfirmasi"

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
        "Skor": total, "Skor 4H": s4, "Skor 1H": s1, "Skor 15M": s15,
        "Harga": price, "RSI 4H": rsi, "RSI 1H": float(d1.iloc[-1].rsi),
        "ADX 4H": float(x.adx), "Pola 4H": pattern,
        "Risiko Dump": risk_score if bullish else np.nan,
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
    mode = st.radio("Cakupan", ["Semua pair USDT", "Top volume (lebih cepat)"])
    max_pairs = st.slider("Jumlah pair yang dipindai", 10, 150, 40, 10)
    min_score = st.slider("Ambang skor absolut", 4, 14, 8)
    refresh = st.button("🔄 Hapus cache & refresh")
    st.caption("Data publik Gate.io. Tidak memerlukan API key.")
if refresh:
    st.cache_data.clear()

try:
    pairs = get_pairs()
    if mode == "Top volume (lebih cepat)":
        # Approximate top-volume universe using 24h ticker data
        tick = requests.get(f"{BASE}/spot/tickers", timeout=TIMEOUT).json()
        vols = {t["currency_pair"]: float(t.get("quote_volume", 0) or 0) for t in tick}
        pairs = sorted(pairs, key=lambda p: vols.get(p, 0), reverse=True)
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
        df = df[(df["Skor"].abs() >= min_score) | (df["Sinyal"] != "WAIT")]
        df["Harga"] = df["Harga"].map(fmt_price)
        for c in ["Entry bawah", "Entry atas", "Stop loss", "TP1", "TP2", "TP3"]:
            df[c] = df[c].map(fmt_price)
        df["RSI 4H"] = df["RSI 4H"].round(1)
        df["ADX 4H"] = df["ADX 4H"].round(1)
        df["Volume vs MA"] = df["Volume vs MA"].round(2)
        # Prioritaskan bullish yang paling rentan dump; sisanya berdasarkan kekuatan skor.
        df["_risk_sort"] = pd.to_numeric(df["Risiko Dump"], errors="coerce").fillna(-1)
        df = df.sort_values(["_risk_sort", "Skor"], ascending=[False, False]).drop(columns="_risk_sort")
        buys = int((df["Sinyal"] == "BUY").sum())
        sells = int((df["Sinyal"] == "SELL").sum())
        high_risk = int((pd.to_numeric(df["Risiko Dump"], errors="coerce") >= 51).sum())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("BUY", buys)
        c2.metric("SELL", sells)
        c3.metric("WAIT", int((df["Sinyal"] == "WAIT").sum()))
        c4.metric("Bullish risiko dump tinggi", high_risk)
        st.subheader("🚨 10 Bullish dengan Risiko Dump Tertinggi")
        dump_df = df[df["Sinyal"].isin(["BUY", "WAIT"]) & df["Risiko Dump"].notna()].copy()
        dump_df["_risk"] = pd.to_numeric(dump_df["Risiko Dump"], errors="coerce")
        dump_df = dump_df.sort_values("_risk", ascending=False).drop(columns="_risk").head(10)
        st.dataframe(dump_df, use_container_width=True, hide_index=True)
        st.subheader("Sinyal dan struktur pasar lainnya")
        st.dataframe(df.head(10), use_container_width=True, hide_index=True)
        st.download_button("⬇️ Unduh hasil CSV", df.to_csv(index=False).encode("utf-8"), "signal_crypto_v4.csv", "text/csv")
        with st.expander("Semua hasil"):
            st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.warning("Belum ada data yang berhasil dianalisis. Coba refresh atau kurangi jumlah pair.")
    if errors:
        with st.expander(f"Pair gagal dianalisis ({len(errors)})"):
            st.write("\n".join(errors[:30]))
except Exception as e:
    st.error(f"Gagal mengambil data Gate.io: {e}")
    st.caption("Periksa koneksi internet atau coba beberapa saat lagi.")

st.divider()
st.caption("Risiko dump: 0–30 rendah, 31–50 sedang, 51–70 tinggi, 71–100 sangat tinggi. Skor merupakan heuristik dari RSI, pelemahan MACD/ADX, ekstensi EMA21, volume jual, pola candle, dan indikasi divergence. Pada skor risiko dump >=31, sinyal bullish diturunkan menjadi WAIT sebagai filter kehati-hatian.")
st.caption("TP1/TP2/TP3 memakai rasio risiko/imbalan 1,5R/2R/3R dari entry tengah; SL mengacu ATR dan dapat menyesuaikan support/resistance terdekat bila jaraknya wajar. Angka bersifat indikatif. Uji dengan data historis/paper trading; risiko leverage dan likuidasi tidak dihitung.")
