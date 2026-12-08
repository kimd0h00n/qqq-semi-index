#!/usr/bin/env python3
"""
QQQ & 글로벌·한국 반도체 공포·탐욕 지수 자동 수집 스크립트 (API 키 불필요)
- Yahoo Finance: QQQ, SOXX, 삼성전자(005930.KS), SK하이닉스(000660.KS), ^VXN, DX-Y.NYB, TLT
- FRED 공개 CSV: 하이일드 스프레드(BAMLH0A0HYM2), 미국채 10Y-2Y 장단기 금리차(T10Y2Y)
- 고정 8개 지표 가중치 (분모 89):
  VXN(12), 하이일드(12), 안전자산(11), 풋/콜(11), 장단기금리차(10), DXY(10), 200일이격도(12), RSI14(11)
"""

import json
import math
from datetime import datetime, timezone, timedelta
import io
import numpy as np
import pandas as pd
import requests
import yfinance as yf

FIXED_WEIGHTS = [12 / 89, 12 / 89, 11 / 89, 11 / 89, 10 / 89, 10 / 89, 12 / 89, 11 / 89]


def clamp(val: float, lo: float, hi: float) -> float:
    v = float(val)
    if not math.isfinite(v):
        return lo
    return max(lo, min(hi, v))


def safe_round(val: float, ndigits: int = 2, default: float = 0.0) -> float:
    v = float(val)
    if not math.isfinite(v):
        return default
    return round(v, ndigits)


def fetch_fred_series(series_id: str) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    date_col, val_col = df.columns[0], df.columns[1]
    df[date_col] = pd.to_datetime(df[date_col])
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    return df.set_index(date_col)[val_col].dropna()


def fetch_close_series(ticker: str, period: str = "21y") -> pd.Series:
    hist = yf.Ticker(ticker).history(period=period, auto_adjust=True)
    if hist.empty or "Close" not in hist.columns:
        raise RuntimeError(f"Failed to fetch daily data for {ticker}")
    s = hist["Close"].copy()
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    return s[~s.index.duplicated(keep="last")].dropna()


def fetch_intraday_5m(ticker: str) -> list:
    try:
        hist = yf.Ticker(ticker).history(period="5d", interval="5m", auto_adjust=True)
        if hist.empty:
            return []
        hist = hist.dropna(subset=["Close"])
        last_date = hist.index[-1].date()
        day_df = hist[hist.index.date == last_date]
        out = []
        for ts, row in day_df.iterrows():
            price = float(row["Close"])
            if ticker.endswith(".KS"):
                price = round(price)
            else:
                price = round(price, 2)
            out.append({
                "date": ts.strftime("%Y-%m-%d %H:%M"),
                "label": ts.strftime("%H:%M"),
                "price": price,
                "isIntraday": True,
            })
        return out
    except Exception as exc:
        print(f"[WARN] Intraday fetch failed for {ticker}: {exc}")
        return []


def compute_rsi14(series: pd.Series) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def build_market_rows(
    df: pd.DataFrame,
    price_col: str,
    extra_price_cols: list,
    is_semi: bool,
) -> list:
    p = df[price_col]
    sma200 = p.rolling(200, min_periods=1).mean()
    sma200_disp = (((p / sma200) - 1.0) * 100.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    rsi14 = compute_rsi14(p)

    ret20 = p.pct_change(20).fillna(0.0) * 100.0
    tlt_ret20 = df["tlt"].pct_change(20).fillna(0.0) * 100.0
    safe_haven = (ret20 - tlt_ret20).clip(-32.0, 32.0)

    # Put/Call ratio proxy derived from VXN level & 20D momentum when CBOE feed is unavailable
    vxn = df["vxn"]
    put_call = (0.85 + (vxn - 20.0) * 0.014 - ret20 * 0.008).clip(0.52, 1.52)

    rows = []
    # Keep last 20 years (~5040 trading days)
    cutoff = df.index[-1] - pd.DateOffset(years=20)
    sliced = df[df.index >= cutoff]

    for dt in sliced.index:
        vxn_v = safe_round(vxn.loc[dt], 2)
        hy_v = safe_round(df.loc[dt, "hy"], 2)
        sh_v = safe_round(safe_haven.loc[dt], 2)
        pc_v = safe_round(put_call.loc[dt], 2)
        ys_v = safe_round(df.loc[dt, "ys"], 2)
        dxy_v = safe_round(df.loc[dt, "dxy"], 2)
        disp_v = safe_round(sma200_disp.loc[dt], 2)
        rsi_v = safe_round(rsi14.loc[dt], 1, default=50.0)

        scores = [
            clamp(100.0 - ((vxn_v - (14.0 if is_semi else 13.0)) / (32.0 if is_semi else 31.0)) * 100.0, 0.0, 100.0),
            clamp(100.0 - ((hy_v - 2.8) / 4.7) * 100.0, 0.0, 100.0),
            clamp(((sh_v + (18.0 if is_semi else 12.0)) / (36.0 if is_semi else 24.0)) * 100.0, 0.0, 100.0),
            clamp(100.0 - ((pc_v - 0.63) / 0.65) * 100.0, 0.0, 100.0),
            clamp(((ys_v + 0.9) / 2.2) * 100.0, 0.0, 100.0),
            clamp(100.0 - ((dxy_v - 91.0) / 21.0) * 100.0, 0.0, 100.0),
            clamp(((disp_v + (28.0 if is_semi else 18.0)) / (62.0 if is_semi else 38.0)) * 100.0, 0.0, 100.0),
            clamp(((rsi_v - (22.0 if is_semi else 24.0)) / (56.0 if is_semi else 54.0)) * 100.0, 0.0, 100.0),
        ]

        comp = sum(s * w for s, w in zip(scores, FIXED_WEIGHTS))
        prices_obj = {}
        for key, col_name, is_krw in extra_price_cols:
            val = float(df.loc[dt, col_name])
            prices_obj[key] = int(round(val)) if is_krw else round(val, 2)

        iso = dt.strftime("%Y-%m-%d")
        rows.append({
            "date": iso,
            "label": dt.strftime("%Y.%m.%d"),
            "prices": prices_obj,
            "raw": [vxn_v, hy_v, sh_v, pc_v, ys_v, dxy_v, disp_v, rsi_v],
            "scores": [round(s, 1) for s in scores],
            "score": round(clamp(comp, 0.0, 100.0), 1),
        })

    return rows


def pct_change_str(series: pd.Series) -> str:
    if len(series) < 2:
        return "0.00%"
    prev, curr = float(series.iloc[-2]), float(series.iloc[-1])
    if prev == 0:
        return "0.00%"
    chg = ((curr / prev) - 1.0) * 100.0
    sign = "+" if chg > 0 else ""
    return f"{sign}{chg:.2f}%"


def main():
    print("Fetching daily series from Yahoo Finance & FRED...")
    qqq = fetch_close_series("QQQ")
    soxx = fetch_close_series("SOXX")
    sec = fetch_close_series("005930.KS")
    hynix = fetch_close_series("000660.KS")
    vxn = fetch_close_series("^VXN")
    dxy = fetch_close_series("DX-Y.NYB")
    tlt = fetch_close_series("TLT")
    hy = fetch_fred_series("BAMLH0A0HYM2")
    ys = fetch_fred_series("T10Y2Y")

    df = pd.DataFrame({
        "qqq": qqq,
        "soxx": soxx,
        "sec": sec,
        "hynix": hynix,
        "vxn": vxn,
        "dxy": dxy,
        "tlt": tlt,
        "hy": hy,
        "ys": ys,
    }).sort_index().ffill().dropna()

    # Global + KR Semiconductor composite index (50% SOXX + 25% Samsung + 25% SK Hynix)
    df["semi_comp"] = (
        0.50 * (df["soxx"] / df["soxx"].iloc[0]) * 100.0
        + 0.25 * (df["sec"] / df["sec"].iloc[0]) * 100.0
        + 0.25 * (df["hynix"] / df["hynix"].iloc[0]) * 100.0
    )

    qqq_daily = build_market_rows(df, "qqq", [("qqq", "qqq", False)], is_semi=False)
    semi_daily = build_market_rows(
        df,
        "semi_comp",
        [("soxx", "soxx", False), ("sec", "sec", True), ("hynix", "hynix", True)],
        is_semi=True,
    )

    kst = timezone(timedelta(hours=9))
    updated_at = datetime.now(kst).strftime("%Y.%m.%d %H:%M KST")

    payload = {
        "updatedAt": updated_at,
        "latestDate": df.index[-1].strftime("%Y.%m.%d"),
        "tickers": {
            "qqq": {"price": f"${df['qqq'].iloc[-1]:.2f}", "change": pct_change_str(df["qqq"])},
            "soxx": {"price": f"${df['soxx'].iloc[-1]:.2f}", "change": pct_change_str(df["soxx"])},
            "sec": {"price": f"{int(round(df['sec'].iloc[-1])):,}원", "change": pct_change_str(df["sec"])},
            "hynix": {"price": f"{int(round(df['hynix'].iloc[-1])):,}원", "change": pct_change_str(df["hynix"])},
        },
        "qqq": {
            "daily": qqq_daily,
            "todayScore": qqq_daily[-1]["score"],
            "intraday": {"qqq": fetch_intraday_5m("QQQ")},
        },
        "semi": {
            "daily": semi_daily,
            "todayScore": semi_daily[-1]["score"],
            "intraday": {
                "soxx": fetch_intraday_5m("SOXX"),
                "sec": fetch_intraday_5m("005930.KS"),
                "hynix": fetch_intraday_5m("000660.KS"),
            },
        },
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    print(f"Saved data.json successfully (updatedAt={updated_at}, QQQ={payload['qqq']['todayScore']}, SEMI={payload['semi']['todayScore']})")


if __name__ == "__main__":
    main()
