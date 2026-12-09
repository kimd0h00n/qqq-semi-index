#!/usr/bin/env python3
"""
QQQ & 글로벌·한국 반도체 공포·탐욕 지수 자동 수집 스크립트 (API 키 불필요)
- Yahoo Finance: QQQ, SOXX, 삼성전자(005930.KS), SK하이닉스(000660.KS), ^VXN, DX-Y.NYB, TLT
- FRED 공개 CSV: 하이일드 스프레드(BAMLH0A0HYM2), 미국채 10Y-2Y 장단기 금리차(T10Y2Y)
- 고정 8개 지표 가중치 (분모 89):
  VXN(12), 하이일드(12), 안전자산(11), 풋/콜(11), 장단기금리차(10), DXY(10), 200일이격도(12), RSI14(11)
"""

import calendar
import email.utils
import io
import json
import math
import re
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import date, datetime, timezone, timedelta

import numpy as np
import pandas as pd
import requests
import yfinance as yf

FIXED_WEIGHTS = [12 / 89, 12 / 89, 11 / 89, 11 / 89, 10 / 89, 10 / 89, 12 / 89, 11 / 89]

RSS_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}

FEAR_KEYWORDS = [
    "하락", "급락", "폭락", "약세", "우려", "경계", "긴축", "금리 인상", "관세", "규제",
    "수출통제", "수출 통제", "둔화", "침체", "부진", "매도", "악재", "충격", "위축",
    "하향", "변동성", "공포", "적자", "감소", "경고", "쇼크", "투매", "저점", "조정",
    "물가 상승", "인플레", "고금리", "강달러", "압박", "이탈", "손실",
    "drop", "drops", "fall", "falls", "plunge", "selloff", "sell-off", "fear",
    "tariff", "tariffs", "curb", "curbs", "ban", "warning", "slump", "miss",
    "concern", "risk", "pressure", "hawkish", "inflation", "decline", "tumble",
    "recession", "downgrade", "cut forecast", "weak",
]

GREED_KEYWORDS = [
    "상승", "급등", "반등", "강세", "돌파", "신고가", "호재", "호실적", "매수", "수주",
    "성장", "확대", "기대", "완화", "금리 인하", "인하", "저평가", "랠리", "회복",
    "상향", "최대", "특수", "돌풍", "불기둥", "훈풍", "청신호", "순매수", "개선",
    "흑자", "선방", "강화", "공급 확대", "사상 최대", "목표가 상향",
    "surge", "surges", "rally", "rallies", "jump", "jumps", "gain", "gains",
    "beat", "beats", "record", "boom", "upgrade", "rebound", "soar", "soars",
    "bullish", "dovish", "easing", "rate cut", "strong demand", "outperform",
]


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


def score_grade_label(score: float) -> str:
    if score < 20:
        return "극단적 공포"
    if score < 35:
        return "공포"
    if score < 45:
        return "공포 경계"
    if score < 55:
        return "중립"
    if score < 70:
        return "탐욕 경계"
    if score < 85:
        return "탐욕"
    return "극단적 탐욕"


def _shift_weekend_to_monday(d: date) -> date:
    if d.weekday() == 5:
        return d + timedelta(days=2)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first_wd, days_in_month = calendar.monthrange(year, month)
    if n > 0:
        day = 1 + (weekday - first_wd) % 7 + (n - 1) * 7
    else:
        last_wd = date(year, month, days_in_month).weekday()
        day = days_in_month - (last_wd - weekday) % 7 + (n + 1) * 7
    return date(year, month, max(1, min(days_in_month, day)))


def _next_months(today: date, count: int = 3) -> list:
    out = []
    y, m = today.year, today.month
    for _ in range(count):
        out.append((y, m))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def build_catalysts(today_kst: date, is_semi: bool) -> list:
    weekdays_kr = ["월", "화", "수", "목", "금", "토", "일"]
    # Known scheduled FOMC decision dates (KST announcement is early morning next day; US date used)
    fomc_dates = [
        date(2026, 12, 9),
        date(2027, 1, 27), date(2027, 3, 17), date(2027, 4, 28), date(2027, 6, 16),
        date(2027, 7, 28), date(2027, 9, 22), date(2027, 11, 3), date(2027, 12, 15),
    ]
    candidates = []
    for fd in fomc_dates:
        if fd >= today_kst:
            candidates.append((
                fd,
                "FOMC 금리 결정·점도표" if not is_semi else "FOMC 금리 결정",
                "기준금리 및 점도표 변화가 성장주 할인율 좌우" if not is_semi else "고금리·강달러 진정 시 외국인 수급 반전 촉매",
            ))

    for y, m in _next_months(today_kst, 3):
        prev_m = m - 1 if m > 1 else 12
        nfp_dt = _nth_weekday(y, m, 4, 1)  # 1st Friday
        cpi_dt = _shift_weekend_to_monday(date(y, m, 12))  # Typical mid-month US CPI window
        pce_dt = _nth_weekday(y, m, 4, -1)  # Last Friday (US PCE)

        if not is_semi:
            candidates.append((nfp_dt, f"미 {prev_m}월 비농업 고용(NFP)", "고용 둔화·임금 안정 여부가 연준 정책 기대 좌우"))
            candidates.append((cpi_dt, f"미 {prev_m}월 CPI 물가 발표", "근원 물가 둔화 시 나스닥 밸류에이션 부담 완화"))
            candidates.append((pce_dt, f"미 {prev_m}월 PCE 물가 발표", "연준 선호 물가지표로 국채금리·달러 방향성 결정"))
        else:
            kr_exp_1 = _shift_weekend_to_monday(date(y, m, 1))
            kr_exp_11 = _shift_weekend_to_monday(date(y, m, 11))
            kr_exp_21 = _shift_weekend_to_monday(date(y, m, 21))
            candidates.append((kr_exp_1, f"한국 {prev_m}월 반도체 수출 확정치", "월간 메모리·HBM 수출 증감률로 업황 강도 확인"))
            candidates.append((kr_exp_11, f"한국 {m}월 1~10일 반도체 수출 잠정치", "월초 반도체 수출 단가·물량 모멘텀 선행 점검"))
            candidates.append((kr_exp_21, f"한국 {m}월 1~20일 반도체 수출 잠정치", "HBM·DRAM 수출 추세와 외국인 수급 방향 확인"))
            candidates.append((cpi_dt, f"미 {prev_m}월 CPI 물가 발표", "금리·달러 변동성 완화 시 SOXX·국내 반도체 동반 반등"))

    # Deduplicate by (date, event) and pick next 3 upcoming events
    seen = set()
    upcoming = []
    for dt, event, hint in sorted(candidates, key=lambda x: x[0]):
        if dt < today_kst:
            continue
        key = (dt, event)
        if key in seen:
            continue
        seen.add(key)
        diff = (dt - today_kst).days
        dday = "D-Day" if diff == 0 else f"D-{diff}"
        upcoming.append({
            "dday": dday,
            "urgent": diff <= 5,
            "date": f"{dt.strftime('%m.%d')} ({weekdays_kr[dt.weekday()]})",
            "event": event,
            "hint": hint,
        })
        if len(upcoming) >= 3:
            break

    return upcoming


def _clean_rss_title(raw_title: str, source_name: str) -> tuple:
    title = re.sub(r"\s+", " ", (raw_title or "").strip())
    src = (source_name or "").strip()
    if " - " in title:
        head, tail = title.rsplit(" - ", 1)
        if len(tail.strip()) <= 36 and len(head.strip()) >= 8:
            title = head.strip()
            if not src:
                src = tail.strip()
    if src.startswith(("http://", "https://")):
        src = re.sub(r"^https?://(www\.)?", "", src).split("/")[0]
    return title, (src or "Google News")


def _classify_news(title: str, is_semi: bool) -> dict:
    low = title.lower()
    fear_hits = sum(1 for w in FEAR_KEYWORDS if w in low)
    greed_hits = sum(1 for w in GREED_KEYWORDS if w in low)

    if fear_hits > greed_hits:
        impact = "fear"
        impact_text = "공포 자극 ▼"
    elif greed_hits > fear_hits:
        impact = "greed"
        impact_text = "반등 재료 ▲" if not is_semi else "저평가·호재 ▲"
    else:
        impact = "neutral"
        impact_text = "핵심 이슈 · 관망"

    # Linked indicator mapping
    if any(k in low for k in ["fomc", "연준", "금리", "국채", "cpi", "pce", "물가", "고용", "fed", "yield", "treasury", "rate"]):
        linked = "장단기 금리차 · VXN"
        bull = "정책·물가 불확실성이 선반영된 뒤 완화 신호가 나오면 기술주 멀티플 회복으로 이어질 수 있습니다."
        bear = "고금리 장기화나 매파적 발언이 이어지면 성장주 할인율 부담과 변동성이 확대될 수 있습니다."
    elif any(k in low for k in ["달러", "환율", "dxy", "원/달러", "dollar"]):
        linked = "미국 달러 인덱스(DXY)"
        bull = "달러 강세가 진정되면 글로벌 유동성과 외국인 수급 환경이 개선되는 촉매로 작용합니다."
        bear = "강달러 지속 시 미국 빅테크 환차손 부담과 신흥국·국내 증시 외국인 이탈 압력이 커집니다."
    elif any(k in low for k in ["하이일드", "신용", "회사채", "침체", "경기", "recession", "credit"]):
        linked = "하이일드 스프레드"
        bull = "경기 연착륙 기대가 유지되면 신용 스프레드 안정과 함께 위험자산 선호가 회복될 수 있습니다."
        bear = "경기 둔화 우려가 커지면 하이일드 스프레드 확대와 안전자산 쏠림이 나타날 수 있습니다."
    elif any(k in low for k in ["hbm", "엔비디아", "nvidia", "nvda", "삼성전자", "하이닉스", "soxx", "반도체", "ai 칩", "파운드리", "semiconductor", "chip"]):
        linked = "200일 이격도 · RSI"
        bull = "AI 서버·HBM·맞춤형 칩(ASIC) 수요가 실적 하단을 지지하며 조정 시 분할 매수 근거가 됩니다."
        bear = "수출 규제·경쟁 심화·수요 둔화 우려가 부각되면 단기 밸류에이션 변동성이 확대될 수 있습니다."
    elif any(k in low for k in ["옵션", "풋", "콜", "변동성", "vxn", "vix", "공매도", "volatility"]):
        linked = "VXN 변동성 · 풋/콜"
        bull = "변동성 급등과 헷지 수요 과열은 역발상 관점에서 단기 바닥 근접 신호로 해석되기도 합니다."
        bear = "옵션 변동성이 높은 구간에서는 장중 등락 폭이 커져 추세 안정까지 시간이 필요합니다."
    else:
        linked = "안전자산 선호도 · VXN" if not is_semi else "안전자산 선호도 · RSI"
        bull = "악재 선반영 이후 실적·수급 개선이 확인되면 저가 매수세 유입으로 반등 탄력이 커질 수 있습니다."
        bear = "거시 변수와 업황 불확실성이 겹칠 경우 단기 차익 실현 및 변동성 장세가 이어질 수 있습니다."

    return {
        "impact": impact,
        "impactText": impact_text,
        "linkedInd": linked,
        "bull": bull,
        "bear": bear,
    }


def fetch_google_news_items(query: str, lang: str, country: str, cat: str, kst: timezone, limit: int = 12) -> list:
    encoded = urllib.parse.quote(query)
    url = f"https://news.google.com/rss/search?q={encoded}&hl={lang}&gl={country}&ceid={country}:{lang.split('-')[0]}"
    items = []
    try:
        resp = requests.get(url, headers=RSS_HEADERS, timeout=15)
        if resp.status_code != 200:
            return items
        root = ET.fromstring(resp.content)
        for el in root.findall(".//item")[:limit]:
            raw_title = el.findtext("title") or ""
            link = (el.findtext("link") or "").strip()
            pub_raw = (el.findtext("pubDate") or "").strip()
            src_el = el.find("source")
            src_name = src_el.text.strip() if (src_el is not None and src_el.text) else ""

            title, source_clean = _clean_rss_title(raw_title, src_name)
            if len(title) < 8:
                continue

            pub_ts = 0.0
            date_str = ""
            if pub_raw:
                try:
                    dt = email.utils.parsedate_to_datetime(pub_raw)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    dt_kst = dt.astimezone(kst)
                    pub_ts = dt_kst.timestamp()
                    date_str = dt_kst.strftime("%m.%d %H:%M")
                except Exception:
                    pass

            safe_url = link if link.startswith(("https://", "http://")) else ""
            items.append({
                "title": title,
                "sourceName": source_clean,
                "dateStr": date_str,
                "pubTs": pub_ts,
                "url": safe_url,
                "cat": cat,
            })
    except Exception as exc:
        print(f"[WARN] Google News RSS fetch failed ({query[:30]}): {exc}")
    return items


def _dedupe_and_select(raw_items: list, is_semi: bool, max_items: int = 6) -> list:
    # Sort newest first
    raw_items = sorted(raw_items, key=lambda x: x["pubTs"], reverse=True)
    seen_keys = set()
    selected = []
    prefix = "s" if is_semi else "q"

    for item in raw_items:
        norm = re.sub(r"[^0-9a-zA-Z가-힣]", "", item["title"].lower())
        key = norm[:22]
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)

        meta = _classify_news(item["title"], is_semi=is_semi)
        src_label = f"{item['sourceName']} · {item['dateStr']}" if item["dateStr"] else item["sourceName"]
        entry = {
            "id": f"{prefix}{len(selected) + 1}",
            "cat": item["cat"],
            "impact": meta["impact"],
            "impactText": meta["impactText"],
            "linkedInd": meta["linkedInd"],
            "source": src_label,
            "title": item["title"],
            "url": item["url"],
            "bull": meta["bull"],
            "bear": meta["bear"],
        }
        selected.append(entry)
        if len(selected) >= max_items:
            break

    return selected


def build_pulse_payload(
    tickers: dict,
    qqq_latest: dict,
    semi_latest: dict,
    now_kst: datetime,
    kst: timezone,
) -> dict:
    print("Fetching latest macro & semiconductor news via Google News RSS...")
    qqq_kr = fetch_google_news_items(
        "나스닥 OR QQQ OR FOMC OR 연준 OR 미국 국채금리 OR 빅테크 when:3d",
        "ko", "KR", "us", kst, limit=14,
    )
    qqq_en = fetch_google_news_items(
        "QQQ OR Nasdaq OR Federal Reserve OR Treasury yield when:2d",
        "en-US", "US", "us", kst, limit=6,
    )
    qqq_news = _dedupe_and_select(qqq_kr[:10] + qqq_en[:4], is_semi=False, max_items=6)

    semi_kr = fetch_google_news_items(
        "삼성전자 OR SK하이닉스 OR HBM OR 한국 반도체 주가 when:3d",
        "ko", "KR", "kr", kst, limit=14,
    )
    semi_global = fetch_google_news_items(
        "엔비디아 OR 필라델피아 반도체 OR SOXX OR AI 반도체 when:3d",
        "ko", "KR", "global", kst, limit=8,
    )
    semi_en = fetch_google_news_items(
        "SOXX OR Nvidia OR semiconductor stocks OR HBM when:2d",
        "en-US", "US", "global", kst, limit=4,
    )
    # Guarantee a balanced mix of Korean semi ('kr') and global semi ('global') headlines
    kr_top = _dedupe_and_select(semi_kr, is_semi=True, max_items=3)
    global_top = _dedupe_and_select(semi_global + semi_en, is_semi=True, max_items=6)
    seen_titles = {re.sub(r"[^0-9a-zA-Z가-힣]", "", n["title"].lower())[:22] for n in kr_top}
    merged_semi = list(kr_top)
    for g in global_top:
        key = re.sub(r"[^0-9a-zA-Z가-힣]", "", g["title"].lower())[:22]
        if key in seen_titles:
            continue
        seen_titles.add(key)
        merged_semi.append(g)
        if len(merged_semi) >= 6:
            break
    for idx, item in enumerate(merged_semi, 1):
        item["id"] = f"s{idx}"
    semi_news = merged_semi

    def _build_market_pulse(is_semi: bool, latest: dict, news_items: list) -> dict:
        score = float(latest["score"])
        grade = score_grade_label(score)
        vxn_v, hy_v, _sh_v, _pc_v, ys_v, dxy_v, disp_v, rsi_v = latest["raw"]

        fear_cnt = sum(1 for n in news_items if n["impact"] == "fear")
        greed_cnt = sum(1 for n in news_items if n["impact"] == "greed")

        if score < 45:
            mood_prefix = "공포 우세" if score >= 25 else "깊은 공포"
            mood_color = "#3182F6"
        elif score > 55:
            mood_prefix = "탐욕 우세" if score <= 75 else "과열 경계"
            mood_color = "#F04452"
        else:
            mood_prefix = "중립 혼조"
            mood_color = "#3182F6" if fear_cnt > greed_cnt else "#F04452"

        if news_items:
            mood = f"{mood_prefix} · 공포 {fear_cnt} / 반등 {greed_cnt}"
        else:
            mood = f"{mood_prefix} · 종합 {score:.1f}점"

        if not is_semi:
            l1 = (
                f"QQQ가 {tickers['qqq']['price']}({tickers['qqq']['change']})를 기록하며 "
                f"나스닥 공포·탐욕 지수는 {score:.1f}점({grade}) 구간에 위치했습니다."
            )
        else:
            l1 = (
                f"SOXX({tickers['soxx']['change']}), 삼성전자({tickers['sec']['price']}, {tickers['sec']['change']}), "
                f"SK하이닉스({tickers['hynix']['price']}, {tickers['hynix']['change']}) 흐름 속에 "
                f"반도체 지수는 {score:.1f}점({grade})을 기록했습니다."
            )

        l2 = (
            f"나스닥 변동성 VXN({vxn_v:.2f}), 달러 인덱스({dxy_v:.2f}), 하이일드 스프레드({hy_v:.2f}%), "
            f"장단기 금리차({ys_v:+.2f}%p)가 현재 투자심리에 반영되어 있습니다."
        )

        if score < 35:
            tech_hint = "과매도·분할 매수 구간에 근접해 중장기 저가 매력이 부각되고 있습니다."
            l3_color = "#F04452"
        elif score > 65:
            tech_hint = "단기 과열 구간으로 추격 매수보다 변동성 대비와 분할 익절이 유효합니다."
            l3_color = "#3182F6"
        else:
            tech_hint = "중립 구간에서 거시 이벤트와 수급 변화에 따른 방향성 탐색이 이어지고 있습니다."
            l3_color = "#F04452" if disp_v < 0 else "#3182F6"

        l3 = f"200일 이동평균 이격도({disp_v:+.2f}%)와 RSI14({rsi_v:.1f}) 기준으로 {tech_hint}"

        filters = (
            [
                {"id": "all", "label": "전체"},
                {"id": "kr", "label": "한국 반도체"},
                {"id": "fear", "label": "공포 자극"},
                {"id": "greed", "label": "반등 재료"},
            ]
            if is_semi
            else [
                {"id": "all", "label": "전체"},
                {"id": "fear", "label": "공포 자극"},
                {"id": "greed", "label": "반등 재료"},
            ]
        )

        return {
            "briefingTitle": "오늘의 한·미 반도체 3초 시황 브리핑" if is_semi else "오늘의 나스닥 3초 시황 브리핑",
            "mood": mood,
            "lines": [
                {"color": mood_color, "text": l1},
                {"color": "#3182F6" if vxn_v >= 22 or dxy_v >= 103 else "#F04452", "text": l2},
                {"color": l3_color, "text": l3},
            ],
            "catalysts": build_catalysts(now_kst.date(), is_semi=is_semi),
            "filters": filters,
            "news": news_items,
        }

    return {
        "qqq": _build_market_pulse(False, qqq_latest, qqq_news),
        "semi": _build_market_pulse(True, semi_latest, semi_news),
    }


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
    now_kst = datetime.now(kst)
    updated_at = now_kst.strftime("%Y.%m.%d %H:%M KST")

    tickers = {
        "qqq": {"price": f"${df['qqq'].iloc[-1]:.2f}", "change": pct_change_str(df["qqq"])},
        "soxx": {"price": f"${df['soxx'].iloc[-1]:.2f}", "change": pct_change_str(df["soxx"])},
        "sec": {"price": f"{int(round(df['sec'].iloc[-1])):,}원", "change": pct_change_str(df["sec"])},
        "hynix": {"price": f"{int(round(df['hynix'].iloc[-1])):,}원", "change": pct_change_str(df["hynix"])},
    }

    pulse = build_pulse_payload(tickers, qqq_daily[-1], semi_daily[-1], now_kst, kst)

    payload = {
        "updatedAt": updated_at,
        "latestDate": df.index[-1].strftime("%Y.%m.%d"),
        "tickers": tickers,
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
        "pulse": pulse,
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    print(
        f"Saved data.json successfully (updatedAt={updated_at}, "
        f"QQQ={payload['qqq']['todayScore']}, SEMI={payload['semi']['todayScore']}, "
        f"news={len(pulse['qqq']['news'])}/{len(pulse['semi']['news'])})"
    )


if __name__ == "__main__":
    main()
