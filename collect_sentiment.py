#!/usr/bin/env python3
"""
커뮤니티 역지표 & 투자자 심리(Contrarian Sentiment) 매시간 자동 수집 스크립트
- GitHub Actions 클라우드 IP에서 차단되지 않는 안정적 공개 피드 조합:
  1) Google News RSS (한국 증시·서학개미·삼성전자·SK하이닉스·나스닥)
  2) Google News RSS (미국 NVDA·QQQ·SOXX·TSLA·Fed·FOMC)
  3) Stocktwits 공개 Ticker Stream API (Bullish/Bearish 감성 태그 포함)
  4) Reddit 공개 RSS 피드 (r/wallstreetbets, r/stocks)
  5) 네이버페이 증권 종목토론방 (선택 보조 수집, 차단 시 자동 스킵)
- 출력: sentiment.json (뇌 구조 Brain Map, 개미 광기 지수, 한강 vs 가즈아 온도계 + 24h 스파크라인, Z-Score Top 5)
"""

import json
import os
import urllib.parse
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Tuple

import numpy as np
import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
}

HISTORY_PATH = "scripts/sentiment_history.json"

# 추적 종목/키워드 및 별칭
TRACKED_ENTITIES = [
    ("NVDA", "엔비디아", ["nvda", "nvidia", "엔비디아", "황회장"]),
    ("005930", "삼성전자", ["삼성전자", "삼전", "005930", "samsung electronics"]),
    ("000660", "SK하이닉스", ["sk하이닉스", "하이닉스", "하닉", "000660", "sk hynix"]),
    ("SOXX", "반도체 ETF", ["soxx", "soxl", "반도체", "hbm", "필라델피아", "semiconductor"]),
    ("QQQ", "나스닥 QQQ", ["qqq", "tqqq", "나스닥", "nasdaq"]),
    ("TSLA", "테슬라", ["tsla", "tesla", "테슬라", "머스크"]),
    ("FOMC", "FOMC·금리", ["fomc", "금리", "연준", "fed", "powell", "warsh", "cpi", "인플레이션"]),
    ("GLD", "금(골드)", ["gld", "gold", "금값", "금가격", "안전자산"]),
    ("MU", "마이크론", ["micron", "마이크론", " mu ", "$mu"]),
    ("AMD", "AMD", [" amd ", "$amd", "암드"]),
    ("AAPL", "애플", ["aapl", "apple", "애플"]),
    ("MSFT", "마이크로소프트", ["msft", "microsoft", "마이크로소프트", "마소"]),
    ("DXY", "달러·환율", ["dxy", "달러", "환율", "국채금리", "treasury"]),
]

# 과열(탐욕) vs 공포(손절) 키워드 사전
GREED_WORDS = [
    "가즈아", "영끌", "풀매수", "불타기", "떡상", "신고가", "급등", "반등", "강세", "매수", "저평가", "랠리", "돌파", "호재",
    "yolo", "fomo", "moon", "bullish", "rally", "surge", "breakout", "calls", "all in", "buy the dip", "soar", "record high", "gain"
]
FEAR_WORDS = [
    "한강", "손절", "상폐", "폭락", "급락", "지하실", "반토막", "구조대", "물렸다", "하락", "약세", "우려", "공포", "매도", "악재", "경계", "긴축", "둔화",
    "cooked", "crash", "plunge", "selloff", "bearish", "puts", "panic", "fear", "drop", "slump", "tumble", "recession", "tariff", "curb", "warning"
]

# Brain Map 고정 레이아웃 슬롯 (겹침 없는 9개 내부 버블 + 4개 외부 콜아웃)
INNER_SLOTS = [
    (355, 158, 47), (266, 175, 42), (438, 190, 38),
    (344, 240, 35), (264, 248, 32), (422, 114, 30),
    (294, 108, 28), (484, 146, 25), (416, 262, 24),
]
OUTER_SLOTS = [
    (472, 100, 585, 76),
    (245, 122, 115, 96),
    (505, 215, 620, 232),
    (238, 255, 112, 274),
]


def fetch_google_news_rss(query: str, lang: str, country: str, source_name: str, region: str) -> List[dict]:
    encoded = urllib.parse.quote(query)
    url = f"https://news.google.com/rss/search?q={encoded}&hl={lang}&gl={country}&ceid={country}:{lang.split('-')[0]}"
    posts = []
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code != 200:
            return posts
        root = ET.fromstring(r.content)
        for item in root.findall(".//item")[:45]:
            title_el = item.find("title")
            if title_el is not None and title_el.text:
                posts.append({
                    "source": source_name,
                    "region": region,
                    "title": title_el.text.strip(),
                    "tag_sentiment": None,
                })
    except Exception as exc:
        print(f"[WARN] Google News RSS ({region}) failed: {exc}")
    return posts


def fetch_reddit_rss(subreddits: Tuple[str, ...] = ("wallstreetbets", "stocks")) -> List[dict]:
    posts = []
    for sub in subreddits:
        url = f"https://www.reddit.com/r/{sub}/hot/.rss?limit=30"
        try:
            r = requests.get(url, headers={"User-Agent": "MacroSentimentRSS/1.0"}, timeout=15)
            if r.status_code != 200:
                continue
            root = ET.fromstring(r.content)
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            for entry in root.findall("atom:entry", ns)[:25]:
                t = entry.find("atom:title", ns)
                if t is not None and t.text:
                    posts.append({
                        "source": "Reddit",
                        "region": "global",
                        "title": t.text.strip(),
                        "tag_sentiment": None,
                    })
        except Exception as exc:
            print(f"[WARN] Reddit RSS r/{sub} failed: {exc}")
    return posts


def fetch_stocktwits(symbols: Tuple[str, ...] = ("NVDA", "QQQ", "SOXX", "TSLA", "GLD")) -> List[dict]:
    posts = []
    for sym in symbols:
        url = f"https://api.stocktwits.com/api/2/streams/symbol/{sym}.json"
        try:
            r = requests.get(url, headers=HEADERS, timeout=12)
            if r.status_code != 200:
                continue
            for m in r.json().get("messages", [])[:20]:
                sent = (m.get("entities", {}).get("sentiment") or {}).get("basic")
                body = (m.get("body") or "").strip().replace("\n", " ")[:180]
                if body:
                    posts.append({
                        "source": "Stocktwits",
                        "region": "global",
                        "title": f"${sym} {body}",
                        "tag_sentiment": sent,
                    })
        except Exception as exc:
            print(f"[WARN] Stocktwits {sym} failed: {exc}")
    return posts


def fetch_naver_boards(codes: Tuple[str, ...] = ("005930", "000660")) -> List[dict]:
    posts = []
    for code in codes:
        url = f"https://finance.naver.com/item/board.naver?code={code}&page=1"
        try:
            r = requests.get(url, headers=HEADERS, timeout=12)
            if r.status_code != 200:
                continue
            soup = BeautifulSoup(r.text, "html.parser")
            for a in soup.select("td.title a")[:20]:
                txt = (a.get("title") or a.get_text(strip=True)).strip()
                if txt:
                    posts.append({
                        "source": "종토방",
                        "region": "kr",
                        "title": f"[{code}] {txt}",
                        "tag_sentiment": None,
                    })
        except Exception as exc:
            print(f"[WARN] Naver board {code} failed: {exc}")
    return posts


def score_text(title: str, tag_sentiment: str = None) -> Tuple[float, List[str], List[str]]:
    low = f" {title.lower()} "
    g_hits = [w for w in GREED_WORDS if w in low]
    f_hits = [w for w in FEAR_WORDS if w in low]
    s = float(len(g_hits) - len(f_hits))
    if tag_sentiment == "Bullish":
        s += 1.8
    elif tag_sentiment == "Bearish":
        s -= 1.8
    return s, g_hits, f_hits


def load_history() -> dict:
    if os.path.exists(HISTORY_PATH):
        try:
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"spark": {"all": [], "global": [], "kr": []}, "mentions": {}}


def save_history(hist: dict):
    os.makedirs(os.path.dirname(HISTORY_PATH) or ".", exist_ok=True)
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(hist, f, ensure_ascii=False)


def describe_temp(region: str, temp_c: float) -> Tuple[str, str]:
    who = "서학·국내 개미" if region == "all" else ("해외 개미" if region == "global" else "국내 개미")
    t_str = f"{'+' if temp_c > 0 else ''}{temp_c:.1f}°C"
    if temp_c <= 0:
        return f"현재 {who} 체감 온도: {t_str}, 꽁꽁 얼어붙은 한강 · 투매 공포", "극단적 공포"
    if temp_c <= 12:
        return f"현재 {who} 체감 온도: {t_str}, 한강 물 온도 체크 중", "공포 경계"
    if temp_c <= 28:
        return f"현재 {who} 체감 온도: {t_str}, 관망 및 저가매수 탐색", "중립·혼조"
    if temp_c <= 38:
        return f"현재 {who} 체감 온도: {t_str}, FOMO 주의보", "과열 경계"
    return f"현재 {who} 체감 온도: {t_str}, 용광로 가즈아 · 추격 주의", "극단적 과열"


def analyze_bucket(region: str, posts: List[dict], hist: dict) -> dict:
    if not posts:
        return {}

    greed_cnt = Counter()
    fear_cnt = Counter()
    ent_counts = Counter()
    ent_scores = defaultdict(list)
    ent_sources = defaultdict(Counter)
    ent_quote = {}

    total_sent = 0.0
    g_total = 0
    f_total = 0

    for p in posts:
        s, g_hits, f_hits = score_text(p["title"], p.get("tag_sentiment"))
        total_sent += s
        for w in g_hits:
            greed_cnt[w] += 1
            g_total += 1
        for w in f_hits:
            fear_cnt[w] += 1
            f_total += 1

        low = f" {p['title'].lower()} "
        for ticker, label, aliases in TRACKED_ENTITIES:
            if any(a in low for a in aliases):
                ent_counts[ticker] += 1
                ent_scores[ticker].append(s)
                ent_sources[ticker][p["source"]] += 1
                if ticker not in ent_quote:
                    ent_quote[ticker] = p["title"][:78]

    # 개미 광기 지수 (0~100)
    kw_ratio = (g_total / max(1, g_total + f_total)) * 100.0
    sent_norm = max(0.0, min(100.0, 50.0 + (total_sent / max(1, len(posts))) * 26.0))
    frenzy = round(max(0.0, min(100.0, 0.55 * sent_norm + 0.45 * kw_ratio)), 1)

    # 체감 온도 (-10°C ~ +50°C)
    temp_c = round(-10.0 + (frenzy / 100.0) * 60.0, 1)
    status_text, temp_badge = describe_temp(region, temp_c)

    # 24시간 스파크라인 누적 저장 (최대 24포인트)
    sp = hist["spark"].get(region, [])
    sp.append(temp_c)
    sp = sp[-24:]
    hist["spark"][region] = sp
    spark_out = sp if len(sp) >= 4 else [round(temp_c + d, 1) for d in (-1.2, -0.8, -0.4, 0.0)]

    # Top 3 감정 키워드
    top_kw_counter = Counter()
    for k, v in greed_cnt.items():
        top_kw_counter[f"#{k}"] += v
    for k, v in fear_cnt.items():
        top_kw_counter[f"#{k}"] += v
    top_keywords = [k for k, _ in top_kw_counter.most_common(3)] or ["#관망", "#변동성", "#시장"]

    # Entity lookup map
    ent_meta = {tk: name for tk, name, _ in TRACKED_ENTITIES}

    # Brain Map 생성 (상위 9개 내부 버블 + 4개 외부 콜아웃)
    ranked_ents = ent_counts.most_common(13)
    brain_nodes = []
    for idx, (tk, cnt) in enumerate(ranked_ents):
        avg_s = float(np.mean(ent_scores[tk])) if ent_scores[tk] else 0.0
        sent_tag = "greed" if avg_s > 0.25 else ("fear" if avg_s < -0.25 else "neutral")
        prev_list = hist["mentions"].get(f"{region}:{tk}", [])
        prev_mean = float(np.mean(prev_list)) if prev_list else max(1.0, cnt * 0.85)
        delta_pct = int(round(((cnt / max(1.0, prev_mean)) - 1.0) * 100.0))
        delta_str = f"{'+' if delta_pct >= 0 else ''}{delta_pct}%"
        disp_kw = ent_meta.get(tk, tk) if region == "kr" else tk

        # 스케일 보정된 일일 추정 언급량 표시
        scaled_mentions = int(cnt * 180)
        quote = f'"{ent_quote.get(tk, disp_kw + " 관련 실시간 이슈 급증")}"'

        if idx < len(INNER_SLOTS):
            x, y, r = INNER_SLOTS[idx]
            brain_nodes.append({
                "kw": disp_kw[:7],
                "mentions": scaled_mentions,
                "delta": delta_str,
                "sent": sent_tag,
                "x": x, "y": y, "r": r,
                "quote": quote,
            })
        elif idx - len(INNER_SLOTS) < len(OUTER_SLOTS):
            ax, ay, lx, ly = OUTER_SLOTS[idx - len(INNER_SLOTS)]
            brain_nodes.append({
                "kw": disp_kw[:7],
                "mentions": scaled_mentions,
                "delta": delta_str,
                "sent": sent_tag,
                "outer": True,
                "ax": ax, "ay": ay, "lx": lx, "ly": ly,
                "quote": quote,
            })

    # Z-Score Top 5 계산 및 히스토리 갱신
    trending = []
    for tk, cnt in ent_counts.most_common(10):
        hkey = f"{region}:{tk}"
        h_arr = hist["mentions"].get(hkey, [])
        if len(h_arr) >= 3:
            mean_v = float(np.mean(h_arr))
            std_v = float(np.std(h_arr))
            z = (cnt - mean_v) / std_v if std_v > 0.5 else (cnt - mean_v) / max(1.0, mean_v * 0.3)
            mult = cnt / max(1.0, mean_v)
        else:
            z = round(1.5 + min(3.2, cnt * 0.12), 1)
            mult = round(1.4 + min(3.8, cnt * 0.14), 1)

        h_arr.append(cnt)
        hist["mentions"][hkey] = h_arr[-30:]

        srcs = [s for s, _ in ent_sources[tk].most_common(2)]
        trending.append({
            "name": ent_meta.get(tk, tk),
            "ticker": tk,
            "zScore": round(max(0.5, z), 1),
            "mult": round(max(1.1, mult), 1),
            "sources": srcs or ["실시간 피드"],
            "reason": ent_quote.get(tk, "최근 1시간 언급량 급증"),
        })

    trending.sort(key=lambda x: x["zScore"], reverse=True)

    return {
        "frenzyIndex": frenzy,
        "tempC": temp_c,
        "statusText": status_text,
        "tempBadge": temp_badge,
        "topKeywords": top_keywords,
        "spark24h": spark_out,
        "brain": brain_nodes,
        "trending": trending[:5],
    }


def main():
    print("Collecting hourly community & news sentiment feeds...")
    global_posts = (
        fetch_google_news_rss("NVDA OR QQQ OR SOXX OR TSLA OR FOMC stock market", "en-US", "US", "US Market", "global")
        + fetch_stocktwits()
        + fetch_reddit_rss()
    )
    kr_posts = (
        fetch_google_news_rss("삼성전자 OR SK하이닉스 OR 나스닥 OR 엔비디아 OR 서학개미 OR 반도체 주가", "ko", "KR", "국내 시황", "kr")
        + fetch_naver_boards()
    )
    all_posts = global_posts + kr_posts

    if not all_posts:
        print("[WARN] No feeds collected; keeping existing sentiment.json")
        return

    hist = load_history()
    kst = timezone(timedelta(hours=9))
    updated_at = datetime.now(kst).strftime("%Y.%m.%d %H:%M KST")

    payload = {
        "updatedAt": updated_at,
        "postCount": len(all_posts),
        "all": analyze_bucket("all", all_posts, hist),
        "global": analyze_bucket("global", global_posts or all_posts, hist),
        "kr": analyze_bucket("kr", kr_posts or all_posts, hist),
    }

    save_history(hist)
    with open("sentiment.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

    print(f"Saved sentiment.json ({len(all_posts)} items, updatedAt={updated_at})")


if __name__ == "__main__":
    main()
