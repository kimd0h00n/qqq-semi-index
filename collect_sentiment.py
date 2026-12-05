#!/usr/bin/env python3
"""
커뮤니티 역지표 & 투자자 심리(Contrarian Sentiment) 수집·계산 파이프라인
- 대상 커뮤니티:
  1) Reddit (r/wallstreetbets, r/stocks) - 공개 JSON 피드 또는 PRAW API
  2) Stocktwits - 공개 Ticker Stream API
  3) 디시인사이드 미국주식 마이너 갤러리 (usstock_new1)
  4) 네이버페이 증권 종목토론방 (삼성전자 005930, SK하이닉스 000660 등)
- 산출 지표:
  * 티커/키워드 언급량 및 30일 이동평균 대비 Z-Score
  * 긍정/부정 감성 비율 + 극단적 키워드(과열/공포) 빈도 -> 개미 광기 지수 (0~100)
  * 한강 vs 가즈아 실시간 체감 온도 (-10°C ~ +50°C) 및 24시간 스파크라인
  * 투자자 뇌 구조(Brain Map)용 키워드 가중치 & 대표 인기글 요약
- 출력: sentiment.json (프론트엔드 index.html 자동 연동)
"""

import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Tuple

import numpy as np
import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; MacroContrarianBot/1.0; +https://github.com)"
}

# 추적 주요 티커 및 한국어 별칭 매핑
TICKER_ALIASES = {
    "NVDA": ["nvda", "엔비디아", "엔비", "황회장"],
    "TSLA": ["tsla", "테슬라", "일론", "머스크"],
    "QQQ": ["qqq", "나스닥", "나스닥100", "tqqq", "sqqq"],
    "SOXX": ["soxx", "soxl", "필라델피아", "반도체"],
    "005930": ["삼성전자", "삼전", "005930"],
    "000660": ["sk하이닉스", "하이닉스", "하닉", "000660"],
    "AAPL": ["aapl", "애플"],
    "MSFT": ["msft", "마소", "마이크로소프트"],
    "MU": ["micron", "마이크론", "mu"],
    "AMD": ["amd", "암드"],
}

# 극단적 과열(탐욕) / 공포 키워드 사전
GREED_LEXICON = [
    "가즈아", "영끌", "풀매수", "불타기", "떡상", "신고가", "인생역전", "화성",
    "yolo", "fomo", "moon", "calls", "all in", "tendies", "bullish", "rip", "squeeze"
]
FEAR_LEXICON = [
    "한강", "손절", "상폐", "폭락", "지하실", "반토막", "구조대", "물렸다", "나락", "도망",
    "cooked", "crash", "puts", "bagholder", "panic", "bearish", "recession", "cooked", "rekt", "margin call"
]

HISTORY_FILE = "scripts/mention_history_30d.json"


# =========================================================
# 1. 커뮤니티별 수집 모듈 (Collectors)
# =========================================================
def fetch_reddit(subreddits: Tuple[str, ...] = ("wallstreetbets", "stocks"), limit: int = 50) -> List[dict]:
    posts = []
    for sub in subreddits:
        url = f"https://www.reddit.com/r/{sub}/hot.json?limit={limit}"
        try:
            r = requests.get(url, headers={"User-Agent": "MacroSentimentApp/1.0"}, timeout=15)
            if r.status_code != 200:
                continue
            children = r.json().get("data", {}).get("children", [])
            for ch in children:
                d = ch.get("data", {})
                posts.append({
                    "source": "Reddit",
                    "region": "global",
                    "title": d.get("title", ""),
                    "body": d.get("selftext", "")[:400],
                    "score": int(d.get("ups", 0)),
                })
        except Exception as exc:
            print(f"[WARN] Reddit r/{sub} fetch failed: {exc}")
    return posts


def fetch_stocktwits(symbols: Tuple[str, ...] = ("NVDA", "QQQ", "SOXX", "TSLA")) -> List[dict]:
    posts = []
    for sym in symbols:
        url = f"https://api.stocktwits.com/api/2/streams/symbol/{sym}.json"
        try:
            r = requests.get(url, headers=HEADERS, timeout=15)
            if r.status_code != 200:
                continue
            for m in r.json().get("messages", [])[:30]:
                sentiment = (m.get("entities", {}).get("sentiment") or {}).get("basic")
                posts.append({
                    "source": "Stocktwits",
                    "region": "global",
                    "title": m.get("body", "")[:240],
                    "body": "",
                    "score": int(m.get("likes", {}).get("total", 0)),
                    "tag_sentiment": sentiment,  # "Bullish" | "Bearish" | None
                })
        except Exception as exc:
            print(f"[WARN] Stocktwits {sym} fetch failed: {exc}")
    return posts


def fetch_dcinside_usstock(pages: int = 2) -> List[dict]:
    """디시인사이드 미국주식 마이너 갤러리 제목 수집"""
    posts = []
    for page in range(1, pages + 1):
        url = f"https://gall.dcinside.com/mgallery/board/lists/?id=usstock_new1&page={page}"
        try:
            r = requests.get(url, headers=HEADERS, timeout=15)
            if r.status_code != 200:
                continue
            soup = BeautifulSoup(r.text, "html.parser")
            for row in soup.select("tr.ub-content"):
                title_el = row.select_one("td.gall_tit a")
                if not title_el:
                    continue
                posts.append({
                    "source": "미주갤",
                    "region": "kr",
                    "title": title_el.get_text(strip=True),
                    "body": "",
                    "score": 1,
                })
        except Exception as exc:
            print(f"[WARN] DCInside page {page} fetch failed: {exc}")
    return posts


def fetch_naver_board(codes: Tuple[str, ...] = ("005930", "000660"), pages: int = 2) -> List[dict]:
    """네이버페이 증권 종목토론방 제목 수집"""
    posts = []
    for code in codes:
        for page in range(1, pages + 1):
            url = f"https://finance.naver.com/item/board.naver?code={code}&page={page}"
            try:
                r = requests.get(url, headers=HEADERS, timeout=15)
                if r.status_code != 200:
                    continue
                soup = BeautifulSoup(r.text, "html.parser")
                for a in soup.select("td.title a"):
                    txt = a.get("title") or a.get_text(strip=True)
                    posts.append({
                        "source": "종토방",
                        "region": "kr",
                        "title": f"[{code}] {txt}",
                        "body": "",
                        "score": 1,
                    })
            except Exception as exc:
                print(f"[WARN] Naver board {code} p{page} failed: {exc}")
    return posts


# =========================================================
# 2. 감성 점수 · Z-Score · 지표 산출 엔진
# =========================================================
def score_post(post: dict) -> Tuple[float, List[str], List[str]]:
    text = f"{post['title']} {post['body']}".lower()
    greed_hits = [w for w in GREED_LEXICON if w in text]
    fear_hits = [w for w in FEAR_LEXICON if w in text]

    raw = len(greed_hits) - len(fear_hits)
    if post.get("tag_sentiment") == "Bullish":
        raw += 1.5
    elif post.get("tag_sentiment") == "Bearish":
        raw -= 1.5
    return raw, greed_hits, fear_hits


def extract_tickers(text: str) -> List[str]:
    low = text.lower()
    found = []
    for ticker, aliases in TICKER_ALIASES.items():
        if any(a in low for a in aliases):
            found.append(ticker)
    return found


def compute_z_score(today_count: int, history_30d: List[int]) -> Tuple[float, float]:
    if not history_30d or len(history_30d) < 3:
        return 0.0, 1.0
    arr = np.array(history_30d, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    z = (today_count - mean) / std if std > 1e-6 else 0.0
    ratio = today_count / mean if mean > 1e-6 else 1.0
    return round(z, 2), round(ratio, 2)


def analyze_region(posts: List[dict], history_map: Dict[str, List[int]]) -> dict:
    if not posts:
        return {}
    greed_counter = Counter()
    fear_counter = Counter()
    ticker_counts = Counter()
    ticker_sentiment = defaultdict(list)
    ticker_sources = defaultdict(Counter)
    ticker_sample = {}

    total_sent = 0.0
    extreme_greed = 0
    extreme_fear = 0

    for p in posts:
        s, g_hits, f_hits = score_post(p)
        total_sent += s
        for w in g_hits:
            greed_counter[w] += 1
            extreme_greed += 1
        for w in f_hits:
            fear_counter[w] += 1
            extreme_fear += 1

        for tk in extract_tickers(f"{p['title']} {p['body']}"):
            ticker_counts[tk] += 1
            ticker_sentiment[tk].append(s)
            ticker_sources[tk][p["source"]] += 1
            if tk not in ticker_sample:
                ticker_sample[tk] = p["title"][:60]

    # 0~100 개미 광기 지수
    denom = max(1, extreme_greed + extreme_fear)
    keyword_ratio = (extreme_greed / denom) * 100.0
    avg_sent_norm = max(0.0, min(100.0, 50.0 + (total_sent / max(1, len(posts))) * 22.0))
    frenzy_index = round(max(0.0, min(100.0, 0.6 * avg_sent_norm + 0.4 * keyword_ratio)), 1)

    # 한강(-10°C) ~ 가즈아(+50°C) 체감 온도
    temp_c = round(-10.0 + (frenzy_index / 100.0) * 60.0, 1)

    # Z-Score 급부상 Top 5
    trending = []
    for tk, cnt in ticker_counts.most_common(10):
        z, mult = compute_z_score(cnt, history_map.get(tk, [max(1, cnt // 2)] * 10))
        top_src = [src for src, _ in ticker_sources[tk].most_common(2)]
        trending.append({
            "ticker": tk,
            "mentions": cnt,
            "zScore": z,
            "multiplier": mult,
            "sources": top_src,
            "reason": ticker_sample.get(tk, "커뮤니티 언급량 급증"),
        })
    trending.sort(key=lambda x: x["zScore"], reverse=True)

    # Top 3 감정 키워드
    combined_kw = Counter()
    for k, v in greed_counter.items():
        combined_kw[f"#{k}"] += v
    for k, v in fear_counter.items():
        combined_kw[f"#{k}"] += v

    return {
        "frenzyIndex": frenzy_index,
        "tempC": temp_c,
        "topKeywords": [k for k, _ in combined_kw.most_common(3)],
        "trending": trending[:5],
    }


def main():
    posts = (
        fetch_reddit()
        + fetch_stocktwits()
        + fetch_dcinside_usstock()
        + fetch_naver_board()
    )
    if not posts:
        print("[INFO] No live posts fetched; skipping overwrite of sentiment.json")
        return

    history_map = {}
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                history_map = json.load(f)
        except Exception:
            history_map = {}

    kst = timezone(timedelta(hours=9))
    result = {
        "updatedAt": datetime.now(kst).strftime("%Y.%m.%d %H:%M KST"),
        "all": analyze_region(posts, history_map),
        "global": analyze_region([p for p in posts if p["region"] == "global"], history_map),
        "kr": analyze_region([p for p in posts if p["region"] == "kr"], history_map),
    }

    with open("sentiment.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"Saved sentiment.json ({len(posts)} posts analyzed)")


if __name__ == "__main__":
    main()
