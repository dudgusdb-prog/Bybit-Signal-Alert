"""
디지털 상품 아이템 탐색: 수요는 많은데 경쟁은 적은 키워드 찾기 (네이버 공식 API)

수요  : 네이버 데이터랩 검색어 트렌드 (최근 3개월 평균, 기준 키워드=100으로 환산)
추세  : 최근 3개월 평균 ÷ 그 전 9개월 평균
경쟁  : 네이버 쇼핑 검색 결과 수(파는 사람) + 블로그 검색 결과 수(정보 공급량)
기회점수 = 수요 × 추세(0.5~2로 제한) ÷ log10(쇼핑 결과 수 + 10)

키워드 목록 : 아래 KEYWORDS
필요한 Secrets : NAVER_CLIENT_ID, NAVER_CLIENT_SECRET (developers.naver.com 에서 발급,
                 사용 API에 '데이터랩(검색어트렌드)'와 '검색' 둘 다 추가)
선택 : TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID (기존 것 그대로), ANCHOR=가계부
"""
import csv
import math
import os
import time
from datetime import date, timedelta

import requests

CID = os.environ.get("NAVER_CLIENT_ID", "")
CSEC = os.environ.get("NAVER_CLIENT_SECRET", "")
ANCHOR = os.environ.get("ANCHOR", "가계부")  # 모든 묶음에 넣어 비교 기준으로 쓰는 키워드
HEAD = {"X-Naver-Client-Id": CID, "X-Naver-Client-Secret": CSEC}
OUT = "backtest_trades.csv"  # 기존 워크플로가 이 이름으로 결과 파일을 저장해요

# ▼ 분석할 키워드: 자유롭게 추가·삭제하세요
KEYWORDS = [
    "결혼 예산표",
    "자취 가계부",
    "연말정산 체크리스트",
    "종합소득세 신고 방법",
    "이사 체크리스트",
    "이력서 양식",
    "자기소개서 예시",
    "업무일지 양식",
    "회의록 양식",
    "노션 템플릿",
    "엑셀 자동화",
    "챗gpt 프롬프트",
    "블로그 자동화",
    "상세페이지 만들기",
    "스마트스토어 상품명",
    "리뷰 답글",
    "알바 근로계약서",
    "메뉴판 만들기",
    "유아 활동지",
    "한글 워크시트",
    "육아 일기",
    "굿노트 다이어리",
    "습관 트래커",
    "공부 플래너",
    "자격증 공부법",
    "노견 케어",
    "강아지 건강기록",
    "키오스크 사용법",
    "스마트폰 사용법",
]



def load_keywords():
    out = []
    for k in KEYWORDS:
        k = k.strip()
        if k and k != ANCHOR and k not in out:
            out.append(k)
    return out


def call(method, url, **kw):
    for attempt in range(4):
        r = requests.request(method, url, headers=HEAD, timeout=20, **kw)
        if r.status_code == 429:
            time.sleep(2 + attempt * 3)
            continue
        r.raise_for_status()
        return r.json()
    r.raise_for_status()


def trend(keywords):
    """키워드별 월간 상대 검색량. 기준 키워드 합계 = 100 으로 환산"""
    end = date.today().replace(day=1) - timedelta(days=1)          # 지난달 말일
    start = (end.replace(day=1) - timedelta(days=330)).replace(day=1)  # 12개월
    res = {}
    for i in range(0, len(keywords), 4):                           # 한 번에 5개(기준 1 + 4)
        batch = [ANCHOR] + keywords[i:i + 4]
        body = {"startDate": start.isoformat(), "endDate": end.isoformat(), "timeUnit": "month",
                "keywordGroups": [{"groupName": k, "keywords": [k]} for k in batch]}
        data = call("POST", "https://openapi.naver.com/v1/datalab/search", json=body)
        series = {g["title"]: [p["ratio"] for p in g["data"]] for g in data["results"]}
        base = sum(series.get(ANCHOR, [])) or 1e-9
        for k in batch[1:]:
            s = series.get(k, [])
            s = [0.0] * (12 - len(s)) + s                          # 검색량 없는 달은 0
            recent, prev = s[-3:], s[:-3]
            res[k] = {
                "demand": sum(recent) / 3 / (base / 12) * 100,
                "trend": (sum(recent) / 3) / (sum(prev) / len(prev)) if sum(prev) > 0 else 2.0,
            }
        time.sleep(0.2)
    return res


def total(kind, q):
    data = call("GET", f"https://openapi.naver.com/v1/search/{kind}.json",
                params={"query": q, "display": 1})
    return int(data.get("total", 0))


def send_telegram(text):
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print(text)
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    for k in range(0, len(text), 3900):
        requests.post(url, json={"chat_id": chat, "text": text[k:k + 3900]}, timeout=15)


def main():
    if not CID or not CSEC:
        raise SystemExit("NAVER_CLIENT_ID / NAVER_CLIENT_SECRET 가 Secrets 에 없습니다.")
    kws = load_keywords()
    tr = trend(kws)
    rows = []
    for k in kws:
        shop, blog = total("shop", k), total("blog", k)
        d, t = tr[k]["demand"], tr[k]["trend"]
        score = d * min(max(t, 0.5), 2.0) / math.log10(shop + 10)
        rows.append({"keyword": k, "score": round(score, 2), "demand": round(d, 1),
                     "trend": round(t, 2), "shop": shop, "blog": blog})
        time.sleep(0.1)
    rows.sort(key=lambda r: r["score"], reverse=True)

    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = [f"🔎 키워드 기회 순위 ({date.today()}, 기준 '{ANCHOR}'=100)",
             "점수 · 수요 · 추세 · 쇼핑상품수 · 블로그글수", ""]
    for i, r in enumerate(rows[:15], 1):
        arrow = "📈" if r["trend"] >= 1.2 else ("📉" if r["trend"] <= 0.8 else "➖")
        lines.append(f"{i}) {r['keyword']}  {r['score']}\n"
                     f"   수요 {r['demand']} · {arrow}{r['trend']} · 쇼핑 {r['shop']:,} · 블로그 {r['blog']:,}")
    lines.append(f"\n전체 {len(rows)}개 결과는 Actions 실행 화면의 backtest-results 파일에 있어요.")
    send_telegram("\n".join(lines))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        send_telegram(f"⚠️ 키워드 분석 실패\n{type(e).__name__}: {e}")
        raise
