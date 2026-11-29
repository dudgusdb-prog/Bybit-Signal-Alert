"""
ADA 점수 전략 백테스트 (OKX 무기한 선물 1h, ccxt)

[방향 점수]  ADA 4h 추세×2 + ADA 1h 추세 + BTC 4h 추세
            + 다이버전스(1h·4h, 각 ±2) + 1h RSI 극단(±1)
            → +4 이상이면 롱만, -4 이하면 숏만
[전략 A]    수정 전: 1h 종가가 가장 가까운 저항(롱)/지지(숏)를 넘으면 시장가 진입
[전략 B]    수정 후: A와 같되, 1h RSI가 극단(숏일 때 30 미만, 롱일 때 70 초과)이면
            추격하지 않고 1h EMA20까지 되돌림이 오면 지정가 진입 (최대 12시간 대기)
[청산]      손절 1 ATR(최소 0.3%) · +1.5%에서 절반, +3%에서 나머지 · 24시간 시간청산

환경변수 (모두 선택)
  DAYS=1825          백테스트 기간(일)
  COINS=ADA          거래 코인, 여러 개면 ADA,SOL  (BTC는 항상 기준으로 받음)
  RISK=0.02          거래당 계좌 위험 (2%)
  COMPOUND=0         1이면 복리, 0이면 항상 $1,000 기준으로 포지션 계산
  FEE_MAKER=0.0002 / FEE_TAKER=0.0005
  TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID
"""
import os
import time

import ccxt
import numpy as np
import pandas as pd
import requests

DAYS = int(os.environ.get("DAYS", "1825"))
COINS = [c.strip().upper() for c in os.environ.get("COINS", "ADA").split(",") if c.strip()]
REF = "BTC"
RISK = float(os.environ.get("RISK", "0.02"))
COMPOUND = os.environ.get("COMPOUND", "0") == "1"
FEE_MAKER = float(os.environ.get("FEE_MAKER", "0.0002"))
FEE_TAKER = float(os.environ.get("FEE_TAKER", "0.0005"))
MAX_LEV = 10.0          # 레버리지 상한
START_EQ = 1000.0

SCORE_TH = 4            # 방향 점수 기준
PULLBACK_WAIT = 12      # 되돌림 대기 (시간)
TP1, TP2 = 0.015, 0.03  # 1차(절반), 2차(나머지) 목표
SL_ATR, MIN_SL = 1.0, 0.003
TIME_STOP = 24          # 시간청산 (시간)
WARMUP = 24 * 60        # 지표 안정화용 앞 60일은 거래 안 함

H1 = 3600_000


def sym(c):
    return f"{c}/USDT:USDT"


# ═══════════════════════════ 데이터 ═══════════════════════════
def fetch_ohlcv(exchange, symbol, days):
    since = exchange.milliseconds() - (days + 60) * 24 * H1  # 안정화 60일 추가
    rows_all = []
    while True:
        rows = None
        for attempt in range(5):
            try:
                rows = exchange.fetch_ohlcv(symbol, timeframe="1h", since=since, limit=100)
                break
            except (ccxt.NetworkError, ccxt.ExchangeError) as e:
                if attempt == 4:
                    raise
                print(f"  {symbol} 재시도 {attempt + 1}: {e}")
                time.sleep(2 * (attempt + 1))
        if not rows:
            break
        rows_all.extend(rows)
        if rows[-1][0] <= since or len(rows) < 100:
            break
        since = rows[-1][0] + H1
        time.sleep(0.12)

    df = pd.DataFrame(rows_all, columns=["ts", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates("ts").sort_values("ts")
    df = df[df["ts"] + H1 <= exchange.milliseconds()].reset_index(drop=True)  # 진행 중인 봉 제외
    df["dt"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    print(f"{symbol}: {len(df)}봉 ({df['dt'].iloc[0]:%Y-%m-%d} ~ {df['dt'].iloc[-1]:%Y-%m-%d})")
    return df


def to_4h(df):
    g = df.set_index("dt").resample("4h")
    d4 = g.agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    return d4[g["close"].count() == 4].dropna()  # 1h봉 4개가 다 있는 4h봉만


# ═══════════════════════════ 지표 ═══════════════════════════
def ema(x, n):
    out = np.full(len(x), np.nan)
    if len(x) < n:
        return out
    e = x[:n].mean()
    out[n - 1] = e
    k = 2 / (n + 1)
    for i in range(n, len(x)):
        e = x[i] * k + e * (1 - k)
        out[i] = e
    return out


def rsi(c, n=14):
    out = np.full(len(c), np.nan)
    if len(c) <= n:
        return out
    d = np.diff(c)
    g, l = np.clip(d, 0, None), np.clip(-d, 0, None)
    ag, al = g[:n].mean(), l[:n].mean()
    f = lambda a, b: 100.0 if b == 0 else 100 - 100 / (1 + a / b)
    out[n] = f(ag, al)
    for i in range(n + 1, len(c)):
        ag = (ag * (n - 1) + g[i - 1]) / n
        al = (al * (n - 1) + l[i - 1]) / n
        out[i] = f(ag, al)
    return out


def atr(h, l, c, n=14):
    out = np.full(len(c), np.nan)
    if len(c) <= n:
        return out
    tr = np.maximum(h[1:] - l[1:], np.maximum(abs(h[1:] - c[:-1]), abs(l[1:] - c[:-1])))
    a = tr[:n].mean()
    out[n] = a
    for i in range(n + 1, len(c)):
        a = (a * (n - 1) + tr[i - 1]) / n
        out[i] = a
    return out


def pivots(v, kind, left, right):
    idx = []
    for i in range(left, len(v) - right):
        w = v[i - left:i + right + 1]
        if (kind == "low" and v[i] == w.min()) or (kind == "high" and v[i] == w.max()):
            if not idx or i - idx[-1] > 1:
                idx.append(i)
    return np.array(idx, dtype=int)


class TF:
    """한 타임프레임의 추세 점수·다이버전스·스윙 고저점. 시점 i에 확정된 정보만 사용."""

    def __init__(self, df):
        self.dt = df["dt"].to_numpy() if "dt" in df else df.index.to_numpy()
        self.o, self.h, self.l, self.c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
        self.e20, self.e50, self.e200 = ema(self.c, 20), ema(self.c, 50), ema(self.c, 200)
        self.rsi = rsi(self.c)
        self.atr = atr(self.h, self.l, self.c)
        self.pl3, self.ph3 = pivots(self.l, "low", 3, 3), pivots(self.h, "high", 3, 3)
        self.pl2, self.ph2 = pivots(self.l, "low", 2, 2), pivots(self.h, "high", 2, 2)
        self.score = np.array([self._trend(i) for i in range(len(self.c))])

    def _trend(self, i):
        if i < 55 or np.isnan(self.e50[i]) or np.isnan(self.atr[i]):
            return np.nan
        slope = (self.e20[i] - self.e20[i - 5]) / 5 / self.atr[i]  # ATR로 나눈 EMA20 기울기
        s = (1 if self.c[i] > self.e50[i] else -1) + (1 if self.e20[i] > self.e50[i] else -1)
        if not np.isnan(self.e200[i]):
            s += 1 if self.e50[i] > self.e200[i] else -1
        if abs(slope) >= 0.05:
            s += 1 if slope > 0 else -1
        return max(-3, min(3, round(s * 3 / 4)))

    @staticmethod
    def _recent(piv, i, right, lookback):
        hi = np.searchsorted(piv, i - right, side="right")  # 오른쪽 봉이 다 나온 피벗만
        lo = np.searchsorted(piv, i - lookback + 1, side="left")
        return piv[lo:hi]

    def divergence(self, i, lookback):
        d = 0
        pl = [k for k in self._recent(self.pl3, i, 3, lookback) if not np.isnan(self.rsi[k])]
        if len(pl) >= 2 and self.l[pl[-1]] < self.l[pl[-2]] and self.rsi[pl[-1]] > self.rsi[pl[-2]]:
            d += 1  # 상승 다이버전스
        ph = [k for k in self._recent(self.ph3, i, 3, lookback) if not np.isnan(self.rsi[k])]
        if len(ph) >= 2 and self.h[ph[-1]] > self.h[ph[-2]] and self.rsi[ph[-1]] < self.rsi[ph[-2]]:
            d -= 1  # 하락 다이버전스
        return d

    def swing(self, i, lookback):
        return (self.h[self._recent(self.ph2, i, 2, lookback - 2)],
                self.l[self._recent(self.pl2, i, 2, lookback - 2)])


def map_closed_4h(dt_1h, idx_4h):
    """1h봉이 마감된 시점에 이미 마감된 4h봉의 인덱스"""
    pos = {t: k for k, t in enumerate(idx_4h)}
    key = (pd.Series(dt_1h) + pd.Timedelta(hours=1)).dt.floor("4h") - pd.Timedelta(hours=4)
    return [pos.get(t) for t in key]


# ═══════════════════════════ 신호 ═══════════════════════════
def build_signals(df1, ref1):
    """한 코인의 신호. 반환: sig_a, sig_b, ent_b(지정가 체결가, NaN=종가 시장가), kind_b, score"""
    a1 = TF(df1)
    d4, r4 = to_4h(df1), to_4h(ref1)
    a4, b4 = TF(d4), TF(r4)
    m4, mb = map_closed_4h(df1["dt"], d4.index), map_closed_4h(df1["dt"], r4.index)

    n = len(df1)
    score, res, sup = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        k, kb = m4[i], mb[i]
        if k is None or kb is None or np.isnan(a1.score[i]) or np.isnan(a4.score[k]) or np.isnan(b4.score[kb]):
            continue
        s = a4.score[k] * 2 + a1.score[i] + b4.score[kb]
        s += a1.divergence(i, 48) * 2 + a4.divergence(k, 40) * 2
        r = a1.rsi[i]
        s += 1 if r < 30 else (-1 if r > 70 else 0)
        score[i] = s
        h1, l1 = a1.swing(i, 72)
        h4, l4 = a4.swing(k, 60)
        highs, lows = np.concatenate([h1, h4]), np.concatenate([l1, l4])
        above, below = highs[highs > a1.c[i] * 1.001], lows[lows < a1.c[i] * 0.999]
        res[i] = above.min() if len(above) else np.nan
        sup[i] = below.max() if len(below) else np.nan

    sig_a = np.zeros(n, dtype=np.int8)
    sig_b = np.zeros(n, dtype=np.int8)
    ent_b = np.full(n, np.nan)
    kind_b = np.array([""] * n, dtype=object)
    armed, exp = 0, -1

    for i in range(1, n):
        sp = score[i - 1]
        if armed:  # B: 되돌림 대기 주문
            same = not np.isnan(sp) and (sp >= SCORE_TH if armed > 0 else sp <= -SCORE_TH)
            if not same or i > exp:
                armed = 0
            else:
                lvl = a1.e20[i - 1]
                if (armed < 0 and a1.h[i] >= lvl) or (armed > 0 and a1.l[i] <= lvl):
                    sig_b[i] = armed
                    ent_b[i] = max(a1.o[i], lvl) if armed < 0 else min(a1.o[i], lvl)
                    kind_b[i] = "되돌림"
                    armed = 0

        s = score[i]
        if np.isnan(s) or np.isnan(sp):
            continue
        bias = 1 if s >= SCORE_TH else (-1 if s <= -SCORE_TH else 0)
        if bias == 0:
            continue
        lvl = res[i - 1] if bias > 0 else sup[i - 1]
        brk = not np.isnan(lvl) and ((bias > 0 and a1.c[i] > lvl) or (bias < 0 and a1.c[i] < lvl))
        if brk:
            sig_a[i] = bias
        extreme = (bias < 0 and a1.rsi[i] < 30) or (bias > 0 and a1.rsi[i] > 70)
        if extreme:
            if not armed and sig_b[i] == 0:
                armed, exp = bias, i + PULLBACK_WAIT
        elif brk and sig_b[i] == 0:
            sig_b[i], kind_b[i] = bias, "돌파"
            armed = 0

    kind_a = np.where(sig_a != 0, "돌파", "")
    return {"A": (sig_a, np.full(n, np.nan), kind_a), "B": (sig_b, ent_b, kind_b)}, score


# ═══════════════════════════ 시뮬레이션 ═══════════════════════════
def simulate(data, sigs, name):
    """data: {coin: (dt, o, h, l, c, atr)} 같은 시간축 / sigs: {coin: (sig, ent, kind)}"""
    coins = list(data)
    n = len(data[coins[0]][0])
    equity = peak = START_EQ
    max_dd = 0.0
    pos = {}
    trades = []

    def close(c, t, px, fee, why):
        nonlocal equity, peak, max_dd
        p = pos.pop(c)
        left = 0.5 if p["half"] else 1.0
        g = p["notional"] * left * (px - p["entry"]) / p["entry"] * p["side"]
        f = p["notional"] * left * fee
        equity += g - f
        net = g - f + p["part"] - p["efee"]
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak * 100)
        dt = data[c][0]
        trades.append({"전략": name, "코인": c, "진입": str(dt[p["t"]])[:16], "청산": str(dt[t])[:16],
                       "방향": "롱" if p["side"] > 0 else "숏", "유형": p["kind"],
                       "진입가": round(p["entry"], 6), "청산가": round(px, 6), "사유": why,
                       "손절폭%": round(p["sl_pct"] * 100, 3), "손익$": round(net, 2),
                       "R": round(net / p["risk_usd"], 3), "잔고$": round(equity, 2)})

    for t in range(WARMUP, n):
        for c in list(pos):
            _, o, h, l, cl, _ = data[c]
            p = pos[c]
            s = p["side"]
            p["bars"] += 1
            if (l[t] <= p["sl"]) if s > 0 else (h[t] >= p["sl"]):  # 손절 우선(보수적)
                close(c, t, p["sl"], FEE_TAKER, "손절")
                continue
            if not p["half"] and ((h[t] >= p["tp1"]) if s > 0 else (l[t] <= p["tp1"])):
                half = p["notional"] * 0.5
                g = half * (p["tp1"] - p["entry"]) / p["entry"] * s - half * FEE_MAKER
                equity += g
                p["part"], p["half"] = g, True
            if (h[t] >= p["tp2"]) if s > 0 else (l[t] <= p["tp2"]):
                close(c, t, p["tp2"], FEE_MAKER, "목표2")
            elif p["bars"] >= TIME_STOP:
                close(c, t, cl[t], FEE_TAKER, "시간")

        for c in coins:
            if c in pos:
                continue
            sig, ent, kind = sigs[c]
            if sig[t] == 0:
                continue
            _, o, h, l, cl, at = data[c]
            limit = not np.isnan(ent[t])
            px = ent[t] if limit else cl[t]
            sl_pct = max(SL_ATR * at[t] / px, MIN_SL)
            base = equity if COMPOUND else min(equity, START_EQ)
            if base <= 50:
                continue
            notional = min(base * RISK / sl_pct, base * MAX_LEV)
            efee = notional * (FEE_MAKER if limit else FEE_TAKER)
            equity -= efee
            s = int(sig[t])
            pos[c] = {"side": s, "entry": px, "notional": notional, "efee": efee, "t": t, "bars": 0,
                      "sl": px * (1 - s * sl_pct), "tp1": px * (1 + s * TP1), "tp2": px * (1 + s * TP2),
                      "half": False, "part": 0.0, "kind": kind[t], "sl_pct": sl_pct,
                      "risk_usd": notional * sl_pct}
            # 지정가가 봉 중간에 체결됐는데 같은 봉에서 손절가도 건드렸으면 손절 처리
            if limit and ((l[t] <= pos[c]["sl"]) if s > 0 else (h[t] >= pos[c]["sl"])):
                close(c, t, pos[c]["sl"], FEE_TAKER, "손절")

    return trades, equity, max_dd


# ═══════════════════════════ 리포트 ═══════════════════════════
def summarize(tr, final_eq=None, mdd=None):
    if tr.empty:
        return "거래 없음"
    w = tr[tr["손익$"] > 0]
    gl = -tr.loc[tr["손익$"] <= 0, "손익$"].sum()
    pf = w["손익$"].sum() / gl if gl > 0 else float("inf")
    s = f"{len(tr)}회 · 승률 {len(w) / len(tr) * 100:.1f}% · PF {pf:.2f} · 평균 {tr['R'].mean():+.2f}R"
    if final_eq is not None:
        s += f"\n   누적 {(final_eq / START_EQ - 1) * 100:+,.1f}% · MDD {mdd:.1f}%"
    return s


def report(results, period):
    L = [f"🧪 점수 전략 백테스트 · {', '.join(COINS)} ({period})",
         f"거래당 위험 {RISK * 100:.1f}% · {'복리' if COMPOUND else '단리($1,000 기준)'} · "
         f"수수료 M {FEE_MAKER * 100:.2f}% / T {FEE_TAKER * 100:.2f}%", ""]
    for name, (tr, eq, mdd) in results.items():
        L.append(f"▶ {name}")
        L.append("   " + summarize(tr, eq, mdd))
        if tr.empty:
            L.append("")
            continue
        for col in ("방향", "유형", "코인"):
            if tr[col].nunique() > 1:
                for v, g in tr.groupby(col):
                    L.append(f"   └ {v}: {summarize(g)}")
        L.append("   청산사유 " + " · ".join(f"{k} {v}" for k, v in tr["사유"].value_counts().items()))
        yl = []
        for y, g in tr.groupby(tr["청산"].str[:4]):
            start = g["잔고$"].iloc[0] - g["손익$"].iloc[0]
            yl.append(f"{y} {(g['잔고$'].iloc[-1] / start - 1) * 100:+.0f}%")
        L.append("   연도별 " + " | ".join(yl))
        L.append("")
    L.append("※ 펀딩비는 반영 안 됨. 과거 성적은 미래를 보장하지 않아요.")
    return "\n".join(L)


def send_telegram(text):
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("Telegram secrets not found.")
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    for k in range(0, len(text), 3900):
        requests.post(url, json={"chat_id": chat, "text": text[k:k + 3900]}, timeout=15)


def main():
    exchange = ccxt.okx({"enableRateLimit": True})
    raw = {c: fetch_ohlcv(exchange, sym(c), DAYS) for c in dict.fromkeys(COINS + [REF])}

    # 모든 코인을 같은 시간축으로 맞춤
    common = sorted(set.intersection(*(set(raw[c]["dt"]) for c in raw)))
    raw = {c: df[df["dt"].isin(common)].reset_index(drop=True) for c, df in raw.items()}
    if len(common) <= WARMUP + 100:
        raise SystemExit(f"데이터가 부족해요 ({len(common)}봉)")

    data, sig_by = {}, {"A": {}, "B": {}}
    for c in COINS:
        df = raw[c]
        sigs, _ = build_signals(df, raw[REF])
        h, l, cl = (df[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
        data[c] = (df["dt"].dt.strftime("%Y-%m-%d %H:%M").to_numpy(), df["open"].to_numpy(dtype=float),
                   h, l, cl, atr(h, l, cl))
        for k in ("A", "B"):
            sig_by[k][c] = sigs[k]

    results = {}
    for k, name in (("A", "A 수정 전 (돌파만)"), ("B", "B 수정 후 (RSI 극단 → 되돌림)")):
        tr, eq, mdd = simulate(data, sig_by[k], k)
        results[name] = (pd.DataFrame(tr), eq, mdd)

    all_tr = pd.concat([v[0] for v in results.values()], ignore_index=True)
    if not all_tr.empty:
        all_tr.to_csv("backtest_trades.csv", index=False, encoding="utf-8-sig")

    period = f"{str(common[WARMUP])[:10]} ~ {str(common[-1])[:10]}"
    msg = report(results, period)
    print(msg)
    send_telegram(msg)


if __name__ == "__main__":
    main()
