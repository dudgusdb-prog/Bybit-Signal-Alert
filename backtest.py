"""
ADA 전략 탐색 백테스트 (OKX 무기한 선물 1h, ccxt)

목표 조건 (앞 기간·뒤 기간 각각 만족해야 통과)
  · 승률 60% 이상
  · 수수료 포함 PF(총이익/총손실) 1 초과
  · 하루 평균 1회 이상 거래
  · 롱·숏 모두 진입 (각각 전체의 20% 이상)

진입 방식 (모두 롱·숏 양방향, 1h 종가 시장가 진입)
  ① 눌림목  : 4h·1h 추세 방향으로, 1h 저가(고가)가 EMA20 - k×ATR (EMA20 + k×ATR)까지 내려오면(올라오면)
  ② 평균회귀: 볼린저밴드 밖으로 마감 + RSI 과매도/과매수면 반대로 (ADX로 횡보장만 고르는 옵션)
  ③ 돌파    : 4h·1h 추세 방향으로 최근 N시간 고점(저점) 돌파
청산: 익절 TP×ATR (지정가), 손절 SL×ATR (최소 0.3%), 시간청산
      같은 봉에서 익절·손절 둘 다 닿으면 손절로 처리 (보수적)

앞 기간(2021~2024)으로 고르고, 뒤 기간(2025~)에서도 조건을 지키는지 확인합니다.

환경변수 (선택)
  DAYS=1825  COIN=ADA  RISK=0.02  SPLIT=2025-01-01
  FEE_MAKER=0.0002  FEE_TAKER=0.0005
  TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID
"""
import itertools
import os
import time

import ccxt
import numpy as np
import pandas as pd
import requests
from numpy.lib.stride_tricks import sliding_window_view

DAYS = int(os.environ.get("DAYS", "1825"))
COIN = os.environ.get("COIN", "ADA").upper()
REF = "BTC"
RISK = float(os.environ.get("RISK", "0.02"))
SPLIT = pd.Timestamp(os.environ.get("SPLIT", "2025-01-01"))
SPLIT_MS = int((SPLIT - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1))  # 시간대 비교 없이 숫자로
FEE_MAKER = float(os.environ.get("FEE_MAKER", "0.0002"))
FEE_TAKER = float(os.environ.get("FEE_TAKER", "0.0005"))

MIN_WIN, MIN_PF, MIN_PER_DAY, MIN_SIDE = 60.0, 1.0, 1.0, 0.20
MIN_SL = 0.003
WARMUP = 24 * 60
MAX_HOLD = 48

TP_LIST = [0.5, 0.75, 1.0, 1.5, 2.0]
SL_LIST = [1.0, 1.5, 2.0, 2.5]
HOLD_LIST = [12, 24, 48]

H1 = 3600_000


# ═══════════════════════════ 데이터 ═══════════════════════════
def fetch_ohlcv(exchange, symbol, days):
    since = exchange.milliseconds() - (days + 60) * 24 * H1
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
    if not rows_all:
        raise RuntimeError(f"{symbol}: OKX에서 받은 데이터가 없어요")
    df = pd.DataFrame(rows_all, columns=["ts", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates("ts").sort_values("ts")
    df = df[df["ts"] + H1 <= exchange.milliseconds()].reset_index(drop=True)
    df["dt"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    print(f"{symbol}: {len(df)}봉 ({df['dt'].iloc[0]:%Y-%m-%d} ~ {df['dt'].iloc[-1]:%Y-%m-%d})")
    return df


# ═══════════════════════════ 지표 ═══════════════════════════
def wilder(s, n):
    return s.ewm(alpha=1 / n, adjust=False).mean()


def add_features(df):
    c, h, l = df["close"], df["high"], df["low"]
    df["e20"] = c.ewm(span=20, adjust=False).mean()
    df["e50"] = c.ewm(span=50, adjust=False).mean()
    d = c.diff()
    df["rsi"] = 100 - 100 / (1 + wilder(d.clip(lower=0), 14) / wilder(-d.clip(upper=0), 14).replace(0, np.nan))
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = wilder(tr, 14)
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    pdi, mdi = 100 * wilder(pdm, 14) / df["atr"], 100 * wilder(mdm, 14) / df["atr"]
    df["adx"] = wilder(100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan), 14)
    m, sd = c.rolling(20).mean(), c.rolling(20).std()
    for k in (2.0, 2.5):
        df[f"bb_up{k}"], df[f"bb_lo{k}"] = m + k * sd, m - k * sd
    for n in (24, 48):
        df[f"hh{n}"] = h.rolling(n).max().shift(1)  # 직전 N봉 (현재 봉 제외)
        df[f"ll{n}"] = l.rolling(n).min().shift(1)
    return df


def add_4h(df, src, prefix):
    """마감된 4h봉의 종가·EMA50을 1h에 붙임 (미래 데이터 없음)"""
    g = src.set_index("dt").resample("4h")
    d4 = g.agg({"close": "last"})[g["close"].count() == 4].dropna()
    d4[f"{prefix}e50"] = d4["close"].ewm(span=50, adjust=False).mean()
    d4 = d4.rename(columns={"close": f"{prefix}c"})
    d4.index = d4.index + pd.Timedelta(hours=4)  # 4h봉이 마감되는 시각부터 사용
    key = df["dt"] + pd.Timedelta(hours=1)       # 1h봉이 마감되는 시각 기준
    m = pd.merge_asof(pd.DataFrame({"k": key}), d4.reset_index().rename(columns={"dt": "k"}),
                      on="k", direction="backward")
    df[f"{prefix}c"], df[f"{prefix}e50"] = m[f"{prefix}c"].to_numpy(), m[f"{prefix}e50"].to_numpy()
    return df


# ═══════════════════════════ 진입 신호 ═══════════════════════════
def entry_signals(df):
    """{이름: 방향 배열(+1 롱, -1 숏, 0 없음)}"""
    up = (df["c4"] > df["e504"]) & (df["e20"] > df["e50"])
    dn = (df["c4"] < df["e504"]) & (df["e20"] < df["e50"])
    bup, bdn = df["bc4"] > df["be504"], df["bc4"] < df["be504"]
    bull, bear = df["close"] > df["open"], df["close"] < df["open"]
    out = {}

    for k, candle, btc in itertools.product((0.0, 0.5, 1.0), (False, True), (False, True)):
        L = up & (df["low"] <= df["e20"] - k * df["atr"])
        S = dn & (df["high"] >= df["e20"] + k * df["atr"])
        if candle:
            L, S = L & bull, S & bear
        if btc:
            L, S = L & bup, S & bdn
        name = f"눌림목 k{k}" + (" 캔들확인" if candle else "") + (" BTC동조" if btc else "")
        out[name] = combine(L, S)

    for adx, rsi_lo, band in itertools.product((None, 20, 25), (30, 35), (2.0, 2.5)):
        L = (df["close"] < df[f"bb_lo{band}"]) & (df["rsi"] < rsi_lo)
        S = (df["close"] > df[f"bb_up{band}"]) & (df["rsi"] > 100 - rsi_lo)
        if adx:
            L, S = L & (df["adx"] < adx), S & (df["adx"] < adx)
        name = f"평균회귀 BB{band} RSI{rsi_lo}/{100 - rsi_lo}" + (f" ADX<{adx}" if adx else "")
        out[name] = combine(L, S)

    for n, btc in itertools.product((24, 48), (False, True)):
        L = up & (df["close"] > df[f"hh{n}"])
        S = dn & (df["close"] < df[f"ll{n}"])
        if btc:
            L, S = L & bup, S & bdn
        out[f"돌파 {n}h" + (" BTC동조" if btc else "")] = combine(L, S)
    return out


def combine(L, S):
    L, S = L.fillna(False).to_numpy(), S.fillna(False).to_numpy()
    return np.where(L & ~S, 1, np.where(S & ~L, -1, 0)).astype(np.int8)


# ═══════════════════════════ 시뮬레이션 ═══════════════════════════
def first_true(mask):
    """행마다 처음 True인 열 위치, 없으면 열 개수"""
    has = mask.any(axis=1)
    return np.where(has, mask.argmax(axis=1), mask.shape[1])


def evaluate(df, sig, Hw, Lw, Cw, valid_to):
    """한 진입 방식에 대해 모든 익절/손절/보유시간 조합의 거래 결과"""
    idx = np.nonzero(sig[:valid_to])[0]
    idx = idx[idx >= WARMUP]
    if len(idx) == 0:
        return {}
    d = sig[idx].astype(float)
    entry = df["close"].to_numpy()[idx]
    a = df["atr"].to_numpy()[idx]
    H, L, C = Hw[idx], Lw[idx], Cw[idx]
    longm = d > 0
    res = {}
    for tp, sl in itertools.product(TP_LIST, SL_LIST):
        sl_dist = np.maximum(sl * a, MIN_SL * entry)
        tp_px, sl_px = entry + d * tp * a, entry - d * sl_dist
        tp_hit = np.where(longm[:, None], H >= tp_px[:, None], L <= tp_px[:, None])
        sl_hit = np.where(longm[:, None], L <= sl_px[:, None], H >= sl_px[:, None])
        for hold in HOLD_LIST:
            ft, fs = first_true(tp_hit[:, :hold]), first_true(sl_hit[:, :hold])
            is_sl = (fs <= ft) & (fs < hold)
            is_tp = ~is_sl & (ft < hold)
            k = np.where(is_sl, fs, np.where(is_tp, ft, hold - 1))
            px = np.where(is_sl, sl_px, np.where(is_tp, tp_px, C[np.arange(len(idx)), hold - 1]))
            fee = FEE_TAKER + np.where(is_tp, FEE_MAKER, FEE_TAKER)
            ret = d * (px - entry) / entry - fee
            r = ret / (sl_dist / entry)
            exit_bar = idx + 1 + k
            # 한 번에 한 포지션만: 앞 거래가 끝난 다음 봉부터 진입
            keep, free = [], -1
            for j in range(len(idx)):
                if idx[j] > free:
                    keep.append(j)
                    free = exit_bar[j]
            keep = np.array(keep)
            res[(tp, sl, hold)] = pd.DataFrame({
                "i": idx[keep], "dir": d[keep].astype(int), "R": r[keep],
                "why": np.where(is_sl, "손절", np.where(is_tp, "익절", "시간"))[keep]})
    return res


def stats(tr, days):
    if len(tr) == 0:
        return {"n": 0, "per_day": 0, "win": 0, "pf": 0, "avgR": 0, "long": 0, "short": 0,
                "ret": 0, "mdd": 0}
    R = tr["R"].to_numpy()
    gl = -R[R <= 0].sum()
    eq = 1 + np.cumsum(R * RISK)  # 단리, 거래당 계좌 위험 RISK
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    return {"n": len(R), "per_day": len(R) / days, "win": (R > 0).mean() * 100,
            "pf": R[R > 0].sum() / gl if gl > 0 else 99.0, "avgR": R.mean(),
            "long": (tr["dir"] > 0).mean(), "short": (tr["dir"] < 0).mean(),
            "ret": (eq[-1] - 1) * 100, "mdd": min(((peak - eq) / peak).max() * 100, 100.0)}


def passes(s):
    return (s["win"] >= MIN_WIN and s["pf"] > MIN_PF and s["per_day"] >= MIN_PER_DAY
            and s["long"] >= MIN_SIDE and s["short"] >= MIN_SIDE)


# ═══════════════════════════ 메인 ═══════════════════════════
def send_telegram(text):
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("Telegram secrets not found.")
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    for k in range(0, len(text), 3900):
        requests.post(url, json={"chat_id": chat, "text": text[k:k + 3900]}, timeout=15)


def line(rank, row):
    a, b, t = row["is"], row["oos"], row["all"]
    return (f"{rank}) {row['entry']} | TP {row['tp']} / SL {row['sl']} ATR · 최대 {row['hold']}h\n"
            f"   전체 {t['n']}회({t['per_day']:.1f}/일) 승률 {t['win']:.0f}% PF {t['pf']:.2f} "
            f"{t['avgR']:+.2f}R · 누적 {t['ret']:+.0f}% MDD {t['mdd']:.0f}%\n"
            f"   앞 {a['win']:.0f}%/PF {a['pf']:.2f}/{a['per_day']:.1f}일 · "
            f"뒤 {b['win']:.0f}%/PF {b['pf']:.2f}/{b['per_day']:.1f}일 · 롱 {t['long'] * 100:.0f}% 숏 {t['short'] * 100:.0f}%")


def main():
    t0 = time.time()
    ex = ccxt.okx({"enableRateLimit": True})
    raw = {c: fetch_ohlcv(ex, f"{c}/USDT:USDT", DAYS) for c in dict.fromkeys([COIN, REF])}
    common = set(raw[COIN]["dt"]) & set(raw[REF]["dt"])
    df = raw[COIN][raw[COIN]["dt"].isin(common)].reset_index(drop=True)
    ref = raw[REF][raw[REF]["dt"].isin(common)].reset_index(drop=True)
    print(f"공통 구간: {len(df)}봉")
    if len(df) <= WARMUP + MAX_HOLD + 100:
        raise RuntimeError(f"데이터 부족: {COIN}·BTC 공통 구간이 {len(df)}봉뿐이에요 "
                           f"(ADA {len(raw[COIN])}봉, BTC {len(raw[REF])}봉)")

    print("지표 계산 중...")
    df = add_features(df)
    df = add_4h(df, df, "a")
    df["c4"], df["e504"] = df.pop("ac"), df.pop("ae50")
    df = add_4h(df, ref, "b")
    df["bc4"], df["be504"] = df.pop("bc"), df.pop("be50")

    n = len(df)
    pad = lambda x: np.concatenate([x, np.full(MAX_HOLD, np.nan)])
    Hw = sliding_window_view(pad(df["high"].to_numpy()[1:]), MAX_HOLD)
    Lw = sliding_window_view(pad(df["low"].to_numpy()[1:]), MAX_HOLD)
    Cw = sliding_window_view(pad(df["close"].to_numpy()[1:]), MAX_HOLD)
    valid_to = n - MAX_HOLD - 1

    dts = df["dt"]
    split_i = int((df["ts"].to_numpy() < SPLIT_MS).sum())
    days_all = (dts.iloc[valid_to] - dts.iloc[WARMUP]).total_seconds() / 86400
    days_is = (dts.iloc[min(split_i, valid_to)] - dts.iloc[WARMUP]).total_seconds() / 86400
    days_oos = max(days_all - days_is, 1)

    rows, best_trades = [], {}
    for name, sig in entry_signals(df).items():
        for (tp, sl, hold), tr in evaluate(df, sig, Hw, Lw, Cw, valid_to).items():
            row = {"entry": name, "tp": tp, "sl": sl, "hold": hold,
                   "all": stats(tr, days_all), "is": stats(tr[tr["i"] < split_i], days_is),
                   "oos": stats(tr[tr["i"] >= split_i], days_oos)}
            row["pass"] = passes(row["is"]) and passes(row["oos"])
            rows.append(row)
            best_trades[(name, tp, sl, hold)] = tr

    # 전체 결과 CSV
    flat = []
    for r in rows:
        f = {"진입": r["entry"], "TP_ATR": r["tp"], "SL_ATR": r["sl"], "최대보유h": r["hold"], "통과": r["pass"]}
        for p in ("all", "is", "oos"):
            for k, v in r[p].items():
                f[f"{p}_{k}"] = round(v, 4) if isinstance(v, float) else v
        flat.append(f)
    pd.DataFrame(flat).to_csv("grid_results.csv", index=False, encoding="utf-8-sig")

    score = lambda r: min(r["is"]["pf"], r["oos"]["pf"])
    passed = sorted([r for r in rows if r["pass"]], key=score, reverse=True)
    period = f"{dts.iloc[WARMUP]:%Y-%m-%d} ~ {dts.iloc[valid_to]:%Y-%m-%d}"
    L = [f"🧪 {COIN} 전략 탐색 · {len(rows):,}개 설정 ({period})",
         f"조건: 승률≥{MIN_WIN:.0f}% · PF>{MIN_PF} · 하루≥{MIN_PER_DAY}회 · 롱숏 각 ≥{MIN_SIDE * 100:.0f}%",
         f"앞 기간 ~{SPLIT:%Y-%m-%d} / 뒤 기간 {SPLIT:%Y-%m-%d}~ 둘 다 만족해야 통과",
         f"수수료 M {FEE_MAKER * 100:.2f}% / T {FEE_TAKER * 100:.2f}% · 거래당 위험 {RISK * 100:.0f}% 단리", ""]

    if passed:
        L.append(f"✅ 통과 {len(passed)}개 (앞·뒤 중 낮은 PF 순)")
        top = passed[:5]
    else:
        L.append("❌ 모든 조건을 통과한 설정이 없어요")
        near = [r for r in rows if r["is"]["win"] >= MIN_WIN and r["oos"]["win"] >= MIN_WIN
                and r["all"]["per_day"] >= MIN_PER_DAY]
        if near:
            L.append("▷ 승률·빈도는 맞지만 PF가 부족한 설정 중 상위 5개")
            top = sorted(near, key=score, reverse=True)[:5]
        else:
            L.append("▷ 하루 1회 이상 중 PF 상위 5개 (승률 미달)")
            top = sorted([r for r in rows if r["all"]["per_day"] >= MIN_PER_DAY], key=score, reverse=True)[:5]
    for k, r in enumerate(top, 1):
        L.append(line(k, r))

    best_pf = max(rows, key=score)
    if best_pf not in top:
        L.append("")
        L.append("📌 조건 무시하고 PF 최고 설정")
        L.append(line("★", best_pf))

    # 최상위 설정의 거래 내역
    if top:
        r = top[0]
        tr = best_trades[(r["entry"], r["tp"], r["sl"], r["hold"])].copy()
        tr["진입시각"] = dts.iloc[tr["i"]].dt.strftime("%Y-%m-%d %H:%M").to_numpy()
        tr["방향"] = np.where(tr["dir"] > 0, "롱", "숏")
        tr[["진입시각", "방향", "why", "R"]].rename(columns={"why": "사유"}).to_csv(
            "best_trades.csv", index=False, encoding="utf-8-sig")

    L.append("")
    L.append(f"⏱ {time.time() - t0:.0f}초 · 펀딩비 미반영 · 과거 성적은 미래를 보장하지 않아요")
    msg = "\n".join(L)
    print(msg)
    send_telegram(msg)


if __name__ == "__main__":
    import traceback
    try:
        main()
    except BaseException as e:  # 실패 원인을 텔레그램으로 바로 받기
        tb = traceback.format_exc()
        print(tb)
        send_telegram(f"⚠️ 백테스트 실패\n{type(e).__name__}: {e}\n\n{tb[-2500:]}")
        raise
