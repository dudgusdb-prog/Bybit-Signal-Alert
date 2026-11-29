"""
선물 포지셔닝 데이터 전략 탐색 백테스트 (바이낸스 USDT-M 선물 공개 데이터)

데이터 (data.binance.vision, 키 없이 받는 정적 파일)
  · 1h 캔들 (선물)
  · 5분 지표 → 1h로 변환: 미결제약정(OI), 전체 계정 롱숏 비율, 상위 트레이더 롱숏 비율,
    테이커 매수/매도 거래량 비율
  · 펀딩비 (8시간)
  ※ 지표 데이터는 2021년 말부터 있어서, 지표가 생긴 뒤 30일부터 테스트합니다.

진입 계열 (모두 롱·숏 양방향)
  ① 군중 역추세   : 전체 계정 롱숏 비율이 30일 평균보다 극단적으로 쏠리면 반대로
  ② 고래 동조     : 상위 트레이더 롱숏 비율이 극단적으로 쏠리면 같은 방향으로
  ③ 펀딩 역추세   : 펀딩비가 30일 기준 극단이면 반대로
  ④ 청산 소진     : 4시간 동안 크게 움직였는데 OI가 줄었다 = 강제청산으로 털림 → 반대로
  ⑤ OI 동반 추세  : 추세 방향으로 움직이면서 OI가 늘었다 = 새 포지션 유입 → 같은 방향으로
  ⑥ 테이커 흐름   : 시장가 매수(매도)가 30일 기준 극단 + 추세 방향 → 같은 방향으로
  ⑦ 돌파+필터     : 48h 돌파·BTC 동조에, 군중·펀딩이 같은 방향으로 과열이면 진입 안 함
청산: 익절 TP×ATR (지정가), 손절 SL×ATR (최소 0.3%), 시간청산. 같은 봉에서 둘 다 닿으면 손절.

통과 조건 (앞 기간·뒤 기간 각각): 승률 60% 또는 55% 이상 · PF > 1 · 하루 1회 이상(코인 합계) · 롱숏 각 20% 이상

환경변수 (선택)
  DAYS=1825  COINS=ADA,SOL  RISK=0.02  SPLIT=2025-01-01
  FEE_MAKER=0.0002  FEE_TAKER=0.0005
  TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID
"""
import io
import itertools
import os
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests
from numpy.lib.stride_tricks import sliding_window_view

DAYS = int(os.environ.get("DAYS", "1825"))
COINS = [c.strip().upper() for c in os.environ.get("COINS", "ADA,SOL").split(",") if c.strip()]
REF = "BTC"
RISK = float(os.environ.get("RISK", "0.02"))
SPLIT = pd.Timestamp(os.environ.get("SPLIT", "2025-01-01"))
SPLIT_MS = int((SPLIT - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1))
FEE_MAKER = float(os.environ.get("FEE_MAKER", "0.0002"))
FEE_TAKER = float(os.environ.get("FEE_TAKER", "0.0005"))

WIN_LEVELS = (60.0, 55.0)
MIN_PF, MIN_PER_DAY, MIN_SIDE = 1.0, 1.0, 0.20
LIMIT_PEN = 0.0005
MIN_SL = 0.003
WARMUP = 24 * 60
MAX_HOLD = 48
ZWIN = 24 * 30  # z-점수 기준 30일

TP_LIST = [0.5, 0.75, 1.0, 1.5, 2.0]
SL_LIST = [1.0, 1.5, 2.0, 2.5]
HOLD_LIST = [12, 24, 48]

H1 = 3600_000
BASE = "https://data.binance.vision/data/futures/um"


# ═══════════════════════════ 데이터 ═══════════════════════════
def download(url):
    """zip 파일 내용(bytes). 없으면 None"""
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "bt/1.0"}),
                                        timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(1 + attempt * 2)
        except Exception:
            time.sleep(1 + attempt * 2)
    return None


def read_zip_csv(b):
    """헤더가 있든 없든 CSV를 DataFrame으로"""
    z = zipfile.ZipFile(io.BytesIO(b))
    raw = z.open(z.namelist()[0]).read()
    first = raw.split(b"\n", 1)[0].decode(errors="ignore")
    has_header = not first.split(",")[0].strip().lstrip("-").replace(".", "").isdigit()
    return pd.read_csv(io.BytesIO(raw), header=0 if has_header else None)


def months_and_days(start, end):
    """시작~끝 사이의 완전한 달 목록과, 이번 달(월 파일이 아직 없는) 날짜 목록"""
    months, d = [], date(start.year, start.month, 1)
    this_month = date(end.year, end.month, 1)
    while d < this_month:
        months.append(d)
        d = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
    days = [this_month + timedelta(n) for n in range((end - this_month).days)]
    return months, days


def fetch_many(urls):
    with ThreadPoolExecutor(max_workers=16) as ex:
        return list(ex.map(download, urls))


def norm_ts(x):
    x = pd.to_numeric(x, errors="coerce")
    return np.where(x > 10 ** 14, x // 1000, x)


def load_klines(sym, start, end):
    months, days = months_and_days(start, end)
    urls = [f"{BASE}/monthly/klines/{sym}/1h/{sym}-1h-{m:%Y-%m}.zip" for m in months]
    urls += [f"{BASE}/daily/klines/{sym}/1h/{sym}-1h-{d:%Y-%m-%d}.zip" for d in days]
    frames = []
    for b in fetch_many(urls):
        if b:
            f = read_zip_csv(b).iloc[:, :6]
            f.columns = ["ts", "open", "high", "low", "close", "volume"]
            frames.append(f)
    if not frames:
        raise RuntimeError(f"{sym} 캔들을 받지 못했어요")
    df = pd.concat(frames)
    df["ts"] = norm_ts(df["ts"])
    df = df.dropna().astype(float).astype({"ts": np.int64}).drop_duplicates("ts").sort_values("ts")
    df = df.reset_index(drop=True)
    df["dt"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    print(f"{sym} 캔들: {len(df)}봉 ({df['dt'].iloc[0]:%Y-%m-%d} ~ {df['dt'].iloc[-1]:%Y-%m-%d})")
    return df


def load_metrics(sym, start, end):
    """5분 지표 → 1h봉 마감 시점 값 (일별 파일)"""
    days = [start + timedelta(n) for n in range((end - start).days)]
    urls = [f"{BASE}/daily/metrics/{sym}/{sym}-metrics-{d:%Y-%m-%d}.zip" for d in days]
    frames = [read_zip_csv(b) for b in fetch_many(urls) if b]
    if not frames:
        print(f"{sym} 지표: 없음")
        return None
    m = pd.concat(frames)
    m["t"] = pd.to_datetime(m["create_time"], utc=True)
    cols = ["sum_open_interest", "count_long_short_ratio",
            "sum_toptrader_long_short_ratio", "sum_taker_long_short_vol_ratio"]
    for c in cols:
        m[c] = pd.to_numeric(m[c], errors="coerce")
    # 시각 T의 스냅샷은 [T-1h, T) 봉이 마감될 때 알 수 있는 값
    m["bar"] = (m["t"] - pd.Timedelta(microseconds=1)).dt.floor("h")
    g = m.sort_values("t").groupby("bar")
    h = pd.DataFrame({"oi": g["sum_open_interest"].last(),
                      "ls": g["count_long_short_ratio"].last(),
                      "top": g["sum_toptrader_long_short_ratio"].last(),
                      "taker": g["sum_taker_long_short_vol_ratio"].mean()})
    print(f"{sym} 지표: {len(h)}시간 ({h.index[0]:%Y-%m-%d} ~ {h.index[-1]:%Y-%m-%d})")
    # 판다스 버전과 무관하게 맞추려고 밀리초 숫자 키로
    h.index = ((h.index - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)).astype(np.int64)
    return h


def load_funding(sym, start, end):
    months, _ = months_and_days(start, end)
    urls = [f"{BASE}/monthly/fundingRate/{sym}/{sym}-fundingRate-{m:%Y-%m}.zip" for m in months]
    frames = [read_zip_csv(b) for b in fetch_many(urls) if b]
    if not frames:
        print(f"{sym} 펀딩비: 없음")
        return None
    f = pd.concat(frames)
    tcol = "calc_time" if "calc_time" in f else f.columns[0]
    rcol = "last_funding_rate" if "last_funding_rate" in f else f.columns[-1]
    out = pd.DataFrame({"t": norm_ts(f[tcol]), "funding": pd.to_numeric(f[rcol], errors="coerce")}).dropna()
    out["t"] = out["t"].astype(np.int64)
    out = out.sort_values("t").drop_duplicates("t").reset_index(drop=True)
    d0, d1 = (pd.to_datetime(out["t"].iloc[k], unit="ms") for k in (0, -1))
    print(f"{sym} 펀딩비: {len(out)}회 ({d0:%Y-%m-%d} ~ {d1:%Y-%m-%d})")
    return out


def zscore(s, n=ZWIN):
    return (s - s.rolling(n, min_periods=n // 2).mean()) / s.rolling(n, min_periods=n // 2).std()


def add_flow(df, metrics, funding):
    """포지셔닝 지표를 1h봉에 붙임 (각 봉 마감 시점까지 알려진 값만)"""
    if metrics is not None:
        df = df.merge(metrics, left_on="ts", right_index=True, how="left")
        df[["oi", "ls", "top"]] = df[["oi", "ls", "top"]].ffill(limit=3)
    else:
        for c in ("oi", "ls", "top", "taker"):
            df[c] = np.nan
    df["oi4"] = df["oi"] / df["oi"].shift(4) - 1
    df["ls_z"] = zscore(np.log(df["ls"]))
    df["top_z"] = zscore(np.log(df["top"]))
    df["tk_z"] = zscore(np.log(df["taker"]).rolling(4).mean())
    if funding is not None:
        close_t = (df["ts"] + H1).astype(np.int64)  # 봉 마감 시각까지 정산된 펀딩비
        f = pd.merge_asof(pd.DataFrame({"k": close_t}), funding.rename(columns={"t": "k"}),
                          on="k", direction="backward", tolerance=24 * H1)  # 하루 넘게 지난 값은 안 씀
        df["funding"] = f["funding"].to_numpy()
    else:
        df["funding"] = np.nan
    df["fund_z"] = zscore(df["funding"])
    df["move4"] = (df["close"] - df["close"].shift(4)) / df["atr"]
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


# ═══════════════════════════ 신호 공통 ═══════════════════════════
def combine(L, S):
    L, S = L.fillna(False).to_numpy(dtype=bool), S.fillna(False).to_numpy(dtype=bool)
    return np.where(L & ~S, 1, np.where(S & ~L, -1, 0)).astype(np.int8)


# ═══════════════════════════ 시뮬레이션 ═══════════════════════════
def first_true(mask):
    """행마다 처음 True인 열 위치, 없으면 열 개수"""
    has = mask.any(axis=1)
    return np.where(has, mask.argmax(axis=1), mask.shape[1])


def evaluate(df, sig, lim, Hw, Lw, Cw, valid_to):
    """한 진입 방식·한 코인에 대해 모든 익절/손절/보유시간 조합의 거래 결과"""
    idx = np.nonzero(sig[:valid_to])[0]
    idx = idx[idx >= WARMUP]
    if len(idx) == 0:
        return {}
    d = sig[idx].astype(float)
    close = df["close"].to_numpy()[idx]
    maker = np.zeros(len(idx), dtype=bool) if lim is None else ~np.isnan(lim[idx])
    entry = np.where(maker, np.nan_to_num(lim[idx]) if lim is not None else close, close)
    a = df["atr"].to_numpy()[idx]
    bar_h, bar_l = df["high"].to_numpy()[idx], df["low"].to_numpy()[idx]
    H, L, C = Hw[idx], Lw[idx], Cw[idx]
    longm = d > 0
    res = {}
    for tp, sl in itertools.product(TP_LIST, SL_LIST):
        sl_dist = np.maximum(sl * a, MIN_SL * entry)
        tp_px, sl_px = entry + d * tp * a, entry - d * sl_dist
        tp_hit = np.where(longm[:, None], H >= tp_px[:, None], L <= tp_px[:, None])
        sl_hit = np.where(longm[:, None], L <= sl_px[:, None], H >= sl_px[:, None])
        # 지정가가 봉 중간에 체결 → 같은 봉에서 손절가를 건드렸으면 바로 손절 (보수적)
        same = maker & np.where(longm, bar_l <= sl_px, bar_h >= sl_px)
        for hold in HOLD_LIST:
            ft, fs = first_true(tp_hit[:, :hold]), first_true(sl_hit[:, :hold])
            is_sl = same | ((fs <= ft) & (fs < hold))
            is_tp = ~is_sl & (ft < hold)
            k = np.where(same, -1, np.where(is_sl, fs, np.where(is_tp, ft, hold - 1)))
            px = np.where(is_sl, sl_px, np.where(is_tp, tp_px, C[np.arange(len(idx)), hold - 1]))
            fee = np.where(maker, FEE_MAKER, FEE_TAKER) + np.where(is_tp, FEE_MAKER, FEE_TAKER)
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
            res[(tp, sl, hold)] = (idx[keep], exit_bar[keep], d[keep].astype(np.int8), r[keep],
                                   np.where(is_sl, 0, np.where(is_tp, 1, 2)).astype(np.int8)[keep])
    return res


def stats(R, D, days):
    """R: 청산 순서대로 정렬된 R 배열, D: 방향 배열"""
    if len(R) == 0:
        return {"n": 0, "per_day": 0, "win": 0, "pf": 0, "avgR": 0, "long": 0, "short": 0,
                "ret": 0, "mdd": 0}
    gl = -R[R <= 0].sum()
    eq = 1 + np.cumsum(R * RISK)  # 단리, 거래당 계좌 위험 RISK
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    return {"n": len(R), "per_day": len(R) / days, "win": (R > 0).mean() * 100,
            "pf": R[R > 0].sum() / gl if gl > 0 else 99.0, "avgR": R.mean(),
            "long": (D > 0).mean(), "short": (D < 0).mean(),
            "ret": (eq[-1] - 1) * 100, "mdd": min(((peak - eq) / peak).max() * 100, 100.0)}


def passes(s, min_win):
    return (s["win"] >= min_win and s["pf"] > MIN_PF and s["per_day"] >= MIN_PER_DAY
            and s["long"] >= MIN_SIDE and s["short"] >= MIN_SIDE)


# ═══════════════════════════ 출력 ═══════════════════════════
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
    coins = " · ".join(f"{c} {v['per_day']:.1f}/일 PF{v['pf']:.2f}" for c, v in row["coins"].items())
    return (f"{rank}) {row['entry']} | TP {row['tp']} / SL {row['sl']} ATR · 최대 {row['hold']}h\n"
            f"   전체 {t['n']}회({t['per_day']:.1f}/일) 승률 {t['win']:.0f}% PF {t['pf']:.2f} "
            f"{t['avgR']:+.2f}R · 누적 {t['ret']:+.0f}% MDD {t['mdd']:.0f}%\n"
            f"   앞 {a['win']:.0f}%/PF {a['pf']:.2f}/{a['per_day']:.1f}일 · "
            f"뒤 {b['win']:.0f}%/PF {b['pf']:.2f}/{b['per_day']:.1f}일 · 롱 {t['long'] * 100:.0f}% 숏 {t['short'] * 100:.0f}%\n"
            f"   {coins}")


def combine_trades(parts):
    """코인별 거래를 합쳐 청산 순서로 정렬. parts: {코인: (i, exit, dir, R, why)}"""
    if not parts:
        return None
    cid = np.concatenate([np.full(len(v[0]), k) for k, v in enumerate(parts.values())])
    cols = [np.concatenate([v[j] for v in parts.values()]) for j in range(5)]
    order = np.lexsort((cols[0], cols[1]))
    return [c[order] for c in cols] + [cid[order]]


# ═══════════════════════════ 진입 신호 ═══════════════════════════
def entry_signals(df):
    """{이름: (방향 배열, None=종가 시장가)}"""
    up = (df["c4"] > df["e504"]) & (df["e20"] > df["e50"])
    dn = (df["c4"] < df["e504"]) & (df["e20"] < df["e50"])
    bup, bdn = df["bc4"] > df["be504"], df["bc4"] < df["be504"]
    bull, bear = df["close"] > df["open"], df["close"] < df["open"]
    out = {}

    def add(name, L, S):
        out[name] = (combine(L, S), None)

    # ① 군중 역추세 / ② 고래 동조
    for z, candle in itertools.product((1.5, 2.0), (False, True)):
        L, S = df["ls_z"] < -z, df["ls_z"] > z
        if candle:
            L, S = L & bull, S & bear
        add(f"군중역추세 z{z}" + (" 캔들확인" if candle else ""), L, S)
    for z in (1.5, 2.0):
        add(f"고래동조 z{z}", df["top_z"] > z, df["top_z"] < -z)

    # ③ 펀딩 역추세
    for z, candle in itertools.product((1.5, 2.0, 2.5), (False, True)):
        L, S = df["fund_z"] < -z, df["fund_z"] > z
        if candle:
            L, S = L & bull, S & bear
        add(f"펀딩역추세 z{z}" + (" 캔들확인" if candle else ""), L, S)

    # ④ 청산 소진: 4h에 mk ATR 이상 움직였는데 OI가 oik 이상 줄었으면 반대로
    for mk, oik, candle in itertools.product((2.0, 3.0), (0.01, 0.02), (False, True)):
        flush = df["oi4"] < -oik
        L, S = flush & (df["move4"] < -mk), flush & (df["move4"] > mk)
        if candle:
            L, S = L & bull, S & bear
        add(f"청산소진 {mk}ATR OI-{oik * 100:.0f}%" + (" 캔들확인" if candle else ""), L, S)

    # ⑤ OI 동반 추세
    for oik, btc in itertools.product((0.01, 0.02), (False, True)):
        build = df["oi4"] > oik
        L, S = up & build & (df["move4"] > 1), dn & build & (df["move4"] < -1)
        if btc:
            L, S = L & bup, S & bdn
        add(f"OI동반추세 OI+{oik * 100:.0f}%" + (" BTC동조" if btc else ""), L, S)

    # ⑥ 테이커 흐름
    for z in (1.5, 2.0):
        add(f"테이커흐름 z{z}", up & (df["tk_z"] > z), dn & (df["tk_z"] < -z))

    # ⑦ 돌파 + 과열 필터
    L0 = up & bup & (df["close"] > df["hh48"])
    S0 = dn & bdn & (df["close"] < df["ll48"])
    add("돌파48h BTC동조 +군중필터", L0 & (df["ls_z"] < 1), S0 & (df["ls_z"] > -1))
    add("돌파48h BTC동조 +펀딩필터", L0 & (df["fund_z"] < 1), S0 & (df["fund_z"] > -1))
    add("돌파48h BTC동조 (필터없음·비교용)", L0, S0)
    return out


def prepare(df, ref, metrics, funding):
    df = add_features(df.copy())
    df = add_4h(df, df, "a")
    df["c4"], df["e504"] = df.pop("ac"), df.pop("ae50")
    df = add_4h(df, ref, "b")
    df["bc4"], df["be504"] = df.pop("bc"), df.pop("be50")
    df = add_flow(df, metrics, funding)
    pad = lambda x: np.concatenate([x, np.full(MAX_HOLD, np.nan)])
    win = tuple(sliding_window_view(pad(df[k].to_numpy(dtype=float)[1:]), MAX_HOLD) for k in ("high", "low", "close"))
    return df, win


# ═══════════════════════════ 메인 ═══════════════════════════
def main():
    t0 = time.time()
    end = date.today()
    start = end - timedelta(DAYS + 60)

    raw, met, fund = {}, {}, {}
    for c in dict.fromkeys(COINS + [REF]):
        sym = f"{c}USDT"
        raw[c] = load_klines(sym, start, end)
        if c in COINS:
            met[c] = load_metrics(sym, start, end)
            fund[c] = load_funding(sym, start, end)

    common = set.intersection(*(set(v["ts"]) for v in raw.values()))
    raw = {c: v[v["ts"].isin(common)].reset_index(drop=True) for c, v in raw.items()}
    n = len(raw[REF])
    print(f"공통 구간: {n}봉")
    if n <= WARMUP + MAX_HOLD + 100:
        raise RuntimeError("데이터 부족: 공통 구간이 " + str(n) + "봉뿐이에요")

    print("지표 계산 중...")
    prep = {c: prepare(raw[c], raw[REF], met[c], fund[c]) for c in COINS}

    # 포지셔닝 지표의 z-점수가 모든 코인에서 계산되기 시작한 시점부터 테스트
    first = max(int(np.argmax(prep[c][0]["ls_z"].notna().to_numpy())) if prep[c][0]["ls_z"].notna().any()
                else 0 for c in COINS)
    start_i = max(WARMUP, first)
    sigs = {}
    for c in COINS:
        s = entry_signals(prep[c][0])
        for k, (d, lim) in s.items():
            d[:start_i] = 0
        sigs[c] = s
    names = list(sigs[COINS[0]])

    dts = raw[REF]["dt"]
    valid_to = n - MAX_HOLD - 1
    split_i = int((raw[REF]["ts"].to_numpy() < SPLIT_MS).sum())
    days_all = (dts.iloc[valid_to] - dts.iloc[start_i]).total_seconds() / 86400
    days_is = max((dts.iloc[min(max(split_i, start_i), valid_to)] - dts.iloc[start_i]).total_seconds() / 86400, 1)
    days_oos = max(days_all - days_is, 1)

    print(f"설정 {len(names) * len(TP_LIST) * len(SL_LIST) * len(HOLD_LIST):,}개 × 코인 {len(COINS)}개 계산 중...")
    rows = []
    for name in names:
        per_coin = {c: evaluate(prep[c][0], *sigs[c][name], *prep[c][1], valid_to) for c in COINS}
        for cfg in itertools.product(TP_LIST, SL_LIST, HOLD_LIST):
            parts = {c: r[cfg] for c, r in per_coin.items() if cfg in r}
            m = combine_trades(parts)
            if m is None:
                continue
            i, ex_bar, D, R, why, cid = m
            is_ = i < split_i
            row = {"entry": name, "tp": cfg[0], "sl": cfg[1], "hold": cfg[2],
                   "all": stats(R, D, days_all), "is": stats(R[is_], D[is_], days_is),
                   "oos": stats(R[~is_], D[~is_], days_oos),
                   "coins": {c: stats(v[3], v[2], days_all) for c, v in parts.items()}}
            for w in WIN_LEVELS:
                row[f"pass{w:.0f}"] = passes(row["is"], w) and passes(row["oos"], w)
            rows.append(row)
    if not rows:
        raise RuntimeError("신호가 하나도 없어요 (지표 데이터를 확인해 주세요)")

    flat = []
    for r in rows:
        f = {"진입": r["entry"], "TP_ATR": r["tp"], "SL_ATR": r["sl"], "최대보유h": r["hold"]}
        f.update({f"통과{w:.0f}": r[f"pass{w:.0f}"] for w in WIN_LEVELS})
        for p in ("all", "is", "oos"):
            for k, v in r[p].items():
                f[f"{p}_{k}"] = round(float(v), 4)
        for c, v in r["coins"].items():
            f[f"{c}_회/일"], f[f"{c}_PF"] = round(v["per_day"], 3), round(v["pf"], 3)
        flat.append(f)
    pd.DataFrame(flat).to_csv("grid_results.csv", index=False, encoding="utf-8-sig")

    score = lambda r: min(r["is"]["pf"], r["oos"]["pf"])
    period = f"{dts.iloc[start_i]:%Y-%m-%d} ~ {dts.iloc[valid_to]:%Y-%m-%d}"
    L = [f"🧪 포지셔닝 전략 탐색 · {'·'.join(COINS)} · {len(rows):,}개 설정 ({period})",
         f"데이터: 바이낸스 선물 (OI·롱숏비율·테이커·펀딩)",
         f"조건: 승률≥60% 또는 55% · PF>{MIN_PF} · 하루≥{MIN_PER_DAY}회(코인 합계) · 롱숏 각 ≥{MIN_SIDE * 100:.0f}%",
         f"앞 기간 ~{SPLIT:%Y-%m-%d} / 뒤 기간 {SPLIT:%Y-%m-%d}~ 둘 다 만족해야 통과",
         f"수수료 M {FEE_MAKER * 100:.2f}% / T {FEE_TAKER * 100:.2f}% · 거래당 위험 {RISK * 100:.0f}% 단리"]

    shown = []
    for w in WIN_LEVELS:
        higher = [x for x in WIN_LEVELS if x > w]
        passed = sorted([r for r in rows if r[f"pass{w:.0f}"]
                         and not any(r[f"pass{x:.0f}"] for x in higher)], key=score, reverse=True)
        L.append("")
        if passed:
            L.append(f"✅ 승률 {w:.0f}% 기준 통과 {len(passed)}개"
                     + (f" ({max(WIN_LEVELS):.0f}% 미만만)" if w < max(WIN_LEVELS) else "") + " · 앞·뒤 중 낮은 PF 순")
            for k, r in enumerate(passed[:5], 1):
                L.append(line(k, r))
            shown += passed[:5]
        else:
            L.append(f"❌ 승률 {w:.0f}% 기준 통과 없음")

    if not shown:
        w = min(WIN_LEVELS)
        near = [r for r in rows if r["is"]["win"] >= w and r["oos"]["win"] >= w
                and r["all"]["per_day"] >= MIN_PER_DAY]
        L.append("")
        if near:
            L.append(f"▷ 승률 {w:.0f}%·빈도는 맞지만 PF가 부족한 설정 상위 5개")
            top = sorted(near, key=score, reverse=True)[:5]
        else:
            L.append("▷ 하루 1회 이상 중 PF 상위 5개 (승률 미달)")
            top = sorted([r for r in rows if r["all"]["per_day"] >= MIN_PER_DAY], key=score, reverse=True)[:5]
        for k, r in enumerate(top, 1):
            L.append(line(k, r))
        shown += top

    # 빈도 무시하고 계열별 최고 PF (어떤 데이터에 우위가 있는지 보기 위해)
    L += ["", "📊 계열별 최고 (빈도 무시, 거래 200회 이상, 앞·뒤 중 낮은 PF)"]
    fam = {}
    for r in rows:
        if r["all"]["n"] < 200:
            continue
        k = r["entry"].split()[0]
        if k not in fam or score(r) > score(fam[k]):
            fam[k] = r
    for k, r in sorted(fam.items(), key=lambda x: -score(x[1])):
        t = r["all"]
        L.append(f"· {r['entry']} TP{r['tp']}/SL{r['sl']}/{r['hold']}h → PF 앞{r['is']['pf']:.2f} 뒤{r['oos']['pf']:.2f}"
                 f" · 승률 {t['win']:.0f}% · {t['per_day']:.2f}/일")

    if shown:
        r = shown[0]
        parts = {c: evaluate(prep[c][0], *sigs[c][r["entry"]], *prep[c][1], valid_to).get((r["tp"], r["sl"], r["hold"]))
                 for c in COINS}
        parts = {c: v for c, v in parts.items() if v is not None}
        m = combine_trades(parts)
        if m is not None:
            i, ex_bar, D, R, why, cid = m
            pd.DataFrame({"코인": np.array(list(parts))[cid],
                          "진입시각": dts.iloc[i].dt.strftime("%Y-%m-%d %H:%M").to_numpy(),
                          "청산시각": dts.iloc[np.minimum(ex_bar, n - 1)].dt.strftime("%Y-%m-%d %H:%M").to_numpy(),
                          "방향": np.where(D > 0, "롱", "숏"),
                          "사유": np.array(["손절", "익절", "시간"])[why], "R": np.round(R, 3)}
                         ).to_csv("best_trades.csv", index=False, encoding="utf-8-sig")

    L += ["", f"⏱ {time.time() - t0:.0f}초 · 펀딩비 비용 미반영 · 과거 성적은 미래를 보장하지 않아요"]
    msg = "\n".join(L)
    print(msg)
    send_telegram(msg)


if __name__ == "__main__":
    import traceback
    try:
        main()
    except BaseException as e:
        tb = traceback.format_exc()
        print(tb)
        send_telegram(f"⚠️ 백테스트 실패\n{type(e).__name__}: {e}\n\n{tb[-2500:]}")
        raise
