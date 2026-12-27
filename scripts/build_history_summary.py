import json
import os
from datetime import datetime, timezone, timedelta
from pathlib import Path
import pandas as pd

# ---------------------------------------------------------
# 路徑與席位分組設定（與 index.html 預警邏輯完全對應）
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CSV_PATH = DATA_DIR / "ccass_history.csv"
NAMES_PATH = DATA_DIR / "stock_names.json"
OUT_PATH = DATA_DIR / "history_summary.json"

GROUPS = {
    "southbound": ["A00003", "A00004"],
    "foreign_custodians": ["C00010", "C00019", "C00093"],
    "cn_brokers_watch": ["B01565", "B02082", "B02177", "B01967", "B01901"],
    "retail_brokers": ["B01955", "B02142", "B01668", "B01590"],
}

THRESHOLDS_PCT = {
    "southbound_1d": 0.10,
    "southbound_5d": 0.35,
    "bull_sb_5d": 0.15,
    "bull_fc_5d": 0.10,
    "warn_sb_5d": -0.15,
    "warn_fc_5d": -0.10,
    "warn_rt_5d": 0.08,
    "dormant_cn_broker_revive_1d": 0.05,
}

DEFAULT_NAMES = {
    "02729": "凱樂士科技 (Zhejiang Kaileshi)",
    "06693": "赤峰黃金",
    "01177": "中國生物製藥",
    "00697": "首程控股",
    "02318": "中國平安",
}


def load_stock_names() -> dict:
    names = dict(DEFAULT_NAMES)
    if NAMES_PATH.exists():
        try:
            with open(NAMES_PATH, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    names.update({str(k).zfill(5): v for k, v in loaded.items()})
        except Exception as e:
            print(f"[警告] 讀取 {NAMES_PATH} 失敗，改用預設名稱: {e}")
    return names


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """相容常見 CCASS CSV 欄位命名"""
    col_map = {}
    for c in df.columns:
        cl = str(c).strip().lower()
        if cl in ("date", "trade_date", "as_of_date", "日期"):
            col_map[c] = "date"
        elif cl in ("code", "stock_code", "ticker", "代號", "股份代號"):
            col_map[c] = "code"
        elif cl in ("participant_id", "seat_id", "ccass_id", "broker_id", "id", "編號"):
            col_map[c] = "participant_id"
        elif cl in ("pct", "holding_pct", "shareholding_pct", "percent", "持股%", "持股比例"):
            col_map[c] = "pct"
    df = df.rename(columns=col_map)

    required = {"date", "code", "participant_id", "pct"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV 缺少必要欄位: {missing}；現有欄位: {list(df.columns)}")

    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["code"] = (
        df["code"]
        .astype(str)
        .str.replace(".HK", "", regex=False)
        .str.replace(".hk", "", regex=False)
        .str.strip()
        .str.zfill(5)
    )
    df["participant_id"] = df["participant_id"].astype(str).str.strip().str.upper()
    df["pct"] = (
        df["pct"]
        .astype(str)
        .str.replace("%", "", regex=False)
        .str.replace(",", "", regex=False)
        .astype(float)
    )
    return df


def calc_group_delta(pivot: pd.DataFrame, seats: list, lookback_days: int) -> float:
    """計算指定席位分組在最近 lookback_days 個交易日內的持股百分比總變動"""
    if len(pivot) < 2:
        return 0.0
    valid_seats = [s for s in seats if s in pivot.columns]
    if not valid_seats:
        return 0.0
    latest = pivot[valid_seats].iloc[-1].sum()
    idx = -1 - min(lookback_days, len(pivot) - 1)
    prev = pivot[valid_seats].iloc[idx].sum()
    return round(float(latest - prev), 4)


def build_summary() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"找不到 {CSV_PATH}。請先執行抓取腳本產生 data/ccass_history.csv。"
        )

    stock_names = load_stock_names()
    df_raw = pd.read_csv(CSV_PATH)
    df = normalize_columns(df_raw)

    stocks_output = []

    for code, g_df in df.groupby("code"):
        pivot = (
            g_df.pivot_table(
                index="date", columns="participant_id", values="pct", aggfunc="last"
            )
            .sort_index()
            .fillna(0.0)
        )

        sb_1d = calc_group_delta(pivot, GROUPS["southbound"], 1)
        sb_5d = calc_group_delta(pivot, GROUPS["southbound"], 5)
        fc_5d = calc_group_delta(pivot, GROUPS["foreign_custodians"], 5)
        rt_5d = calc_group_delta(pivot, GROUPS["retail_brokers"], 5)
        cn_1d = calc_group_delta(pivot, GROUPS["cn_brokers_watch"], 1)

        # 預警規則判斷
        alerts = []
        if abs(sb_1d) >= THRESHOLDS_PCT["southbound_1d"]:
            alerts.append(f"北水單日異動: {sb_1d:+.2f}%")
        if abs(sb_5d) >= THRESHOLDS_PCT["southbound_5d"]:
            alerts.append(f"北水5日累計異動: {sb_5d:+.2f}%")

        if sb_5d >= THRESHOLDS_PCT["bull_sb_5d"] and fc_5d >= THRESHOLDS_PCT["bull_fc_5d"]:
            alerts.append(f"共振吸納: 北水({sb_5d:+.2f}%) + 外資託管({fc_5d:+.2f}%)")

        if (
            sb_5d <= THRESHOLDS_PCT["warn_sb_5d"]
            and fc_5d <= THRESHOLDS_PCT["warn_fc_5d"]
            and rt_5d >= THRESHOLDS_PCT["warn_rt_5d"]
        ):
            alerts.append(f"派發警示: 北水/外資減持，散戶接貨({rt_5d:+.2f}%)")

        # 個別檢查重點觀察中資券商是否單日突然存倉/買回
        for seat in GROUPS["cn_brokers_watch"]:
            if seat in pivot.columns and len(pivot) >= 2:
                seat_1d = float(pivot[seat].iloc[-1] - pivot[seat].iloc[-2])
                if seat_1d >= THRESHOLDS_PCT["dormant_cn_broker_revive_1d"]:
                    alerts.append(f"重點觀察中資券商 {seat} 單日增持/存倉: {seat_1d:+.2f}%")

        stocks_output.append(
            {
                "code": code,
                "name": stock_names.get(code, code),
                "southbound_1d": round(sb_1d, 2),
                "southbound_5d": round(sb_5d, 2),
                "foreign_custodians_5d": round(fc_5d, 2),
                "retail_brokers_5d": round(rt_5d, 2),
                "cn_brokers_watch_1d": round(cn_1d, 2),
                "alerts": alerts,
            }
        )

    # 依「北水5D + 外資託管5D」由大到小排序
    stocks_output.sort(
        key=lambda x: x["southbound_5d"] + x["foreign_custodians_5d"], reverse=True
    )

    hkt = timezone(timedelta(hours=8))
    now_str = datetime.now(hkt).strftime("%Y-%m-%d %H:%M HKT")

    payload = {
        "updated_at": now_str,
        "stocks": stocks_output,
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"[完成] 已輸出 {len(stocks_output)} 隻股份至 {OUT_PATH} ({now_str})")


if __name__ == "__main__":
    build_summary()
