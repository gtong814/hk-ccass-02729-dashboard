import json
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

# 需要額外輸出獨立席位明細 JSON（data/detail_{code}.json）的股份清單
DETAIL_CODES = [
    "02692",  # 兆威機電
    "02729",  # 凱樂士科技 (Zhejiang Kaileshi)
    "06693",  # 赤峰黃金
    "01177",  # 中國生物製藥
    "00697",  # 首程控股
    "02318",  # 中國平安
]

GROUPS = {
    "southbound": ["A00003", "A00004"],
    "foreign_custodians": ["C00010", "C00019", "C00093"],
    "cn_brokers_watch": ["B01565", "B02082", "B02177", "B01967", "B01901"],
    "retail_brokers": ["B01955", "B02142", "B01668", "B01590"],
}

SEAT_TO_GROUP = {
    seat: group_name
    for group_name, seats in GROUPS.items()
    for seat in seats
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
    "02692": "兆威機電",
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


def build_top_movers_ranking(seats_detail: list[dict], field: str, limit: int = 10) -> dict:
    """依指定變動欄位（delta_1d 或 delta_5d）建立增持／減持前十名排行榜"""
    inflows = sorted(
        (row for row in seats_detail if row[field] > 0),
        key=lambda x: x[field],
        reverse=True,
    )[:limit]
    outflows = sorted(
        (row for row in seats_detail if row[field] < 0),
        key=lambda x: x[field],
    )[:limit]
    return {
        "top_inflows": inflows,
        "top_outflows": outflows,
    }


def build_stock_detail(
    df: pd.DataFrame, code: str, stock_names: dict, now_str: str
) -> dict | None:
    """產生指定股份各席位持股分佈、變化明細及 1D/5D 增減持前十名排行榜"""
    norm_code = str(code).replace(".HK", "").replace(".hk", "").strip().zfill(5)
    g_df = df[df["code"] == norm_code]
    if g_df.empty:
        return None

    pivot = (
        g_df.pivot_table(
            index="date", columns="participant_id", values="pct", aggfunc="last"
        )
        .sort_index()
        .fillna(0.0)
    )

    dates = list(pivot.index)
    latest_date = dates[-1]
    prev_1d_date = dates[-2] if len(dates) >= 2 else None
    idx_5d = -1 - min(5, len(dates) - 1)
    prev_5d_date = dates[idx_5d] if len(dates) >= 2 else None

    seats_detail = []
    for seat in pivot.columns:
        latest_pct = float(pivot[seat].iloc[-1])
        prev_1d_pct = float(pivot[seat].iloc[-2]) if len(dates) >= 2 else latest_pct
        prev_5d_pct = float(pivot[seat].iloc[idx_5d]) if len(dates) >= 2 else latest_pct

        delta_1d = round(latest_pct - prev_1d_pct, 4)
        delta_5d = round(latest_pct - prev_5d_pct, 4)

        seats_detail.append(
            {
                "participant_id": seat,
                "group": SEAT_TO_GROUP.get(seat, "other"),
                "latest_pct": round(latest_pct, 4),
                "delta_1d": delta_1d,
                "delta_5d": delta_5d,
            }
        )

    seats_detail.sort(key=lambda x: x["latest_pct"], reverse=True)

    top_movers = {
        "delta_1d": build_top_movers_ranking(seats_detail, "delta_1d", limit=10),
        "delta_5d": build_top_movers_ranking(seats_detail, "delta_5d", limit=10),
    }

    group_summary = {
        group_name: {
            "seats": seats,
            "delta_1d": round(calc_group_delta(pivot, seats, 1), 4),
            "delta_5d": round(calc_group_delta(pivot, seats, 5), 4),
        }
        for group_name, seats in GROUPS.items()
    }

    return {
        "code": norm_code,
        "ticker": f"{int(norm_code)}.HK",
        "name": stock_names.get(norm_code, norm_code),
        "updated_at": now_str,
        "dates": {
            "latest": latest_date,
            "prev_1d": prev_1d_date,
            "prev_5d": prev_5d_date,
            "recent_dates": dates[-10:],
        },
        "total_seats": len(seats_detail),
        "group_summary": group_summary,
        "top_movers": top_movers,
        "seats": seats_detail,
    }


def export_stock_details(
    df: pd.DataFrame,
    stock_names: dict,
    now_str: str,
    codes: list[str] | None = None,
) -> None:
    """同時輸出多隻指定股票的席位詳細 JSON 至 data/detail_{code}.json"""
    target_codes = codes if codes is not None else DETAIL_CODES
    seen = set()

    for code in target_codes:
        norm_code = str(code).replace(".HK", "").replace(".hk", "").strip().zfill(5)
        if norm_code in seen:
            continue
        seen.add(norm_code)

        detail = build_stock_detail(df, norm_code, stock_names, now_str)
        out_path = DATA_DIR / f"detail_{norm_code}.json"

        if detail is not None:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(detail, f, ensure_ascii=False, indent=2)
            print(
                f"[完成] 已輸出 {detail['ticker']} ({detail['name']}) 席位明細至 {out_path} "
                f"({detail['total_seats']} 個席位)"
            )
        else:
            print(f"[提示] ccass_history.csv 內暫無 {norm_code} 資料，未輸出 {out_path}")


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

    export_stock_details(df, stock_names, now_str, DETAIL_CODES)


if __name__ == "__main__":
    build_summary()
