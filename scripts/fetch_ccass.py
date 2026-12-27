import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UNIVERSE_PATH = DATA_DIR / "ggt_universe.csv"
HISTORY_PATH = DATA_DIR / "ccass_history.csv"
NAMES_PATH = DATA_DIR / "stock_names.json"

COLUMNS = ["date", "code", "participant_id", "pct"]


def normalize_code(val: object) -> str:
    s = str(val).strip().upper().replace(".HK", "")
    if s.isdigit():
        return s.zfill(5)
    return s


def load_universe(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"找不到股票池檔案: {path}")

    df = pd.read_csv(path, dtype=str)
    code_col = None
    for c in df.columns:
        if str(c).strip().lower() in ("code", "stock_code", "ticker", "symbol", "代號", "股份代號"):
            code_col = c
            break
    if code_col is None:
        code_col = df.columns[0]

    codes = [normalize_code(v) for v in df[code_col].dropna().tolist()]
    # 保留原順序並去重
    return list(dict.fromkeys([c for c in codes if c]))


def fetch_stock_ccass_rows(code: str, trade_date: str) -> list[dict]:
    """
    在此替換為你的實際 CCASS 抓取邏輯（例如 HKEX 查詢、ET Net 或自建快取）。
    回傳欄位必須包含: date, code, participant_id, pct
    """
    # 骨架預設不偽造盤口資料；接上真實來源後回傳 list[dict]
    return []


def update_stock_names(discovered: dict[str, str]) -> None:
    if not discovered:
        return
    existing = {}
    if NAMES_PATH.exists():
        try:
            existing = json.loads(NAMES_PATH.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing.update(discovered)
    NAMES_PATH.write_text(
        json.dumps(existing, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def append_history(new_rows: list[dict], path: Path) -> int:
    if not new_rows:
        return 0

    new_df = pd.DataFrame(new_rows)[COLUMNS].copy()
    new_df["date"] = pd.to_datetime(new_df["date"]).dt.strftime("%Y-%m-%d")
    new_df["code"] = new_df["code"].map(normalize_code)
    new_df["participant_id"] = new_df["participant_id"].astype(str).str.strip().str.upper()
    new_df["pct"] = pd.to_numeric(new_df["pct"], errors="coerce")
    new_df = new_df.dropna(subset=["pct"])

    if path.exists():
        old_df = pd.read_csv(path, dtype={"code": str, "participant_id": str})
        old_df = old_df[COLUMNS].copy()
        old_df["date"] = pd.to_datetime(old_df["date"]).dt.strftime("%Y-%m-%d")
        old_df["code"] = old_df["code"].map(normalize_code)
        old_df["participant_id"] = old_df["participant_id"].astype(str).str.strip().str.upper()
        old_df["pct"] = pd.to_numeric(old_df["pct"], errors="coerce")
        combined = pd.concat([old_df, new_df], ignore_index=True)
    else:
        combined = new_df

    before_len = len(combined)
    combined = combined.drop_duplicates(subset=["date", "code", "participant_id"], keep="last")
    combined = combined.sort_values(["date", "code", "participant_id"]).reset_index(drop=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".csv.tmp")
    combined.to_csv(tmp_path, index=False)
    tmp_path.replace(path)

    return max(0, len(combined) - (before_len - len(new_df)))


def main() -> None:
    hkt = timezone(timedelta(hours=8))
    default_date = datetime.now(hkt).strftime("%Y-%m-%d")

    parser = argparse.ArgumentParser(description="Fetch HK CCASS holdings and append to history CSV.")
    parser.add_argument("--date", default=default_date, help="交易日 (YYYY-MM-DD，預設 HKT 今日)")
    parser.add_argument("--offset", type=int, default=0, help="股票池起始索引（分批用）")
    parser.add_argument("--limit", type=int, default=0, help="每次最多抓取幾隻（0 為全部）")
    parser.add_argument("--sleep", type=float, default=0.3, help="每隻股票請求間隔秒數")
    args = parser.parse_args()

    codes = load_universe(UNIVERSE_PATH)
    if args.offset > 0:
        codes = codes[args.offset :]
    if args.limit > 0:
        codes = codes[: args.limit]

    print(f"[開始] 日期={args.date}，目標股票數={len(codes)}")

    all_rows: list[dict] = []
    discovered_names: dict[str, str] = {}

    for idx, code in enumerate(codes, start=1):
        try:
            rows = fetch_stock_ccass_rows(code, args.date)
            if rows:
                all_rows.extend(rows)
            if idx % 50 == 0 or idx == len(codes):
                print(f"[進度] {idx}/{len(codes)} (累計列數={len(all_rows)})")
        except Exception as exc:
            print(f"[警告] {code} 抓取失敗: {exc}")
        if args.sleep > 0 and idx < len(codes):
            time.sleep(args.sleep)

    added = append_history(all_rows, HISTORY_PATH)
    update_stock_names(discovered_names)
    print(f"[完成] 寫入 {HISTORY_PATH}（新增/更新列數={len(all_rows)}，淨新增={added}）")


if __name__ == "__main__":
    main()
