import argparse
import json
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UNIVERSE_PATH = DATA_DIR / "ggt_universe.csv"
HISTORY_PATH = DATA_DIR / "ccass_history.csv"
NAMES_PATH = DATA_DIR / "stock_names.json"

COLUMNS = ["date", "code", "participant_id", "pct"]

HKEX_CCASS_URL = "https://www3.hkexnews.hk/sdw/search/searchsdw.aspx"
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Referer": HKEX_CCASS_URL,
}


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
    return list(dict.fromkeys([c for c in codes if c]))


def _extract_aspnet_tokens(html: str) -> dict[str, str]:
    """擷取 ASP.NET WebForms 所需的隱藏欄位（如 __VIEWSTATE）"""
    soup = BeautifulSoup(html, "html.parser")
    tokens = {}
    for name in ("__VIEWSTATE", "__VIEWSTATEGENERATOR", "__EVENTVALIDATION"):
        el = soup.find("input", {"name": name})
        if el and el.get("value") is not None:
            tokens[name] = el["value"]
    return tokens


def _parse_pct(text: str) -> float | None:
    cleaned = text.replace("%", "").replace(",", "").strip()
    if not cleaned or cleaned in ("-", "N/A"):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def fetch_stock_ccass_rows(
    session: requests.Session, code: str, trade_date: str
) -> list[dict]:
    """
    透過 requests + BeautifulSoup 查詢 HKEX CCASS 持股明細，
    回傳欄位: date, code, participant_id, pct
    """
    stock_code = normalize_code(code)
    dt_parts = trade_date.split("-")
    if len(dt_parts) != 3:
        raise ValueError(f"日期格式須為 YYYY-MM-DD，收到: {trade_date}")
    year, month, day = dt_parts

    # 1. GET 取得 ASP.NET ViewState
    resp_get = session.get(HKEX_CCASS_URL, timeout=20)
    resp_get.raise_for_status()
    form_data = _extract_aspnet_tokens(resp_get.text)

    # 2. POST 查詢表單（若 HKEX 頁面改版需依實際 <input name> 微調）
    form_data.update(
        {
            "__EVENTTARGET": "btnSearch",
            "__EVENTARGUMENT": "",
            "txtStockCode": stock_code,
            "txtShareholdingDate": f"{year}/{month}/{day}",
            "ddlShareholdingDay": day.zfill(2),
            "ddlShareholdingMonth": month.zfill(2),
            "ddlShareholdingYear": year,
        }
    )

    resp_post = session.post(HKEX_CCASS_URL, data=form_data, timeout=25)
    resp_post.raise_for_status()

    soup = BeautifulSoup(resp_post.text, "html.parser")
    table = soup.find("table", id=re.compile(r"pnlResult|gvShareholding", re.I)) or soup.find("table")
    if not table:
        return []

    rows: list[dict] = []
    for tr in table.find_all("tr"):
        tds = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
        if len(tds) < 4:
            continue

        # 典型列結構: [參與者編號, 參與者名稱, 地址(可選), 持股數, 持股%]
        participant_id = tds[0].strip().upper()
        if not re.match(r"^[ABC]\d{5}$", participant_id):
            continue

        pct = None
        for cell in reversed(tds):
            if "%" in cell:
                pct = _parse_pct(cell)
                break
        if pct is None and len(tds) >= 4:
            pct = _parse_pct(tds[-1])
        if pct is None:
            continue

        rows.append(
            {
                "date": trade_date,
                "code": stock_code,
                "participant_id": participant_id,
                "pct": pct,
            }
        )

    return rows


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
    parser.add_argument("--sleep", type=float, default=0.8, help="每隻股票請求間隔秒數")
    args = parser.parse_args()

    codes = load_universe(UNIVERSE_PATH)
    if args.offset > 0:
        codes = codes[args.offset :]
    if args.limit > 0:
        codes = codes[: args.limit]

    print(f"[開始] 日期={args.date}，目標股票數={len(codes)}")

    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)

    all_rows: list[dict] = []
    discovered_names: dict[str, str] = {}

    for idx, code in enumerate(codes, start=1):
        try:
            rows = fetch_stock_ccass_rows(session, code, args.date)
            if rows:
                all_rows.extend(rows)
            if idx % 20 == 0 or idx == len(codes):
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
