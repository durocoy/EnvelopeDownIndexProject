"""
키움 REST 시세 데이터를 로컬 Parquet 저장소에 모으고 조회하는 도구입니다.

저장 경로는 데이터 단위, 봉 간격, 시장, 종목, 연/월 기준으로 나뉩니다.
DuckDB가 설치되어 있으면 Parquet 파일을 빠르게 조회하고, 없으면 pandas로
대체 조회합니다.

실패 기록은 market_data/collection_failures.csv에 저장됩니다.
reason=error는 API timeout, 네트워크, HTTP 오류처럼 호출/처리 중 예외가 난
경우입니다. reason=no_data는 API 호출은 끝났지만, 응답 파싱과 기간 필터 후
저장할 row가 0건인 경우입니다. no_data는 일시적으로 줄어들 수 있으므로
retry-failed로 재시도할 수 있습니다.

Examples:
    .venv/bin/python market_data_store.py collect --unit minute --interval 10 \
        --symbols 005930,000660 --start 2025-05-01 --end 2026-05-29

    .venv/bin/python market_data_store.py collect --unit day \
        --symbols 005930 --start 2024-01-01 --end 2026-05-29

    .venv/bin/python market_data_store.py inspect --unit minute --interval 10 \
        --symbol 005930

    .venv/bin/python market_data_store.py query --unit minute --interval 10 \
        --symbol 005930 --start 2026-05-29 --end 2026-05-29
"""

from __future__ import annotations

import argparse
import os
import ssl
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, time as dt_time, timedelta
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
from dotenv import load_dotenv
from tqdm import tqdm


ssl._create_default_https_context = ssl._create_unverified_context

SOURCE = "kiwoom"
DEFAULT_MARKET = "KRX"
DEFAULT_ROOT = Path("market_data")
EARLIEST_SUPPORTED_START = datetime(1900, 1, 1)
MINUTE_API_ID = "ka10080"
DAILY_API_ID = "ka10081"
STOCK_LIST_API_ID = "ka10099"

BAR_UNITS = {"minute", "day", "week", "month", "year", "second"}
SUPPORTED_COLLECT_UNITS = {"minute", "day"}
SYMBOL_SOURCES = {"kiwoom", "fdr"}
KIWOOM_MARKET_CODES = {
    "KOSPI": ("0",),
    "KOSDAQ": ("10",),
    "KRX": ("0", "10"),
}
DEFAULT_INCLUDE_MARKET_NAMES = {"거래소", "코스닥"}
SUMMARY_DETAIL_LIMIT = 30
COLLECT_METADATA_DETAIL_LIMIT = 10

PROGRESS_BAR_FORMAT = "{l_bar}{bar:28}| {n_fmt:>4}/{total_fmt:<4} [{elapsed}<{remaining}, {rate_fmt}] {postfix}"
ACTION_LABELS = {
    "empty": "new",
    "force": "force",
    "covered": "skip",
    "update_latest": "latest",
    "backfill_all": "backfill",
    "backfill_overlap": "overlap",
    "extend_latest": "extend",
    "error": "error",
}


@dataclass(frozen=True)
class DataRequest:
    unit: str
    interval: int
    symbols: tuple[str, ...]
    start: datetime
    end: datetime
    market: str = DEFAULT_MARKET
    source: str = SOURCE
    adjusted: bool = True
    max_pages: int | None = None
    force: bool = False
    lookback_days: int = 1
    latest_only: bool = False
    start_was_provided: bool = False
    end_was_provided: bool = False


def parse_date_or_datetime(value: str, end_of_day: bool = False) -> datetime:
    value = value.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            parsed = datetime.strptime(value, fmt)
            if fmt == "%Y-%m-%d" and end_of_day:
                return datetime.combine(parsed.date(), dt_time(23, 59, 59))
            return parsed
        except ValueError:
            pass
    raise ValueError(f"Unsupported date/datetime format: {value}")


def normalize_symbol(symbol: str) -> str:
    return str(symbol).strip().zfill(6)


def normalize_market(market: str) -> str:
    market = market.strip().upper()
    if market in {"ALL", "KRX", "KOREA"}:
        return "KRX"
    return market


def short_action(action: str) -> str:
    return ACTION_LABELS.get(action, action[:8])


def format_progress_postfix(symbol: str, action: str, stored: int, fetched: int = 0, written: int = 0) -> str:
    return (
        f"sym={symbol:<6} "
        f"act={short_action(action):<8} "
        f"old={stored:>7,d} "
        f"get={fetched:>7,d} "
        f"put={written:>7,d}"
    )


def load_market_symbols_fdr(market: str) -> tuple[str, ...]:
    try:
        import FinanceDataReader as fdr
    except ImportError as exc:
        raise RuntimeError(
            "FinanceDataReader is required for --all-symbols. "
            "Install it or pass --symbols explicitly."
        ) from exc

    listing_market = normalize_market(market)
    listing = fdr.StockListing(listing_market)
    listing.columns = [str(c).strip() for c in listing.columns]
    code_col = next((c for c in listing.columns if "code" in c.lower()), None)
    if code_col is None:
        raise RuntimeError(f"Could not find code column in StockListing({market!r}).")
    return tuple(normalize_symbol(code) for code in listing[code_col].dropna().astype(str))


def is_default_kiwoom_stock(row: dict, include_reit: bool = False, include_etf: bool = False, include_etn: bool = False) -> bool:
    market_name = str(row.get("marketName", "")).strip()
    if market_name in DEFAULT_INCLUDE_MARKET_NAMES:
        return True
    if include_reit and market_name == "리츠":
        return True
    if include_etf and market_name == "ETF":
        return True
    if include_etn and market_name.startswith("ETN"):
        return True
    return False


def classify_kiwoom_instrument(row: dict) -> str:
    market_name = str(row.get("marketName", "")).strip()
    name = str(row.get("name", "")).strip()
    if market_name == "ETF":
        return "etf"
    if market_name.startswith("ETN"):
        return "etn"
    if market_name == "리츠":
        return "reit"
    if "스팩" in name:
        return "spac_candidate"
    if market_name in {"거래소", "코스닥"}:
        return "stock"
    return "other"


def normalize_kiwoom_symbol_metadata(df: pd.DataFrame, market: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=[
                "symbol",
                "name",
                "source",
                "requested_market",
                "market_code",
                "market_name",
                "kind",
                "up_name",
                "audit_info",
                "state",
                "instrument_type",
                "is_spac_candidate",
                "include_default",
                "fetched_at",
            ]
        )
    out = df.copy()
    out["symbol"] = out["code"].astype(str).map(normalize_symbol)
    out["name"] = out.get("name", "").astype(str)
    out["source"] = SOURCE
    out["requested_market"] = normalize_market(market)
    out["market_code"] = out.get("marketCode", "").astype(str)
    out["market_name"] = out.get("marketName", "").astype(str)
    out["kind"] = out.get("kind", "").astype(str)
    out["up_name"] = out.get("upName", "").astype(str)
    out["audit_info"] = out.get("auditInfo", "").astype(str)
    out["state"] = out.get("state", "").astype(str)
    out["instrument_type"] = out.apply(lambda row: classify_kiwoom_instrument(row.to_dict()), axis=1)
    out["is_spac_candidate"] = out["instrument_type"] == "spac_candidate"
    out["include_default"] = out["instrument_type"] == "stock"
    out["fetched_at"] = datetime.now().replace(microsecond=0)
    cols = [
        "symbol",
        "name",
        "source",
        "requested_market",
        "market_code",
        "market_name",
        "kind",
        "up_name",
        "audit_info",
        "state",
        "instrument_type",
        "is_spac_candidate",
        "include_default",
        "fetched_at",
    ]
    return out[cols].drop_duplicates(subset=["symbol"], keep="last").sort_values("symbol").reset_index(drop=True)


def to_int(value) -> int:
    return abs(int(str(value).replace("+", "").replace(",", "")))


def parquet_root(root: Path, req: DataRequest, symbol: str) -> Path:
    return (
        root
        / "bars"
        / f"source={req.source}"
        / f"unit={req.unit}"
        / f"interval={req.interval}"
        / f"market={req.market}"
        / f"symbol={symbol}"
    )


def bar_market_root(root: Path, unit: str, interval: int, market: str = DEFAULT_MARKET, source: str = SOURCE) -> Path:
    return root / "bars" / f"source={source}" / f"unit={unit}" / f"interval={interval}" / f"market={normalize_market(market)}"


def symbol_metadata_path(root: Path, source: str = SOURCE, market: str = DEFAULT_MARKET) -> Path:
    return root / "symbols" / f"source={source}" / f"market={normalize_market(market)}" / "symbols.parquet"


def symbol_metadata_snapshot_path(root: Path, source: str = SOURCE, market: str = DEFAULT_MARKET) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return root / "symbols" / f"source={source}" / f"market={normalize_market(market)}" / "snapshots" / f"symbols_{stamp}.parquet"


def partition_path(root: Path, req: DataRequest, symbol: str, ts: datetime) -> Path:
    base = parquet_root(root, req, symbol)
    if req.unit in {"minute", "second", "tick"}:
        return base / f"year={ts.year:04d}" / f"month={ts.month:02d}" / "part.parquet"
    return base / f"year={ts.year:04d}" / "part.parquet"


def dedupe_and_sort(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    keys = ["source", "market", "symbol", "unit", "interval", "timestamp"]
    return (
        df.drop_duplicates(subset=keys, keep="last")
        .sort_values(["symbol", "timestamp"])
        .reset_index(drop=True)
    )


def write_partitioned_parquet(root: Path, req: DataRequest, symbol: str, df: pd.DataFrame) -> int:
    if df.empty:
        return 0

    written = 0
    df = dedupe_and_sort(df.copy())
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    for ts, part_df in df.groupby(df["timestamp"].dt.to_period("M" if req.unit in {"minute", "second", "tick"} else "Y")):
        sample_ts = part_df["timestamp"].iloc[0].to_pydatetime()
        path = partition_path(root, req, symbol, sample_ts)
        path.parent.mkdir(parents=True, exist_ok=True)

        if path.exists():
            old = pd.read_parquet(path)
            merged = dedupe_and_sort(pd.concat([old, part_df], ignore_index=True))
        else:
            merged = dedupe_and_sort(part_df)

        tmp_path = path.with_suffix(".tmp.parquet")
        merged.to_parquet(tmp_path, index=False)
        tmp_path.replace(path)
        written += len(part_df)

    return written


class KiwoomREST:
    def __init__(
        self,
        app_key: str,
        app_secret: str,
        mock: bool = False,
        tr_delay: float = 0.21,
        request_timeout: float = 30.0,
        max_retries: int = 3,
        retry_sleep: float = 2.0,
    ):
        self.base_url = "https://mockapi.kiwoom.com" if mock else "https://api.kiwoom.com"
        self.app_key = app_key
        self.app_secret = app_secret
        self.tr_delay = tr_delay
        self.request_timeout = request_timeout
        self.max_retries = max_retries
        self.retry_sleep = retry_sleep
        self.session = requests.Session()
        self.token: str | None = None
        self.token_exp: float = 0

    def login(self) -> None:
        resp = self.session.post(
            f"{self.base_url}/oauth2/token",
            headers={"Content-Type": "application/json;charset=UTF-8"},
            json={
                "grant_type": "client_credentials",
                "appkey": self.app_key,
                "secretkey": self.app_secret,
            },
            timeout=self.request_timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        self.token = data["token"]
        expires_in = int(data.get("expires_in", 86400))
        self.token_exp = time.time() + expires_in - 60

    def ensure_token(self) -> None:
        if self.token is None or time.time() >= self.token_exp:
            self.login()

    def request_chart(self, api_id: str, body: dict, cont_yn: str = "N", next_key: str = "") -> tuple[dict, requests.structures.CaseInsensitiveDict]:
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                self.ensure_token()
                headers = {
                    "Content-Type": "application/json;charset=UTF-8",
                    "Authorization": f"Bearer {self.token}",
                    "api-id": api_id,
                    "cont-yn": cont_yn,
                    "next-key": next_key,
                }
                resp = self.session.post(
                    f"{self.base_url}/api/dostk/chart",
                    headers=headers,
                    json=body,
                    timeout=self.request_timeout,
                )
                if resp.status_code == 401:
                    self.token = None
                    self.ensure_token()
                    headers["Authorization"] = f"Bearer {self.token}"
                    resp = self.session.post(
                        f"{self.base_url}/api/dostk/chart",
                        headers=headers,
                        json=body,
                        timeout=self.request_timeout,
                    )
                resp.raise_for_status()
                time.sleep(self.tr_delay)
                return resp.json(), resp.headers
            except requests.exceptions.RequestException as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                self.session = requests.Session()
                time.sleep(self.retry_sleep * attempt)
        raise last_error if last_error else RuntimeError("Kiwoom request failed.")

    def request_stock_info(self, api_id: str, body: dict, cont_yn: str = "N", next_key: str = "") -> tuple[dict, requests.structures.CaseInsensitiveDict]:
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                self.ensure_token()
                headers = {
                    "Content-Type": "application/json;charset=UTF-8",
                    "Authorization": f"Bearer {self.token}",
                    "api-id": api_id,
                    "cont-yn": cont_yn,
                    "next-key": next_key,
                }
                resp = self.session.post(
                    f"{self.base_url}/api/dostk/stkinfo",
                    headers=headers,
                    json=body,
                    timeout=self.request_timeout,
                )
                if resp.status_code == 401:
                    self.token = None
                    self.ensure_token()
                    headers["Authorization"] = f"Bearer {self.token}"
                    resp = self.session.post(
                        f"{self.base_url}/api/dostk/stkinfo",
                        headers=headers,
                        json=body,
                        timeout=self.request_timeout,
                    )
                resp.raise_for_status()
                time.sleep(self.tr_delay)
                return resp.json(), resp.headers
            except requests.exceptions.RequestException as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                self.session = requests.Session()
                time.sleep(self.retry_sleep * attempt)
        raise last_error if last_error else RuntimeError("Kiwoom stock-info request failed.")

    def fetch_stock_list(
        self,
        market: str,
        include_reit: bool = False,
        include_etf: bool = False,
        include_etn: bool = False,
    ) -> pd.DataFrame:
        market = normalize_market(market)
        market_codes = KIWOOM_MARKET_CODES.get(market)
        if market_codes is None:
            raise ValueError(f"Kiwoom symbol list supports KRX, KOSPI, KOSDAQ. Got: {market}")

        frames = []
        for market_code in market_codes:
            data, _ = self.request_stock_info(STOCK_LIST_API_ID, {"mrkt_tp": market_code})
            rows = data.get("list", [])
            if rows:
                frames.append(pd.DataFrame(rows))
        if not frames:
            return pd.DataFrame(columns=["code", "name", "marketName", "marketCode", "kind"])

        out = pd.concat(frames, ignore_index=True)
        out["code"] = out["code"].astype(str).map(normalize_symbol)
        metadata = normalize_kiwoom_symbol_metadata(out, market)
        keep_types = {"stock"}
        if include_reit:
            keep_types.add("reit")
        if include_etf:
            keep_types.add("etf")
        if include_etn:
            keep_types.add("etn")
        metadata = metadata[metadata["instrument_type"].isin(keep_types)]
        return metadata.rename(
            columns={
                "symbol": "code",
                "market_name": "marketName",
                "market_code": "marketCode",
                "up_name": "upName",
            }
        )

    def fetch_stock_symbols(
        self,
        market: str,
        include_reit: bool = False,
        include_etf: bool = False,
        include_etn: bool = False,
    ) -> tuple[str, ...]:
        listing = self.fetch_stock_list(market, include_reit=include_reit, include_etf=include_etf, include_etn=include_etn)
        return tuple(listing["code"].astype(str))

    def fetch_minute_bars(self, symbol: str, interval: int, start: datetime, end: datetime, adjusted: bool = True, max_pages: int | None = None) -> pd.DataFrame:
        body = {
            "stk_cd": symbol,
            "tic_scope": str(interval),
            "upd_stkpc_tp": "1" if adjusted else "0",
        }
        rows = []
        cont_yn = "N"
        next_key = ""

        pages = range(max_pages) if max_pages is not None else iter(int, 1)
        for _ in pages:
            data, headers = self.request_chart(MINUTE_API_ID, body, cont_yn, next_key)
            candles = data.get("stk_min_pole_chart_qry", [])
            if not candles:
                break

            reached_start = False
            for candle in candles:
                try:
                    ts = datetime.strptime(candle["cntr_tm"], "%Y%m%d%H%M%S")
                except Exception:
                    continue

                if ts < start:
                    reached_start = True
                    break
                if ts > end:
                    continue

                rows.append(
                    {
                        "timestamp": ts,
                        "open": to_int(candle["open_pric"]),
                        "high": to_int(candle["high_pric"]),
                        "low": to_int(candle["low_pric"]),
                        "close": to_int(candle["cur_prc"]),
                        "volume": to_int(candle["trde_qty"]),
                    }
                )

            if reached_start:
                break

            cont_yn = headers.get("cont-yn", "N")
            next_key = headers.get("next-key", "")
            if cont_yn != "Y" or not next_key:
                break

        return pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True) if rows else pd.DataFrame()

    def fetch_daily_bars(self, symbol: str, start: datetime, end: datetime, adjusted: bool = True, max_pages: int | None = None) -> pd.DataFrame:
        body = {
            "stk_cd": symbol,
            "base_dt": end.strftime("%Y%m%d"),
            "upd_stkpc_tp": "1" if adjusted else "0",
        }
        rows = []
        cont_yn = "N"
        next_key = ""

        pages = range(max_pages) if max_pages is not None else iter(int, 1)
        for _ in pages:
            data, headers = self.request_chart(DAILY_API_ID, body, cont_yn, next_key)
            candles = data.get("stk_dt_pole_chart_qry", [])
            if not candles:
                break

            reached_start = False
            for candle in candles:
                try:
                    ts = datetime.strptime(candle["dt"], "%Y%m%d")
                except Exception:
                    continue

                if ts < start:
                    reached_start = True
                    break
                if ts > end:
                    continue

                close = to_int(candle["cur_prc"])
                volume = to_int(candle["trde_qty"])
                trading_value = to_int(candle.get("trde_prica", 0))
                if trading_value == 0:
                    trading_value = close * volume

                rows.append(
                    {
                        "timestamp": ts,
                        "open": to_int(candle["open_pric"]),
                        "high": to_int(candle["high_pric"]),
                        "low": to_int(candle["low_pric"]),
                        "close": close,
                        "volume": volume,
                        "trading_value": trading_value,
                    }
                )

            if reached_start:
                break

            cont_yn = headers.get("cont-yn", "N")
            next_key = headers.get("next-key", "")
            if cont_yn != "Y" or not next_key:
                break

        return pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True) if rows else pd.DataFrame()


class MarketDataStore:
    def __init__(self, root: Path = DEFAULT_ROOT):
        self.root = Path(root)

    def save_symbol_metadata(self, metadata: pd.DataFrame, source: str = SOURCE, market: str = DEFAULT_MARKET, snapshot: bool = True) -> tuple[Path, Path | None]:
        path = symbol_metadata_path(self.root, source, market)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata.to_parquet(path, index=False)
        snapshot_file = None
        if snapshot:
            snapshot_file = symbol_metadata_snapshot_path(self.root, source, market)
            snapshot_file.parent.mkdir(parents=True, exist_ok=True)
            metadata.to_parquet(snapshot_file, index=False)
        return path, snapshot_file

    def load_symbol_metadata(self, source: str = SOURCE, market: str = DEFAULT_MARKET) -> pd.DataFrame:
        path = symbol_metadata_path(self.root, source, market)
        if not path.exists():
            return pd.DataFrame()
        return pd.read_parquet(path)

    @property
    def failure_log_path(self) -> Path:
        return self.root / "collection_failures.csv"

    def load_failures(self, unit: str | None = None, interval: int | None = None, market: str | None = None, source: str = SOURCE) -> pd.DataFrame:
        path = self.failure_log_path
        if not path.exists():
            return pd.DataFrame()
        df = pd.read_csv(path, dtype={"symbol": str})
        if df.empty:
            return df
        if source:
            df = df[df["source"] == source]
        if unit:
            df = df[df["unit"] == unit]
        if interval is not None:
            df = df[df["interval"] == interval]
        if market:
            df = df[df["market"] == normalize_market(market)]
        return df.reset_index(drop=True)

    def save_failures(self, failures: pd.DataFrame) -> None:
        path = self.failure_log_path
        path.parent.mkdir(parents=True, exist_ok=True)
        if failures.empty:
            if path.exists():
                path.unlink()
            return
        failures.to_csv(path, index=False, encoding="utf-8-sig")

    def record_failure(
        self,
        req: DataRequest,
        symbol: str,
        reason: str,
        error: str,
        collect_start: datetime | None,
        collect_end: datetime | None,
        action: str,
    ) -> None:
        # 같은 종목/단위/간격/시장 실패는 하나의 최신 기록으로 유지하고 재시도 횟수만 올립니다.
        row = {
            "failed_at": datetime.now().replace(microsecond=0).isoformat(sep=" "),
            "source": req.source,
            "market": req.market,
            "unit": req.unit,
            "interval": req.interval,
            "symbol": symbol,
            "reason": reason,
            "action": action,
            "error": error,
            "collect_start": collect_start.isoformat(sep=" ") if collect_start else "",
            "collect_end": collect_end.isoformat(sep=" ") if collect_end else "",
            "attempt_count": 1,
        }
        old = self.load_failures()
        if old.empty:
            self.save_failures(pd.DataFrame([row]))
            return
        key = (
            (old["source"] == row["source"])
            & (old["market"] == row["market"])
            & (old["unit"] == row["unit"])
            & (old["interval"] == row["interval"])
            & (old["symbol"] == row["symbol"])
        )
        if key.any():
            attempt_count = int(old.loc[key, "attempt_count"].fillna(0).astype(int).max()) + 1
            old = old.loc[~key].copy()
            row["attempt_count"] = attempt_count
        updated = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
        self.save_failures(updated)

    def clear_failure(self, req: DataRequest, symbol: str) -> None:
        old = self.load_failures()
        if old.empty:
            return
        key = (
            (old["source"] == req.source)
            & (old["market"] == req.market)
            & (old["unit"] == req.unit)
            & (old["interval"] == req.interval)
            & (old["symbol"] == symbol)
        )
        if key.any():
            self.save_failures(old.loc[~key].copy())

    def add_common_columns(self, df: pd.DataFrame, req: DataRequest, symbol: str) -> pd.DataFrame:
        if df.empty:
            return df
        out = df.copy()
        out["source"] = req.source
        out["market"] = req.market
        out["symbol"] = symbol
        out["unit"] = req.unit
        out["interval"] = req.interval
        out["adjusted"] = req.adjusted
        out["fetched_at"] = datetime.now().replace(microsecond=0)
        if "trading_value" not in out.columns:
            out["trading_value"] = out["close"] * out["volume"]
        cols = [
            "source",
            "market",
            "symbol",
            "unit",
            "interval",
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "trading_value",
            "adjusted",
            "fetched_at",
        ]
        return out[cols]

    def coverage(self, unit: str, interval: int, symbol: str, market: str = DEFAULT_MARKET, source: str = SOURCE) -> tuple[pd.Timestamp | None, pd.Timestamp | None, int]:
        summary = self.inspect(unit, interval, symbol, market, source)
        if summary.empty:
            return None, None, 0
        return summary["start"].min(), summary["end"].max(), int(summary["rows"].sum())

    def collect_window_for_symbol(self, req: DataRequest, symbol: str) -> tuple[datetime | None, str, pd.Timestamp | None, pd.Timestamp | None, int]:
        stored_start, stored_end, stored_rows = self.coverage(
            req.unit, req.interval, symbol, req.market, req.source
        )
        if req.force or stored_start is None or stored_end is None:
            return req.start, "force" if req.force else "empty", stored_start, stored_end, stored_rows

        stored_start_dt = pd.Timestamp(stored_start).to_pydatetime()
        stored_end_dt = pd.Timestamp(stored_end).to_pydatetime()
        start_is_covered = stored_start_dt <= req.start or stored_start_dt.date() <= req.start.date()
        end_is_covered = stored_end_dt >= req.end or stored_end_dt.date() >= req.end.date()

        if req.start_was_provided and start_is_covered and end_is_covered:
            return None, "covered", stored_start, stored_end, stored_rows

        if not req.start_was_provided and req.latest_only:
            lookback_start = stored_end_dt - timedelta(days=max(req.lookback_days, 0))
            return max(EARLIEST_SUPPORTED_START, lookback_start), "update_latest", stored_start, stored_end, stored_rows

        if not req.start_was_provided:
            return EARLIEST_SUPPORTED_START, "backfill_all", stored_start, stored_end, stored_rows

        if not start_is_covered:
            return req.start, "backfill_overlap", stored_start, stored_end, stored_rows

        if not end_is_covered:
            lookback_start = stored_end_dt - timedelta(days=max(req.lookback_days, 0))
            return max(req.start, lookback_start), "extend_latest", stored_start, stored_end, stored_rows

        return None, "covered", stored_start, stored_end, stored_rows

    def collect(self, client: KiwoomREST, req: DataRequest, verbose: bool = False) -> pd.DataFrame:
        if req.unit not in BAR_UNITS and req.unit != "tick":
            raise ValueError(f"Unsupported unit: {req.unit}")
        if req.unit not in SUPPORTED_COLLECT_UNITS:
            raise NotImplementedError(
                f"Collection for unit={req.unit!r} is not implemented yet. "
                "The store layout already supports it; add the Kiwoom API parser for this unit."
            )

        summaries = []
        iterator = (
            tqdm(req.symbols, ncols=140, unit="symbol", bar_format=PROGRESS_BAR_FORMAT, dynamic_ncols=False)
            if verbose
            else req.symbols
        )
        for symbol in iterator:
            collect_start, action, stored_start, stored_end, stored_rows = self.collect_window_for_symbol(req, symbol)
            if verbose:
                iterator.set_postfix_str(format_progress_postfix(symbol, action, stored_rows), refresh=True)
            if collect_start is None:
                self.clear_failure(req, symbol)
                summaries.append(
                    {
                        "symbol": symbol,
                        "action": action,
                        "error": "",
                        "stored_rows": stored_rows,
                        "stored_start": stored_start,
                        "stored_end": stored_end,
                        "collect_start": pd.NaT,
                        "collect_end": pd.NaT,
                        "rows_fetched": 0,
                        "rows_written": 0,
                        "start": pd.NaT,
                        "end": pd.NaT,
                    }
                )
                if verbose:
                    iterator.set_postfix_str(format_progress_postfix(symbol, action, stored_rows), refresh=True)
                continue

            try:
                if req.unit == "minute":
                    raw = client.fetch_minute_bars(symbol, req.interval, collect_start, req.end, req.adjusted, req.max_pages)
                elif req.unit == "day":
                    raw = client.fetch_daily_bars(symbol, collect_start, req.end, req.adjusted, req.max_pages)
                else:
                    raw = pd.DataFrame()
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                self.record_failure(req, symbol, "error", error, collect_start, req.end, action)
                if verbose:
                    iterator.set_postfix_str(format_progress_postfix(symbol, "error", stored_rows), refresh=True)
                    tqdm.write(f"{symbol} 수집 실패: {error}")
                summaries.append(
                    {
                        "symbol": symbol,
                        "action": "error",
                        "error": error,
                        "stored_rows": stored_rows,
                        "stored_start": stored_start,
                        "stored_end": stored_end,
                        "collect_start": collect_start,
                        "collect_end": req.end,
                        "rows_fetched": 0,
                        "rows_written": 0,
                        "start": pd.NaT,
                        "end": pd.NaT,
                    }
                )
                continue

            df = self.add_common_columns(raw, req, symbol)
            rows_written = write_partitioned_parquet(self.root, req, symbol, df)
            if df.empty:
                # API 호출은 끝났지만 저장 가능한 row가 0건이면 no_data로 남깁니다.
                self.record_failure(req, symbol, "no_data", "수집된 row가 없습니다.", collect_start, req.end, action)
            else:
                self.clear_failure(req, symbol)
            if verbose:
                iterator.set_postfix_str(format_progress_postfix(symbol, action, stored_rows, len(df), rows_written), refresh=True)
            summaries.append(
                {
                    "symbol": symbol,
                    "action": action,
                    "error": "",
                    "stored_rows": stored_rows,
                    "stored_start": stored_start,
                    "stored_end": stored_end,
                    "collect_start": collect_start,
                    "collect_end": req.end,
                    "rows_fetched": len(df),
                    "rows_written": rows_written,
                    "start": df["timestamp"].min() if not df.empty else pd.NaT,
                    "end": df["timestamp"].max() if not df.empty else pd.NaT,
                }
            )

        return pd.DataFrame(summaries)

    def _bar_base_path(self, unit: str, interval: int, symbol: str, market: str = DEFAULT_MARKET, source: str = SOURCE) -> Path:
        symbol = normalize_symbol(symbol)
        return self.root / "bars" / f"source={source}" / f"unit={unit}" / f"interval={interval}" / f"market={market}" / f"symbol={symbol}"

    def known_symbols(self, unit: str, interval: int, market: str = DEFAULT_MARKET, source: str = SOURCE) -> tuple[str, ...]:
        symbols = set()
        base = bar_market_root(self.root, unit, interval, market, source)
        if base.exists():
            for path in base.glob("symbol=*"):
                if path.is_dir():
                    symbols.add(path.name.split("=", 1)[1])
        failures = self.load_failures(unit=unit, interval=interval, market=market, source=source)
        if not failures.empty:
            symbols.update(failures["symbol"].astype(str).map(normalize_symbol))
        return tuple(sorted(symbols))

    def coverage_summary(
        self,
        unit: str,
        interval: int,
        market: str = DEFAULT_MARKET,
        source: str = SOURCE,
        symbols: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        symbols_tuple = tuple(sorted({normalize_symbol(s) for s in symbols})) if symbols is not None else self.known_symbols(unit, interval, market, source)
        rows = [{"symbol": symbol, "rows": 0, "start": pd.NaT, "end": pd.NaT} for symbol in symbols_tuple]
        summary = pd.DataFrame(rows)
        if summary.empty:
            return summary

        base = bar_market_root(self.root, unit, interval, market, source)
        pattern = str(base / "symbol=*" / "**" / "*.parquet")
        files = list(base.glob("symbol=*/**/*.parquet")) if base.exists() else []
        if files:
            try:
                import duckdb

                con = duckdb.connect()
                stored = con.execute(
                    """
                    SELECT
                        symbol,
                        count(*)::BIGINT AS rows,
                        min(timestamp) AS start,
                        max(timestamp) AS end
                    FROM read_parquet(?, hive_partitioning=true)
                    GROUP BY symbol
                    ORDER BY symbol
                    """,
                    [pattern],
                ).df()
            except Exception:
                stored_rows = []
                for symbol in symbols_tuple:
                    start, end, row_count = self.coverage(unit, interval, symbol, market, source)
                    if row_count:
                        stored_rows.append({"symbol": symbol, "rows": row_count, "start": start, "end": end})
                stored = pd.DataFrame(stored_rows)

            if not stored.empty:
                stored["symbol"] = stored["symbol"].astype(str).map(normalize_symbol)
                summary = summary.drop(columns=["rows", "start", "end"]).merge(stored, on="symbol", how="left")
                summary["rows"] = summary["rows"].fillna(0).astype("int64")

        summary["start"] = pd.to_datetime(summary["start"], errors="coerce")
        summary["end"] = pd.to_datetime(summary["end"], errors="coerce")
        return summary.sort_values("symbol").reset_index(drop=True)

    def coverage_report(
        self,
        unit: str,
        interval: int,
        market: str = DEFAULT_MARKET,
        source: str = SOURCE,
        symbols: Iterable[str] | None = None,
        min_rows: int = 1,
        required_start: datetime | None = None,
        required_end: datetime | None = None,
    ) -> pd.DataFrame:
        report = self.coverage_summary(unit, interval, market, source, symbols)
        if report.empty:
            return report

        failures = self.load_failures(unit=unit, interval=interval, market=market, source=source)
        if failures.empty:
            failures = pd.DataFrame(columns=["symbol", "reason", "attempt_count", "failed_at", "error"])
        failure_cols = ["symbol", "reason", "attempt_count", "failed_at", "error"]
        failures = failures[[col for col in failure_cols if col in failures.columns]].copy()
        if not failures.empty:
            failures["symbol"] = failures["symbol"].astype(str).map(normalize_symbol)
            failures = failures.rename(columns={"reason": "failure_reason", "error": "failure_error"})
            report = report.merge(failures, on="symbol", how="left")
        else:
            report["failure_reason"] = ""
            report["attempt_count"] = pd.NA
            report["failed_at"] = ""
            report["failure_error"] = ""

        for col in ("failure_reason", "failed_at", "failure_error"):
            if col not in report.columns:
                report[col] = ""
            report[col] = report[col].fillna("")
        if "attempt_count" not in report.columns:
            report["attempt_count"] = pd.NA

        statuses = []
        exclude_reasons = []
        for row in report.itertuples(index=False):
            reasons = []
            rows_count = int(row.rows)
            failure_reason = getattr(row, "failure_reason", "")
            if failure_reason:
                reasons.append(f"failure:{failure_reason}")
            if rows_count == 0:
                reasons.append("missing_data")
            elif rows_count < min_rows:
                reasons.append(f"rows_lt_{min_rows}")
            if required_start is not None and pd.notna(row.start) and pd.Timestamp(row.start).to_pydatetime() > required_start:
                reasons.append("start_after_required")
            if required_end is not None and pd.notna(row.end) and pd.Timestamp(row.end).to_pydatetime() < required_end:
                reasons.append("end_before_required")
            if required_start is not None and pd.isna(row.start):
                reasons.append("start_missing")
            if required_end is not None and pd.isna(row.end):
                reasons.append("end_missing")

            if not reasons:
                status = "ok"
            elif rows_count == 0 and failure_reason == "no_data":
                status = "no_data"
            elif rows_count == 0 and failure_reason == "error":
                status = "error"
            elif failure_reason:
                status = "partial_failed"
            elif rows_count == 0:
                status = "missing"
            else:
                status = "short"
            statuses.append(status)
            exclude_reasons.append(",".join(reasons))

        report["status"] = statuses
        report["exclude"] = report["status"] != "ok"
        report["exclude_reason"] = exclude_reasons
        cols = [
            "symbol",
            "status",
            "exclude",
            "exclude_reason",
            "rows",
            "start",
            "end",
            "failure_reason",
            "attempt_count",
            "failed_at",
            "failure_error",
        ]
        return report[cols].sort_values(["exclude", "status", "symbol"], ascending=[False, True, True]).reset_index(drop=True)

    def inspect(self, unit: str, interval: int, symbol: str, market: str = DEFAULT_MARKET, source: str = SOURCE) -> pd.DataFrame:
        files = list(self._bar_base_path(unit, interval, symbol, market, source).glob("**/*.parquet"))
        rows = []
        for path in files:
            try:
                df = pd.read_parquet(path, columns=["timestamp"])
            except Exception:
                continue
            if df.empty:
                continue
            rows.append(
                {
                    "file": str(path),
                    "rows": len(df),
                    "start": pd.to_datetime(df["timestamp"]).min(),
                    "end": pd.to_datetime(df["timestamp"]).max(),
                }
            )
        return pd.DataFrame(rows).sort_values("start").reset_index(drop=True) if rows else pd.DataFrame()

    def query_bars_pandas(self, unit: str, interval: int, symbol: str, start: datetime, end: datetime, market: str = DEFAULT_MARKET, source: str = SOURCE) -> pd.DataFrame:
        frames = []
        for path in sorted(self._bar_base_path(unit, interval, symbol, market, source).glob("**/*.parquet")):
            df = pd.read_parquet(path)
            if df.empty:
                continue
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df = df[(df["timestamp"] >= start) & (df["timestamp"] <= end)]
            if not df.empty:
                frames.append(df)
        if not frames:
            return pd.DataFrame()
        out = pd.concat(frames, ignore_index=True)
        cols = ["timestamp", "open", "high", "low", "close", "volume", "trading_value"]
        return out[cols].sort_values("timestamp").reset_index(drop=True)

    def query_bars(self, unit: str, interval: int, symbol: str, start: datetime, end: datetime, market: str = DEFAULT_MARKET, source: str = SOURCE) -> pd.DataFrame:
        try:
            import duckdb
        except ImportError:
            return self.query_bars_pandas(unit, interval, symbol, start, end, market, source)

        base = self._bar_base_path(unit, interval, symbol, market, source)
        pattern = str(base / "**" / "*.parquet")
        con = duckdb.connect()
        return con.execute(
            """
            SELECT timestamp, open, high, low, close, volume, trading_value
            FROM read_parquet(?)
            WHERE timestamp BETWEEN ? AND ?
            ORDER BY timestamp
            """,
            [pattern, start, end],
        ).df()


def build_request(args: argparse.Namespace, client: KiwoomREST | None = None) -> DataRequest:
    unit = args.unit.lower()
    interval = args.interval
    if unit == "day":
        interval = 1
    if args.all_symbols and args.symbols:
        raise ValueError("Use either --symbols or --all-symbols, not both.")
    if args.all_symbols:
        symbol_source = getattr(args, "symbol_source", "kiwoom")
        if symbol_source == "kiwoom":
            metadata = getattr(args, "_symbol_metadata", None)
            if metadata is None or metadata.empty:
                if client is None:
                    raise ValueError("Kiwoom client is required for --symbol-source kiwoom.")
                metadata = client.fetch_stock_list(args.market)
                metadata = metadata.rename(
                    columns={
                        "code": "symbol",
                        "marketName": "market_name",
                        "marketCode": "market_code",
                        "upName": "up_name",
                    }
                )
            keep_types = {"stock"}
            if getattr(args, "include_reit", False):
                keep_types.add("reit")
            if getattr(args, "include_etf", False):
                keep_types.add("etf")
            if getattr(args, "include_etn", False):
                keep_types.add("etn")
            symbols = tuple(metadata.loc[metadata["instrument_type"].isin(keep_types), "symbol"].astype(str))
        elif symbol_source == "fdr":
            symbols = load_market_symbols_fdr(args.market)
        else:
            raise ValueError(f"Unsupported symbol source: {symbol_source}")
    elif args.symbols:
        symbols = tuple(normalize_symbol(s) for s in args.symbols.split(",") if s.strip())
    else:
        symbols = ()
    if not symbols:
        raise ValueError("Pass --symbols or use --all-symbols.")
    return DataRequest(
        unit=unit,
        interval=interval,
        symbols=symbols,
        start=parse_date_or_datetime(args.start) if args.start else EARLIEST_SUPPORTED_START,
        end=parse_date_or_datetime(args.end, end_of_day=True) if args.end else datetime.now(),
        market=normalize_market(args.market),
        adjusted=not args.raw_price,
        max_pages=args.max_pages,
        force=args.force,
        lookback_days=args.lookback_days,
        latest_only=args.latest_only,
        start_was_provided=args.start is not None,
        end_was_provided=args.end is not None,
    )


def build_retry_failed_request(args: argparse.Namespace, store: MarketDataStore) -> DataRequest:
    unit = args.unit.lower()
    interval = 1 if unit == "day" else args.interval
    market = normalize_market(args.market)
    failures = store.load_failures(unit=unit, interval=interval, market=market)
    if args.reason:
        failures = failures[failures["reason"] == args.reason]
    if failures.empty:
        raise ValueError("재시도할 실패 기록이 없습니다.")
    symbols = tuple(sorted(failures["symbol"].astype(str).map(normalize_symbol).unique()))
    return DataRequest(
        unit=unit,
        interval=interval,
        symbols=symbols,
        start=parse_date_or_datetime(args.start) if args.start else EARLIEST_SUPPORTED_START,
        end=parse_date_or_datetime(args.end, end_of_day=True) if args.end else datetime.now(),
        market=market,
        adjusted=not args.raw_price,
        max_pages=args.max_pages,
        force=args.force,
        lookback_days=args.lookback_days,
        latest_only=args.latest_only,
        start_was_provided=args.start is not None,
        end_was_provided=args.end is not None,
    )


def load_kiwoom_client(mock: bool = False, request_timeout: float = 30.0, retries: int = 3) -> KiwoomREST:
    load_dotenv(".env")
    app_key = os.getenv("KIWOOM_APP_KEY")
    app_secret = os.getenv("KIWOOM_SECRET_KEY")
    if not app_key or not app_secret:
        raise SystemExit(".env must contain KIWOOM_APP_KEY and KIWOOM_SECRET_KEY.")
    return KiwoomREST(app_key, app_secret, mock=mock, request_timeout=request_timeout, max_retries=retries)


def parse_symbols_arg(symbols: str | None) -> tuple[str, ...] | None:
    if not symbols:
        return None
    return tuple(normalize_symbol(s) for s in symbols.split(",") if s.strip())


def default_report_path(root: Path, prefix: str, unit: str, interval: int, market: str) -> Path:
    return root / "reports" / f"{prefix}_{unit}_{interval}_{normalize_market(market)}.csv"


def refresh_kiwoom_symbol_metadata(
    store: MarketDataStore,
    client: KiwoomREST,
    market: str = DEFAULT_MARKET,
    snapshot: bool = True,
) -> tuple[pd.DataFrame, Path, Path | None]:
    market = normalize_market(market)
    market_codes = KIWOOM_MARKET_CODES.get(market)
    if market_codes is None:
        raise ValueError(f"Kiwoom symbol metadata supports KRX, KOSPI, KOSDAQ. Got: {market}")

    frames = []
    for market_code in market_codes:
        data, _ = client.request_stock_info(STOCK_LIST_API_ID, {"mrkt_tp": market_code})
        rows = data.get("list", [])
        if rows:
            frames.append(pd.DataFrame(rows))
    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    metadata = normalize_kiwoom_symbol_metadata(raw, market)
    path, snapshot_path = store.save_symbol_metadata(metadata, SOURCE, market, snapshot=snapshot)
    return metadata, path, snapshot_path


def print_symbol_metadata_summary(metadata: pd.DataFrame, detail_limit: int = 30) -> None:
    if metadata.empty:
        print("종목 메타데이터가 비어 있습니다.")
        return
    print("종목 메타데이터 요약")
    print(f"  전체 종목: {len(metadata):,}개")
    if "include_default" in metadata:
        print(f"  기본 universe 포함: {int(metadata['include_default'].sum()):,}개")
        print(f"  기본 제외: {int((~metadata['include_default']).sum()):,}개")
    for col in ("market_name", "instrument_type"):
        if col in metadata:
            print(f"  {col} 분포:")
            for key, count in metadata[col].fillna("").value_counts().items():
                print(f"    {key}: {count:,}개")

    excluded = metadata[~metadata["include_default"]] if "include_default" in metadata else pd.DataFrame()
    if not excluded.empty:
        shown = excluded.head(detail_limit)
        print()
        print(f"기본 제외 종목 상위 {len(shown):,}개")
        cols = [c for c in ["symbol", "name", "market_name", "instrument_type", "state"] if c in shown.columns]
        print(shown[cols].to_string(index=False))
        if len(excluded) > len(shown):
            print(f"... 외 {len(excluded) - len(shown):,}개")


def print_collection_summary(summary: pd.DataFrame, detail_limit: int = 30) -> None:
    """종목이 많을 때는 전체 표 대신 사람이 읽을 수 있는 요약을 출력합니다."""
    if summary.empty:
        print("수집 결과가 없습니다.")
        return

    if len(summary) <= detail_limit:
        print(summary.to_string(index=False))
        return

    error_mask = summary["action"] == "error"
    covered_mask = summary["action"] == "covered"
    fetched = pd.to_numeric(summary["rows_fetched"], errors="coerce").fillna(0).astype(int)
    written = pd.to_numeric(summary["rows_written"], errors="coerce").fillna(0).astype(int)
    no_data_mask = (~error_mask) & (~covered_mask) & (fetched == 0)
    written_mask = written > 0

    print("수집 결과 요약")
    print(f"  전체 종목: {len(summary):,}개")
    print(f"  저장/갱신 성공: {int(written_mask.sum()):,}개")
    print(f"  이미 저장 범위 충족: {int(covered_mask.sum()):,}개")
    print(f"  데이터 없음(no_data, API 응답 후 저장 row 0건): {int(no_data_mask.sum()):,}개")
    print(f"  오류(error, 호출/처리 예외): {int(error_mask.sum()):,}개")
    print(f"  가져온 row: {int(fetched.sum()):,}건")
    print(f"  저장 시도 row: {int(written.sum()):,}건")

    starts = pd.to_datetime(summary.loc[summary["start"].notna(), "start"], errors="coerce")
    ends = pd.to_datetime(summary.loc[summary["end"].notna(), "end"], errors="coerce")
    if not starts.empty and not ends.empty:
        print(f"  수집 데이터 구간: {starts.min()} ~ {ends.max()}")

    action_counts = summary["action"].value_counts()
    if not action_counts.empty:
        action_text = ", ".join(f"{action}={count:,}" for action, count in action_counts.items())
        print(f"  action 분포: {action_text}")

    sample_cols = ["symbol", "action", "rows_fetched", "rows_written", "start", "end", "error"]
    sample_cols = [col for col in sample_cols if col in summary.columns]

    def print_sample(title: str, frame: pd.DataFrame) -> None:
        if frame.empty:
            return
        shown = frame.head(detail_limit)
        print()
        print(f"{title} 상위 {len(shown):,}개")
        print(shown[sample_cols].to_string(index=False))
        if len(frame) > len(shown):
            print(f"... 외 {len(frame) - len(shown):,}개")

    print_sample("오류 종목", summary.loc[error_mask])
    print_sample("데이터 없음(no_data) 종목", summary.loc[no_data_mask])
    print_sample("저장/갱신 성공 종목", summary.loc[written_mask])


def print_coverage_report(report: pd.DataFrame, detail_limit: int = 30) -> None:
    if report.empty:
        print("coverage 리포트가 비어 있습니다.")
        return

    print("Coverage 요약")
    print(f"  전체 종목: {len(report):,}개")
    print(f"  사용 가능(ok): {int((~report['exclude']).sum()):,}개")
    print(f"  제외 대상: {int(report['exclude'].sum()):,}개")
    print(f"  전체 row: {int(pd.to_numeric(report['rows'], errors='coerce').fillna(0).sum()):,}건")
    starts = pd.to_datetime(report.loc[report["start"].notna(), "start"], errors="coerce")
    ends = pd.to_datetime(report.loc[report["end"].notna(), "end"], errors="coerce")
    if not starts.empty and not ends.empty:
        print(f"  저장 구간: {starts.min()} ~ {ends.max()}")
    print("  status 분포:")
    for status, count in report["status"].value_counts().items():
        print(f"    {status}: {count:,}개")

    excluded = report[report["exclude"]]
    if not excluded.empty:
        shown = excluded.head(detail_limit)
        print()
        print(f"제외 대상 상위 {len(shown):,}개")
        print(shown[["symbol", "status", "rows", "start", "end", "failure_reason", "exclude_reason"]].to_string(index=False))
        if len(excluded) > len(shown):
            print(f"... 외 {len(excluded) - len(shown):,}개")


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", default=str(DEFAULT_ROOT), help="시세 데이터를 저장/조회할 루트 디렉터리입니다.")
    parser.add_argument("--market", default=DEFAULT_MARKET, help="종목 목록과 저장 파티션에 사용할 시장입니다. KOSPI, KOSDAQ, KRX 또는 ALL을 사용할 수 있습니다.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="키움 REST 시세 데이터를 Parquet으로 수집/조회합니다. 실패 기록은 error와 no_data로 구분해 저장합니다."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    collect = sub.add_parser("collect", help="키움 API에서 데이터를 받아 Parquet 파일로 저장합니다.")
    add_common_args(collect)
    collect.add_argument("--unit", required=True, choices=sorted(BAR_UNITS | {"tick"}))
    collect.add_argument("--interval", type=int, default=1, help="봉 간격입니다. 분봉은 5, 10, 30 같은 값을 사용합니다.")
    collect.add_argument("--symbols", help="수집할 종목코드입니다. 여러 개는 쉼표로 구분합니다. 예: 005930,000660")
    collect.add_argument("--all-symbols", action="store_true", help="--market에 해당하는 전체 종목을 수집합니다. default: Kiwoom KOSPI/KOSDAQ 일반 주식 기준")
    collect.add_argument("--symbol-source", choices=sorted(SYMBOL_SOURCES), default="kiwoom", help="전체 종목 리스트 소스입니다. kiwoom은 KONEX를 제외하고 KOSPI/KOSDAQ 기준으로 가져옵니다.")
    collect.add_argument("--include-reit", action="store_true", help="Kiwoom 종목 리스트에서 리츠를 포함합니다.")
    collect.add_argument("--include-etf", action="store_true", help="Kiwoom 종목 리스트에서 ETF를 포함합니다.")
    collect.add_argument("--include-etn", action="store_true", help="Kiwoom 종목 리스트에서 ETN을 포함합니다.")
    collect.add_argument("--start", help="수집 시작일시입니다. 예: 2026-05-01 또는 2026-05-01 09:00. default: API 제공 가장 과거")
    collect.add_argument("--end", help="수집 종료일시입니다. 예: 2026-05-29 또는 2026-05-29 15:30. default: 현재 시각")
    collect.add_argument("--max-pages", type=int, help="종목별 최대 페이지 수 제한입니다. default: API가 더 이상 데이터를 주지 않을 때까지")
    collect.add_argument("--lookback-days", type=int, default=1, help="최신 구간만 갱신할 때 기존 마지막 구간과 겹쳐 다시 받을 일수입니다.")
    collect.add_argument("--latest-only", action="store_true", help="--start default를 사용할 때 기존 데이터가 있으면, 과거 누락분은 채우지 않고 최신 구간만 갱신합니다.")
    collect.add_argument("--force", action="store_true", help="이미 저장된 범위도 무시하고 요청 범위를 다시 수집합니다.")
    collect.add_argument("--raw-price", action="store_true", help="수정주가가 아닌 원시/비수정 가격을 요청합니다.")
    collect.add_argument("--mock", action="store_true", help="키움 mock API 주소를 사용합니다.")
    collect.add_argument("--quiet", action="store_true", help="종목별 수집 진행 표시를 숨깁니다.")
    collect.add_argument("--request-timeout", type=float, default=30.0, help="키움 API 요청 1회당 timeout 초입니다.")
    collect.add_argument("--retries", type=int, default=3, help="키움 API 요청 실패 시 재시도 횟수입니다.")

    retry = sub.add_parser("retry-failed", help="저장된 실패 기록에 있는 종목만 다시 수집합니다. --reason으로 error 또는 no_data만 고를 수 있습니다.")
    add_common_args(retry)
    retry.add_argument("--unit", required=True, choices=sorted(BAR_UNITS | {"tick"}))
    retry.add_argument("--interval", type=int, default=1, help="봉 간격입니다. 분봉은 5, 10, 30 같은 값을 사용합니다.")
    retry.add_argument("--start", help="재수집 시작일시입니다. default: API 제공 가장 과거")
    retry.add_argument("--end", help="재수집 종료일시입니다. default: 현재 시각")
    retry.add_argument("--reason", choices=["error", "no_data"], help="특정 실패 사유만 재시도합니다. error=호출/처리 예외, no_data=API 응답 후 저장 row 0건.")
    retry.add_argument("--max-pages", type=int, help="종목별 최대 페이지 수 제한입니다. default: API가 더 이상 데이터를 주지 않을 때까지")
    retry.add_argument("--lookback-days", type=int, default=1, help="최신 구간만 갱신할 때 기존 마지막 구간과 겹쳐 다시 받을 일수입니다.")
    retry.add_argument("--latest-only", action="store_true", help="--start default를 사용할 때 기존 데이터가 있으면, 과거 누락분은 채우지 않고 최신 구간만 갱신합니다.")
    retry.add_argument("--force", action="store_true", help="이미 저장된 범위도 무시하고 요청 범위를 다시 수집합니다.")
    retry.add_argument("--raw-price", action="store_true", help="수정주가가 아닌 원시/비수정 가격을 요청합니다.")
    retry.add_argument("--mock", action="store_true", help="키움 mock API 주소를 사용합니다.")
    retry.add_argument("--quiet", action="store_true", help="종목별 수집 진행 표시를 숨깁니다.")
    retry.add_argument("--request-timeout", type=float, default=30.0, help="키움 API 요청 1회당 timeout 초입니다.")
    retry.add_argument("--retries", type=int, default=3, help="키움 API 요청 실패 시 재시도 횟수입니다.")

    failures = sub.add_parser("failures", help="저장된 수집 실패 기록을 확인합니다. error와 no_data를 --reason으로 필터링할 수 있습니다.")
    add_common_args(failures)
    failures.add_argument("--unit")
    failures.add_argument("--interval", type=int)
    failures.add_argument("--reason", choices=["error", "no_data"], help="확인할 실패 사유입니다. error=호출/처리 예외, no_data=API 응답 후 저장 row 0건.")

    coverage = sub.add_parser("coverage", help="저장된 전체 종목 coverage를 요약하고 백테스트 제외 리스트를 생성합니다.")
    add_common_args(coverage)
    coverage.add_argument("--unit", required=True)
    coverage.add_argument("--interval", type=int, default=1)
    coverage.add_argument("--symbols", help="확인할 종목코드입니다. 여러 개는 쉼표로 구분합니다. default: 저장소와 실패 로그에 알려진 전체 종목")
    coverage.add_argument("--min-rows", type=int, default=1, help="사용 가능으로 볼 최소 row 수입니다.")
    coverage.add_argument("--required-start", help="필수 시작일시입니다. 이보다 늦게 시작하면 제외합니다. 예: 2025-06-02 또는 2025-06-02 09:00")
    coverage.add_argument("--required-end", help="필수 종료일시입니다. 이보다 일찍 끝나면 제외합니다. 예: 2026-06-02 또는 2026-06-02 15:30")
    coverage.add_argument("--output", help="coverage CSV 저장 경로입니다. default: market_data/reports/coverage_<unit>_<interval>_<market>.csv")
    coverage.add_argument("--exclude-output", help="제외 대상 CSV 저장 경로입니다. default: market_data/reports/exclude_<unit>_<interval>_<market>.csv")

    symbols = sub.add_parser("symbols", help="Kiwoom 종목 메타데이터만 조회/갱신하거나 저장된 메타데이터를 확인합니다.")
    add_common_args(symbols)
    symbols.add_argument("--refresh", action="store_true", help="Kiwoom API에서 종목 메타데이터를 새로 조회해 저장합니다. 최신본과 snapshot을 함께 저장합니다.")

    inspect = sub.add_parser("inspect", help="특정 종목의 저장 범위와 파일별 row 수를 확인합니다.")
    add_common_args(inspect)
    inspect.add_argument("--unit", required=True)
    inspect.add_argument("--interval", type=int, default=1)
    inspect.add_argument("--symbol", required=True)

    query = sub.add_parser("query", help="저장된 봉 데이터를 조회해 출력합니다.")
    add_common_args(query)
    query.add_argument("--unit", required=True)
    query.add_argument("--interval", type=int, default=1)
    query.add_argument("--symbol", required=True)
    query.add_argument("--start", help="조회 시작일시입니다. default: 저장된 가장 과거")
    query.add_argument("--end", help="조회 종료일시입니다. default: 현재 시각")

    return parser


def ask_choice(prompt: str, choices: list[tuple[str, str]], default: str) -> str:
    print()
    print(prompt)
    for key, label in choices:
        suffix = " (default)" if key == default else ""
        print(f"  {key}. {label}{suffix}")
    valid = {key for key, _ in choices}
    while True:
        answer = input("> ").strip()
        if not answer:
            return default
        if answer in valid:
            return answer
        print(f"다음 중 하나를 입력하세요: {', '.join(sorted(valid))}")


def ask_text(prompt: str, default: str | None = None) -> str | None:
    suffix = f" [{default}]" if default is not None else ""
    answer = input(f"{prompt}{suffix}: ").strip()
    return answer if answer else default


def ask_bool(prompt: str, default: bool = False) -> bool:
    default_label = "Y/n" if default else "y/N"
    while True:
        answer = input(f"{prompt} [{default_label}]: ").strip().lower()
        if not answer:
            return default
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False
        print("y 또는 n을 입력하세요.")


def wizard_args() -> list[str]:
    print("시세 데이터 저장소 위저드")
    print("(default) 또는 [값] 표시가 있는 항목은 Enter를 누르면 default 값을 사용합니다.")

    command_key = ask_choice(
        "작업을 선택하세요.",
        [
            ("1", "데이터 수집"),
            ("2", "저장 범위 확인"),
            ("3", "저장 데이터 조회"),
            ("4", "실패 종목 재수집"),
            ("5", "실패 기록 확인"),
            ("6", "전체 coverage 확인/제외 리스트 생성"),
            ("7", "종목 메타데이터 조회/갱신"),
        ],
        "1",
    )
    command = {"1": "collect", "2": "inspect", "3": "query", "4": "retry-failed", "5": "failures", "6": "coverage", "7": "symbols"}[command_key]

    args = [command]
    if command != "symbols":
        unit_key = ask_choice(
            "데이터 단위를 선택하세요.",
            [("1", "분봉"), ("2", "일봉"), ("3", "주봉"), ("4", "월봉"), ("5", "년봉"), ("6", "초봉"), ("7", "틱")],
            "1",
        )
        unit = {
            "1": "minute",
            "2": "day",
            "3": "week",
            "4": "month",
            "5": "year",
            "6": "second",
            "7": "tick",
        }[unit_key]

        interval = "1"
        if unit in {"minute", "second"}:
            interval_key = ask_choice(
                "봉 간격을 선택하세요.",
                [("1", "1"), ("2", "3"), ("3", "5"), ("4", "10"), ("5", "15"), ("6", "30"), ("7", "45"), ("8", "60")],
                "4" if unit == "minute" else "1",
            )
            interval = {"1": "1", "2": "3", "3": "5", "4": "10", "5": "15", "6": "30", "7": "45", "8": "60"}[interval_key]

        args.extend(["--unit", unit, "--interval", interval])

    if command == "collect":
        target_key = ask_choice(
            "수집 대상을 선택하세요.",
            [("1", "KRX 전체"), ("2", "KOSPI 전체"), ("3", "KOSDAQ 전체"), ("4", "특정 종목")],
            "1",
        )
        if target_key in {"1", "2", "3"}:
            market = {"1": "KRX", "2": "KOSPI", "3": "KOSDAQ"}[target_key]
            args.extend(["--market", market])
            args.append("--all-symbols")
            source_key = ask_choice(
                "전체 종목 리스트 소스를 선택하세요.",
                [("1", "Kiwoom API - KOSPI/KOSDAQ 일반 주식, KONEX 제외"), ("2", "FinanceDataReader")],
                "1",
            )
            args.extend(["--symbol-source", "kiwoom" if source_key == "1" else "fdr"])
            if source_key == "1":
                if ask_bool("리츠를 포함할까요?", False):
                    args.append("--include-reit")
                if ask_bool("ETF를 포함할까요?", False):
                    args.append("--include-etf")
                if ask_bool("ETN을 포함할까요?", False):
                    args.append("--include-etn")
        else:
            market_key = ask_choice(
                "저장 파티션에 사용할 시장을 선택하세요.",
                [("1", "KRX"), ("2", "KOSPI"), ("3", "KOSDAQ")],
                "1",
            )
            market = {"1": "KRX", "2": "KOSPI", "3": "KOSDAQ"}[market_key]
            args.extend(["--market", market])
            symbols = ask_text("종목코드 입력, 여러 개는 쉼표로 구분", "005930")
            args.extend(["--symbols", symbols or "005930"])

        print()
        print("수집 기간")
        start = ask_text("시작일시 (예: 2026-05-01 또는 2026-05-01 09:00, default: API 제공 가장 과거)")
        end = ask_text("종료일시 (예: 2026-05-29 또는 2026-05-29 15:30, default: 현재)")
        lookback_days = ask_text("최신 구간만 갱신할 때 겹쳐 받을 일수", "1")
        max_pages = ask_text("최대 페이지 수 (default: 제한 없음)")
        if start:
            args.extend(["--start", start])
        if end:
            args.extend(["--end", end])
        if lookback_days:
            args.extend(["--lookback-days", lookback_days])
        if max_pages:
            args.extend(["--max-pages", max_pages])
        if ask_bool("기존 데이터가 있으면 과거 누락분은 건너뛰고 최신 구간만 갱신할까요?", False):
            args.append("--latest-only")
        if ask_bool("이미 저장된 구간도 무시하고 강제로 다시 수집할까요?", False):
            args.append("--force")
        if ask_bool("수정주가 대신 원시/비수정 가격을 사용할까요?", False):
            args.append("--raw-price")
    elif command in {"inspect", "query"}:
        market_key = ask_choice(
            "시장을 선택하세요.",
            [("1", "KRX"), ("2", "KOSPI"), ("3", "KOSDAQ")],
            "1",
        )
        market = {"1": "KRX", "2": "KOSPI", "3": "KOSDAQ"}[market_key]
        args.extend(["--market", market])
        symbol = ask_text("종목코드", "005930")
        args.extend(["--symbol", symbol or "005930"])
        if command == "query":
            print()
            print("조회 기간")
            start = ask_text("시작일시 (예: 2026-05-01 또는 2026-05-01 09:00, default: 저장된 가장 과거)")
            end = ask_text("종료일시 (예: 2026-05-29 또는 2026-05-29 15:30, default: 현재)")
            if start:
                args.extend(["--start", start])
            if end:
                args.extend(["--end", end])
    elif command in {"retry-failed", "failures", "coverage", "symbols"}:
        market_key = ask_choice(
            "시장을 선택하세요.",
            [("1", "KRX"), ("2", "KOSPI"), ("3", "KOSDAQ")],
            "1",
        )
        market = {"1": "KRX", "2": "KOSPI", "3": "KOSDAQ"}[market_key]
        args.extend(["--market", market])
        if command == "symbols":
            if ask_bool("Kiwoom API에서 새로 조회해 갱신할까요?", True):
                args.append("--refresh")
        elif command == "coverage":
            print()
            print("Coverage 기준")
            symbols = ask_text("종목코드 입력, 여러 개는 쉼표로 구분 (default: 저장소와 실패 로그의 전체 종목)")
            min_rows = ask_text("사용 가능으로 볼 최소 row 수", "1")
            required_start = ask_text("필수 시작일시 (예: 2025-06-02 또는 2025-06-02 09:00, default: 검사 안 함)")
            required_end = ask_text("필수 종료일시 (예: 2026-06-02 또는 2026-06-02 15:30, default: 검사 안 함)")
            if symbols:
                args.extend(["--symbols", symbols])
            if min_rows:
                args.extend(["--min-rows", min_rows])
            if required_start:
                args.extend(["--required-start", required_start])
            if required_end:
                args.extend(["--required-end", required_end])
        elif command == "retry-failed":
            print()
            print("재수집 기간")
            start = ask_text("시작일시 (예: 2026-05-01 또는 2026-05-01 09:00, default: API 제공 가장 과거)")
            end = ask_text("종료일시 (예: 2026-05-29 또는 2026-05-29 15:30, default: 현재)")
            max_pages = ask_text("최대 페이지 수 (default: 제한 없음)")
            if start:
                args.extend(["--start", start])
            if end:
                args.extend(["--end", end])
            if max_pages:
                args.extend(["--max-pages", max_pages])
            reason_key = ask_choice(
                "재시도할 실패 사유를 선택하세요.",
                [
                    ("1", "전체 실패 기록"),
                    ("2", "error만 - API timeout, 네트워크, HTTP 오류 등"),
                    ("3", "no_data만 - API 응답 후 저장 가능한 row가 0건"),
                ],
                "1",
            )
            if reason_key == "2":
                args.extend(["--reason", "error"])
            elif reason_key == "3":
                args.extend(["--reason", "no_data"])
            if ask_bool("이미 저장된 구간도 무시하고 강제로 다시 수집할까요?", False):
                args.append("--force")
        else:
            reason_key = ask_choice(
                "확인할 실패 사유를 선택하세요.",
                [
                    ("1", "전체 실패 기록"),
                    ("2", "error만 - API timeout, 네트워크, HTTP 오류 등"),
                    ("3", "no_data만 - API 응답 후 저장 가능한 row가 0건"),
                ],
                "1",
            )
            if reason_key == "2":
                args.extend(["--reason", "error"])
            elif reason_key == "3":
                args.extend(["--reason", "no_data"])

    print()
    print("실행 명령:")
    print("  market_data_store.py " + " ".join(args))
    print()
    if command == "collect" and "--all-symbols" in args and "--max-pages" not in args:
        print("전체 종목을 페이지 제한 없이 수집합니다. 시간이 오래 걸릴 수 있습니다.")
        if "--symbol-source" in args and args[args.index("--symbol-source") + 1] == "kiwoom":
            print("Kiwoom 기준 KRX는 KOSPI/KOSDAQ 일반 주식이며 KONEX는 제외됩니다.")
        if not ask_bool("진행할까요?", False):
            raise SystemExit("취소했습니다.")
    return args


def main(argv: Iterable[str] | None = None) -> None:
    if argv is None:
        argv = sys.argv[1:]
    argv = list(argv)
    if not argv:
        argv = wizard_args()

    parser = build_parser()
    args = parser.parse_args(argv)
    store = MarketDataStore(Path(args.root))

    if args.command == "collect":
        client = load_kiwoom_client(mock=args.mock, request_timeout=args.request_timeout, retries=args.retries)
        if args.all_symbols and args.symbol_source == "kiwoom":
            metadata, path, snapshot_path = refresh_kiwoom_symbol_metadata(store, client, args.market)
            args._symbol_metadata = metadata
            print_symbol_metadata_summary(metadata, detail_limit=COLLECT_METADATA_DETAIL_LIMIT)
            print(f"\n종목 메타데이터 갱신: {path}")
            if snapshot_path:
                print(f"종목 메타데이터 snapshot 저장: {snapshot_path}")
        try:
            req = build_request(args, client)
        except ValueError as exc:
            parser.error(str(exc))
        summary = store.collect(client, req, verbose=not args.quiet)
        print_collection_summary(summary, SUMMARY_DETAIL_LIMIT)
        failures = summary[summary["action"] == "error"] if "action" in summary else pd.DataFrame()
        if not failures.empty:
            print(f"\n실패 기록 저장: {store.failure_log_path} ({len(failures)}건)")
    elif args.command == "retry-failed":
        try:
            req = build_retry_failed_request(args, store)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"실패 기록 {len(req.symbols)}개 종목을 다시 수집합니다.")
        client = load_kiwoom_client(mock=args.mock, request_timeout=args.request_timeout, retries=args.retries)
        summary = store.collect(client, req, verbose=not args.quiet)
        print_collection_summary(summary, SUMMARY_DETAIL_LIMIT)
        remaining = store.load_failures(unit=req.unit, interval=req.interval, market=req.market)
        print(f"\n남은 실패 기록: {len(remaining)}건 ({store.failure_log_path})")
    elif args.command == "failures":
        failures = store.load_failures(unit=args.unit, interval=args.interval, market=args.market)
        if args.reason:
            failures = failures[failures["reason"] == args.reason]
        if failures.empty:
            print("저장된 실패 기록이 없습니다.")
        else:
            print(failures.to_string(index=False))
    elif args.command == "coverage":
        unit = args.unit.lower()
        interval = 1 if unit == "day" else args.interval
        report = store.coverage_report(
            unit=unit,
            interval=interval,
            market=args.market,
            symbols=parse_symbols_arg(args.symbols),
            min_rows=args.min_rows,
            required_start=parse_date_or_datetime(args.required_start) if args.required_start else None,
            required_end=parse_date_or_datetime(args.required_end) if args.required_end else None,
        )
        output = Path(args.output) if args.output else default_report_path(Path(args.root), "coverage", unit, interval, args.market)
        exclude_output = Path(args.exclude_output) if args.exclude_output else default_report_path(Path(args.root), "exclude", unit, interval, args.market)
        output.parent.mkdir(parents=True, exist_ok=True)
        exclude_output.parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(output, index=False, encoding="utf-8-sig")
        report.loc[report["exclude"]].to_csv(exclude_output, index=False, encoding="utf-8-sig")
        print_coverage_report(report, SUMMARY_DETAIL_LIMIT)
        print()
        print(f"coverage CSV 저장: {output}")
        print(f"제외 리스트 CSV 저장: {exclude_output}")
    elif args.command == "symbols":
        if args.refresh:
            client = load_kiwoom_client()
            metadata, path, snapshot_path = refresh_kiwoom_symbol_metadata(store, client, args.market)
            print_symbol_metadata_summary(metadata, SUMMARY_DETAIL_LIMIT)
            print()
            print(f"종목 메타데이터 저장: {path}")
            if snapshot_path:
                print(f"snapshot 저장: {snapshot_path}")
        else:
            metadata = store.load_symbol_metadata(SOURCE, args.market)
            print_symbol_metadata_summary(metadata, SUMMARY_DETAIL_LIMIT)
            if metadata.empty:
                print("저장된 메타데이터가 없습니다. --refresh로 먼저 갱신하세요.")
    elif args.command == "inspect":
        summary = store.inspect(args.unit, args.interval, args.symbol, args.market)
        if summary.empty:
            print("No stored data found.")
        else:
            print(summary.to_string(index=False))
    elif args.command == "query":
        df = store.query_bars(
            args.unit,
            args.interval,
            args.symbol,
            parse_date_or_datetime(args.start) if args.start else EARLIEST_SUPPORTED_START,
            parse_date_or_datetime(args.end, end_of_day=True) if args.end else datetime.now(),
            args.market,
        )
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
