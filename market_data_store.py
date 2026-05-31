"""
Local market data store for Kiwoom REST data.

The storage format is Parquet partitioned by data type, interval, market,
symbol, and calendar period. DuckDB is used as an optional query engine over
the Parquet files.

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

BAR_UNITS = {"minute", "day", "week", "month", "year", "second"}
SUPPORTED_COLLECT_UNITS = {"minute", "day"}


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


def load_market_symbols(market: str) -> tuple[str, ...]:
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
    def __init__(self, app_key: str, app_secret: str, mock: bool = False, tr_delay: float = 0.21):
        self.base_url = "https://mockapi.kiwoom.com" if mock else "https://api.kiwoom.com"
        self.app_key = app_key
        self.app_secret = app_secret
        self.tr_delay = tr_delay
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
            timeout=10,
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
            timeout=15,
        )
        resp.raise_for_status()
        time.sleep(self.tr_delay)
        return resp.json(), resp.headers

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

        if not req.start_was_provided:
            lookback_start = stored_end_dt - timedelta(days=max(req.lookback_days, 0))
            return max(EARLIEST_SUPPORTED_START, lookback_start), "update_latest", stored_start, stored_end, stored_rows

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
        iterator = tqdm(req.symbols, ncols=110, unit="symbol") if verbose else req.symbols
        for symbol in iterator:
            collect_start, action, stored_start, stored_end, stored_rows = self.collect_window_for_symbol(req, symbol)
            if verbose:
                iterator.set_postfix(symbol=symbol, action=action, stored=stored_rows, fetched=0)
            if collect_start is None:
                summaries.append(
                    {
                        "symbol": symbol,
                        "action": action,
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
                    iterator.set_postfix(symbol=symbol, action=action, stored=stored_rows, fetched=0, written=0)
                continue

            if req.unit == "minute":
                raw = client.fetch_minute_bars(symbol, req.interval, collect_start, req.end, req.adjusted, req.max_pages)
            elif req.unit == "day":
                raw = client.fetch_daily_bars(symbol, collect_start, req.end, req.adjusted, req.max_pages)
            else:
                raw = pd.DataFrame()

            df = self.add_common_columns(raw, req, symbol)
            rows_written = write_partitioned_parquet(self.root, req, symbol, df)
            if verbose:
                iterator.set_postfix(
                    symbol=symbol,
                    action=action,
                    stored=stored_rows,
                    fetched=len(df),
                    written=rows_written,
                )
            summaries.append(
                {
                    "symbol": symbol,
                    "action": action,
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


def build_request(args: argparse.Namespace) -> DataRequest:
    unit = args.unit.lower()
    interval = args.interval
    if unit == "day":
        interval = 1
    if args.all_symbols and args.symbols:
        raise ValueError("Use either --symbols or --all-symbols, not both.")
    if args.all_symbols:
        symbols = load_market_symbols(args.market)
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
        start_was_provided=args.start is not None,
        end_was_provided=args.end is not None,
    )


def load_kiwoom_client(mock: bool = False) -> KiwoomREST:
    load_dotenv(".env")
    app_key = os.getenv("KIWOOM_APP_KEY")
    app_secret = os.getenv("KIWOOM_SECRET_KEY")
    if not app_key or not app_secret:
        raise SystemExit(".env must contain KIWOOM_APP_KEY and KIWOOM_SECRET_KEY.")
    return KiwoomREST(app_key, app_secret, mock=mock)


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", default=str(DEFAULT_ROOT), help="Market data root directory.")
    parser.add_argument("--market", default=DEFAULT_MARKET, help="Market for symbol listing/storage. Use KOSPI, KOSDAQ, or KRX/ALL for all Korean listings.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect and inspect local market data Parquet files.")
    sub = parser.add_subparsers(dest="command", required=True)

    collect = sub.add_parser("collect", help="Collect data from Kiwoom and save Parquet files.")
    add_common_args(collect)
    collect.add_argument("--unit", required=True, choices=sorted(BAR_UNITS | {"tick"}))
    collect.add_argument("--interval", type=int, default=1, help="Bar interval. Use 5 or 10 for minute bars.")
    collect.add_argument("--symbols", help="Comma-separated symbols, e.g. 005930,000660.")
    collect.add_argument("--all-symbols", action="store_true", help="Collect every listed symbol in --market using FinanceDataReader.StockListing.")
    collect.add_argument("--start", help="Start date/datetime. Defaults to the earliest data the API returns.")
    collect.add_argument("--end", help="End date/datetime. Defaults to now when omitted.")
    collect.add_argument("--max-pages", type=int, help="Optional safety cap for paginated Kiwoom chart requests per symbol. Defaults to no page cap.")
    collect.add_argument("--lookback-days", type=int, default=1, help="When updating existing data, overlap this many days to refresh unfinished/revised bars.")
    collect.add_argument("--force", action="store_true", help="Ignore stored coverage and collect the requested range again.")
    collect.add_argument("--raw-price", action="store_true", help="Request unadjusted prices when supported.")
    collect.add_argument("--mock", action="store_true", help="Use Kiwoom mock API base URL.")
    collect.add_argument("--quiet", action="store_true", help="Hide per-symbol collection progress.")

    inspect = sub.add_parser("inspect", help="Inspect stored Parquet coverage for one symbol.")
    add_common_args(inspect)
    inspect.add_argument("--unit", required=True)
    inspect.add_argument("--interval", type=int, default=1)
    inspect.add_argument("--symbol", required=True)

    query = sub.add_parser("query", help="Query stored bars via DuckDB.")
    add_common_args(query)
    query.add_argument("--unit", required=True)
    query.add_argument("--interval", type=int, default=1)
    query.add_argument("--symbol", required=True)
    query.add_argument("--start", help="Start date/datetime. Defaults to 1900-01-01 when omitted.")
    query.add_argument("--end", help="End date/datetime. Defaults to now when omitted.")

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
        print(f"Choose one of: {', '.join(sorted(valid))}")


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
        print("Enter y or n.")


def wizard_args() -> list[str]:
    print("Market Data Store Wizard")
    print("Press Enter to accept the default shown in brackets/default labels.")

    command_key = ask_choice(
        "What do you want to do?",
        [("1", "collect data"), ("2", "inspect stored coverage"), ("3", "query stored bars")],
        "1",
    )
    command = {"1": "collect", "2": "inspect", "3": "query"}[command_key]

    unit_key = ask_choice(
        "Data unit?",
        [("1", "minute"), ("2", "day"), ("3", "week"), ("4", "month"), ("5", "year"), ("6", "second"), ("7", "tick")],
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
            "Interval?",
            [("1", "1"), ("2", "3"), ("3", "5"), ("4", "10"), ("5", "15"), ("6", "30"), ("7", "45"), ("8", "60")],
            "4" if unit == "minute" else "1",
        )
        interval = {"1": "1", "2": "3", "3": "5", "4": "10", "5": "15", "6": "30", "7": "45", "8": "60"}[interval_key]

    market_key = ask_choice(
        "Market?",
        [("1", "KRX all"), ("2", "KOSPI"), ("3", "KOSDAQ")],
        "1",
    )
    market = {"1": "KRX", "2": "KOSPI", "3": "KOSDAQ"}[market_key]

    args = [command, "--unit", unit, "--interval", interval, "--market", market]

    if command == "collect":
        target_key = ask_choice(
            "Symbols?",
            [("1", "all symbols in market"), ("2", "specific symbols")],
            "1",
        )
        if target_key == "1":
            args.append("--all-symbols")
        else:
            symbols = ask_text("Comma-separated symbols", "005930")
            args.extend(["--symbols", symbols or "005930"])

        print()
        print("Collection period")
        start = ask_text("Start date/datetime (e.g. 2026-05-01 or 2026-05-01 09:00), blank for earliest API data")
        end = ask_text("End date/datetime (e.g. 2026-05-29 or 2026-05-29 15:30), blank for now")
        lookback_days = ask_text("Lookback days for existing-data refresh", "1")
        max_pages = ask_text("Max pages, blank for no cap")
        if start:
            args.extend(["--start", start])
        if end:
            args.extend(["--end", end])
        if lookback_days:
            args.extend(["--lookback-days", lookback_days])
        if max_pages:
            args.extend(["--max-pages", max_pages])
        if ask_bool("Force recollect existing ranges?", False):
            args.append("--force")
        if ask_bool("Use raw/unadjusted prices?", False):
            args.append("--raw-price")
    else:
        symbol = ask_text("Symbol", "005930")
        args.extend(["--symbol", symbol or "005930"])
        if command == "query":
            print()
            print("Query period")
            start = ask_text("Start date/datetime (e.g. 2026-05-01 or 2026-05-01 09:00), blank for earliest stored")
            end = ask_text("End date/datetime (e.g. 2026-05-29 or 2026-05-29 15:30), blank for now")
            if start:
                args.extend(["--start", start])
            if end:
                args.extend(["--end", end])

    print()
    print("Running as:")
    print("  market_data_store.py " + " ".join(args))
    print()
    if command == "collect" and "--all-symbols" in args and "--max-pages" not in args:
        print("This will collect all symbols without a page cap and may take a long time.")
        if not ask_bool("Proceed?", False):
            raise SystemExit("Canceled.")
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
        try:
            req = build_request(args)
        except ValueError as exc:
            parser.error(str(exc))
        client = load_kiwoom_client(mock=args.mock)
        summary = store.collect(client, req, verbose=not args.quiet)
        print(summary.to_string(index=False))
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
