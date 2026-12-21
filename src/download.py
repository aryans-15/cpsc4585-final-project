import datetime as dt
import hashlib
import io
import json
import re
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pdfplumber
import requests

from src.parse import chair_speech, count_mentions, parse_statement, parse_transcript

KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
FED = "https://www.federalreserve.gov"
CACHE = Path("data/raw")
EMERGENCY_MEETINGS = {"20200303", "20200315"}
CALENDARS = ["fomchistorical2019.htm", "fomchistorical2020.htm", "fomccalendars.htm"]


def fetch(url, params=None):
    key = hashlib.sha256((url + json.dumps(params, sort_keys=True)).encode()).hexdigest()[:24]
    path = CACHE / key
    if not path.exists():
        for attempt in range(5):
            response = requests.get(url, params=params, headers={"User-Agent": "research-script"}, timeout=60)
            if response.status_code == 404:
                return None
            if response.ok:
                break
            time.sleep(2 ** attempt)
        response.raise_for_status()
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
        time.sleep(0.2)
    return path.read_bytes()


def kalshi_pages(path, key, **params):
    rows, cursor = [], None
    while True:
        query = dict(params, limit=200, **({"cursor": cursor} if cursor else {}))
        page = json.loads(fetch(KALSHI + path, query))
        rows += page.get(key, [])
        cursor = page.get("cursor")
        if not cursor:
            return rows


def meeting_dates():
    dates = set()
    for page in CALENDARS:
        html = fetch(f"{FED}/monetarypolicy/{page}").decode(errors="ignore")
        dates |= set(re.findall(r"(?:fomcpresconf|fomcminutes)(\d{8})\.htm", html))
    return sorted(d for d in dates if "2019" <= d[:4] <= "2026" and d not in EMERGENCY_MEETINGS)


def release_time(date, text):
    hour, minute, half = re.match(r"(\d{1,2}):(\d{2}) ([ap])\.m\.", text).groups()
    hour = int(hour) % 12 + (12 if half == "p" else 0)
    local = dt.datetime.strptime(date, "%Y%m%d").replace(hour=hour, minute=int(minute))
    return local.replace(tzinfo=ZoneInfo("America/New_York")).astimezone(dt.timezone.utc).isoformat()


def download_meetings():
    meetings, documents = [], {}
    for date in meeting_dates():
        pdf = fetch(f"{FED}/mediacenter/files/FOMCpresconf{date}.pdf")
        if pdf is None:
            continue
        with pdfplumber.open(io.BytesIO(pdf)) as transcript:
            turns = parse_transcript([page.extract_text() or "" for page in transcript.pages])
        html = fetch(f"{FED}/newsevents/pressreleases/monetary{date}a.htm").decode(errors="ignore")
        statement, released = parse_statement(html)
        opening, answers = chair_speech(turns)
        chair = sorted(t["speaker"] for t in turns if t["speaker"].startswith("CHAIR"))[0].split()[-1].title()
        meetings.append({"meeting": date, "chair": chair, "release_utc": release_time(date, released)})
        documents[date] = (statement, opening, answers)
        print("meeting", date, flush=True)
    return pd.DataFrame(meetings), documents


def download_contracts(meetings):
    dates = pd.to_datetime(meetings.meeting, format="%Y%m%d")
    rows = {}
    for event in kalshi_pages("/events", "events", series_ticker="KXFEDMENTION"):
        # Kalshi's event date can be a day or two off the meeting date
        event_date = pd.to_datetime(event["sub_title"].replace("On ", ""), format="%b %d, %Y")
        gap = (dates - event_date).abs()
        if gap.min() > pd.Timedelta(days=3):
            continue
        for source, path in [("live", "/markets"), ("historical", "/historical/markets")]:
            for market in kalshi_pages(path, "markets", event_ticker=event["event_ticker"]):
                word = (market.get("custom_strike") or {}).get("Word") or market.get("yes_sub_title")
                if not isinstance(word, str) or word.lower().startswith("event does not"):
                    continue
                count_threshold = re.compile(r"\d+\s*\+|\(\s*\d+\+")
                if count_threshold.search(word) or count_threshold.search(market.get("yes_sub_title") or ""):
                    continue
                if market.get("result") not in ("yes", "no"):
                    continue
                terms = [term.strip().lower() for term in re.split(r"\s*/\s*", word) if term.strip()]
                rows.setdefault(market["ticker"], {
                    "ticker": market["ticker"],
                    "meeting": meetings.meeting[gap.idxmin()],
                    "rule": "|".join(sorted(set(terms))),
                    "open_time": market["open_time"],
                    "settled": int(market["result"] == "yes"),
                    "source": source,
                })
    return pd.DataFrame(rows.values()).sort_values(["meeting", "ticker"])


def quote(candles, start, end, max_age_minutes):
    best = None
    for candle in candles:
        bid = candle["yes_bid"].get("close", candle["yes_bid"].get("close_dollars"))
        ask = candle["yes_ask"].get("close", candle["yes_ask"].get("close_dollars"))
        if bid is None or ask is None or not start < candle["end_period_ts"] <= end:
            continue
        bid, ask = float(bid), float(ask)
        if 0 <= bid < ask <= 1 and ask - bid <= 0.10:
            if best is None or candle["end_period_ts"] > best[0]:
                best = (candle["end_period_ts"], (bid + ask) / 2)
    if best is None or end - best[0] > max_age_minutes * 60:
        return np.nan
    return float(np.clip(best[1], 0.005, 0.995))


def download_quotes(contracts, meetings):
    release = meetings.set_index("meeting").release_utc
    rows = []
    for contract in contracts[contracts.meeting >= "2025"].itertuples():
        time_of_release = int(pd.Timestamp(release[contract.meeting]).timestamp())
        if contract.source == "historical":
            url = f"{KALSHI}/historical/markets/{contract.ticker}/candlesticks"
        else:
            url = f"{KALSHI}/series/KXFEDMENTION/markets/{contract.ticker}/candlesticks"
        window = {"start_ts": time_of_release - 3 * 3600, "end_ts": time_of_release + 35 * 60, "period_interval": 1}
        candles = json.loads(fetch(url, window) or "{}").get("candlesticks", [])
        rows.append({
            "ticker": contract.ticker,
            "before_release": quote(candles, time_of_release - 3 * 3600, time_of_release - 60, 60),
            "after_release": quote(candles, time_of_release + 60, time_of_release + 25 * 60, 20),
        })
    return pd.DataFrame(rows)


def build_panel(contracts, documents):
    rows = []
    for date, (statement, opening, answers) in documents.items():
        for rule in sorted(contracts.rule.unique()):
            rows.append({
                "meeting": date,
                "rule": rule,
                "opening": count_mentions(rule, opening),
                "answers": count_mentions(rule, answers),
                "statement": int(count_mentions(rule, [statement]) > 0),
            })
    return pd.DataFrame(rows)


def download():
    meetings, documents = download_meetings()
    contracts = download_contracts(meetings)
    meetings.to_csv("data/meetings.csv", index=False)
    contracts.drop(columns="source").to_csv("data/contracts.csv", index=False)
    build_panel(contracts, documents).to_csv("data/panel.csv", index=False)
    download_quotes(contracts, meetings).to_csv("data/quotes.csv", index=False)
