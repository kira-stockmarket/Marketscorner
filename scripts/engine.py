import io
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import feedparser
import numpy as np
import pandas as pd
import pytz
import requests
import yfinance as yf
from bs4 import BeautifulSoup
from google import genai

IST = pytz.timezone("Asia/Kolkata")
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
RELAY_URL = os.getenv("NSE_RELAY_URL", "").rstrip("/")

FALLBACK_UNIVERSE = [
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS", "AXISBANK.NS",
    "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS", "BEL.NS", "BHARTIARTL.NS",
    "CIPLA.NS", "COALINDIA.NS", "DRREDDY.NS", "EICHERMOT.NS", "ETERNAL.NS",
    "GRASIM.NS", "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS", "HINDALCO.NS",
    "HINDUNILVR.NS", "ICICIBANK.NS", "INDIGO.NS", "INFY.NS", "ITC.NS",
    "JIOFIN.NS", "JSWSTEEL.NS", "KOTAKBANK.NS", "LT.NS", "M&M.NS",
    "MARUTI.NS", "MAXHEALTH.NS", "NESTLEIND.NS", "NTPC.NS", "ONGC.NS",
    "POWERGRID.NS", "RELIANCE.NS", "SBILIFE.NS", "SBIN.NS", "SHRIRAMFIN.NS",
    "SUNPHARMA.NS", "TATACONSUM.NS", "TATAMOTORS.NS", "TATASTEEL.NS", "TCS.NS",
    "TECHM.NS", "TITAN.NS", "TRENT.NS", "ULTRACEMCO.NS", "WIPRO.NS",
    "HAL.NS", "DLF.NS", "VBL.NS", "PIDILITIND.NS", "SIEMENS.NS",
    "ABB.NS", "DMART.NS", "CHOLAFIN.NS", "BAJAJHLDNG.NS", "DIVISLAB.NS",
    "GODREJCP.NS", "HAVELLS.NS", "IOC.NS", "BPCL.NS", "GAIL.NS",
    "PNB.NS", "BANKBARODA.NS", "CANBK.NS", "TVSMOTOR.NS", "AMBUJACEM.NS",
    "VEDL.NS", "LTIM.NS", "NAUKRI.NS", "ICICIGI.NS", "POLYCAB.NS",
    "DIXON.NS", "CGPOWER.NS", "CUMMINSIND.NS", "LUPIN.NS", "AUROPHARMA.NS",
    "PERSISTENT.NS", "COFORGE.NS", "MUTHOOTFIN.NS", "PFC.NS", "RECLTD.NS",
    "IRFC.NS", "RVNL.NS", "MAZDOCK.NS", "SOLARINDS.NS", "OBEROIRLTY.NS",
    "PRESTIGE.NS", "LODHA.NS", "TORNTPHARM.NS", "ZYDUSLIFE.NS", "ALKEM.NS",
    "FEDERALBNK.NS", "IDFCFIRSTB.NS", "AUBANK.NS", "BHEL.NS", "TATAPOWER.NS",
]

MACRO_TICKERS = {
    "NIFTY 50": "^NSEI",
    "SENSEX": "^BSESN",
    "NIFTY BANK": "^NSEBANK",
    "INDIA VIX": "^INDIAVIX",
    "S&P 500": "^GSPC",
    "NASDAQ 100": "^NDX",
    "US 10Y YIELD": "^TNX",
    "BRENT CRUDE": "BZ=F",
    "GOLD": "GC=F",
    "USD / INR": "INR=X",
}

SECTOR_TICKERS = {
    "Bank": "^NSEBANK",
    "IT": "^CNXIT",
    "Pharma": "^CNXPHARMA",
    "Auto": "^CNXAUTO",
    "FMCG": "^CNXFMCG",
    "Metal": "^CNXMETAL",
    "Realty": "^CNXREALTY",
    "Energy": "^CNXENERGY",
    "PSU Bank": "^CNXPSUBANK",
    "Infra": "^CNXINFRA",
}

BUILTIN_MACRO_EVENTS = [
    {"date": "2026-12-31", "title": "India Core Sector & Fiscal Deficit Data", "region": "India", "note": "Tracks government capex pace & industrial output"},
    {"date": "2027-01-12", "title": "India CPI Inflation & IIP Print (Dec)", "region": "India", "note": "Key input following RBI's 50 bps Dec hike to 6.00%"},
    {"date": "2027-01-27", "title": "US FOMC Policy Rate Decision", "region": "US", "note": "Jan 26–27 meeting (Fed range 4.00%–4.25%); drives 10Y yields & FII flows"},
    {"date": "2027-02-01", "title": "Union Budget 2027–28", "region": "India", "note": "Fiscal deficit path, capex outlays & capital gains watch"},
    {"date": "2027-02-05", "title": "RBI MPC Policy Decision", "region": "India", "note": "Feb 3–5 meeting; repo at 6.00% under calibrated tightening stance"},
    {"date": "2027-03-17", "title": "US FOMC Policy Decision", "region": "US", "note": "Mar 16–17 meeting; major global rates & FX catalyst"},
    {"date": "2027-04-28", "title": "US FOMC Policy Decision", "region": "US", "note": "Apr 27–28 meeting"},
]

DIRECT_FEEDS = [
    ("RBI Press Releases", "https://www.rbi.org.in/pressreleases_rss.xml", "Policy", 3),
    ("SEBI Circulars", "https://www.sebi.gov.in/sebirss.xml", "Policy", 3),
    ("The Daily Brief by Zerodha", "https://thedailybrief.zerodha.com/feed", "Newsletter", 3),
    ("Zerodha Varsity Mind Over Markets", "https://zerodhavarsity.substack.com/feed", "Newsletter", 3),
    ("Zerodha Z-Connect", "https://zerodha.com/z-connect/feed", "Newsletter", 2),
    ("Finshots", "https://finshots.in/archive/rss/", "Newsletter", 3),
    ("Livemint Markets", "https://www.livemint.com/rss/markets", "Markets", 2),
    ("Livemint Economy", "https://www.livemint.com/rss/economy", "Macro", 2),
    ("Livemint Companies", "https://www.livemint.com/rss/companies", "Corporate", 2),
    ("ET Markets", "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms", "Markets", 2),
    ("ET Economy", "https://economictimes.indiatimes.com/news/economy/rssfeeds/1373380680.cms", "Macro", 2),
    ("Business Standard Markets", "https://www.business-standard.com/rss/markets-106.rss", "Markets", 2),
    ("Business Standard Economy", "https://www.business-standard.com/rss/economy-policy-102.rss", "Macro", 2),
    ("Hindu BusinessLine Markets", "https://www.thehindubusinessline.com/markets/feeder/default.rss", "Markets", 2),
    ("Moneycontrol Markets", "https://www.moneycontrol.com/rss/marketreports.xml", "Markets", 2),
    ("Moneycontrol Business", "https://www.moneycontrol.com/rss/business.xml", "Corporate", 2),
    ("Financial Express Markets", "https://www.financialexpress.com/market/feed/", "Markets", 2),
    ("CNBC-TV18 Markets", "https://www.cnbctv18.com/commonfeeds/v1/cne/rss/market.xml", "Markets", 2),
]


def build_wide_feeds(is_weekly: bool):
    w = "7d" if is_weekly else "2d"
    queries = [
        ("India Equities Consensus", f'(Nifty OR Sensex OR "Indian equities" OR "Dalal Street") when:{w}', "Markets"),
        ("Brokerage & Platform Calls", f"(Trendlyne OR Jefferies OR CLSA OR Motilal OR Kotak OR Nomura OR Goldman) India stocks when:{w}", "Brokerage"),
        ("FII DII & Institutional Flows", f'(FII OR FPI OR DII OR "bulk deal" OR "block deal" OR "mutual fund inflows") India when:{w}', "Flows"),
        ("RBI Policy & India Macro", f'(RBI OR "India CPI" OR "India GDP" OR "GST collection" OR rupee OR "bond yield") when:{w}', "Macro"),
        ("Corporate Earnings & Guidance", f'(Q1 OR Q2 OR Q3 OR Q4 OR "order win" OR capex OR acquisition OR USFDA) India NSE stocks when:{w}', "Corporate"),
        ("IPO & Primary Markets", f'(IPO OR DRHP OR RHP OR "listing gains" OR QIP OR OFS) India SEBI when:{w}', "IPO"),
        ("Banking & Financials Pulse", f'("Nifty Bank" OR "credit growth" OR NIM OR NBFC OR HDFC OR ICICI OR SBI) when:{w}', "Sectors"),
        ("IT & Pharma Export Pulse", f'("Nifty IT" OR "Nifty Pharma" OR TCS OR Infosys OR USFDA OR "US tech") India when:{w}', "Sectors"),
        ("Energy Infra & Defence", f'("Brent crude" OR "defence order" OR "power demand" OR "real estate" OR "auto sales") India when:{w}', "Sectors"),
        ("Global Central Banks & Rates", f'(Fed OR FOMC OR BOJ OR ECB OR "US 10-year" OR "dollar index" OR "S&P 500" OR "China stimulus") when:{w}', "Global"),
        ("SEBI & Regulatory Shifts", f'(SEBI OR F&O OR derivatives OR "capital gains" OR "margin rules" OR "Ministry of Finance") India when:{w}', "Policy"),
        ("Commodities & FX Risk", f'("Brent crude" OR gold OR copper OR steel OR "USD INR" OR tariff) markets when:{w}', "Global"),
    ]
    return [
        (label, f"https://news.google.com/rss/search?q={requests.utils.quote(q)}&hl=en-IN&gl=IN&ceid=IN:en", cat, 1)
        for label, q, cat in queries
    ]


NOISE_REGEX = re.compile(
    r"(penny stock|multibagger|turn \d+|stocks to buy under|prediction|check target|"
    r"upper circuit|should you buy|crorepati|astrology|buy or sell|hot stock|bumper return|"
    r"live updates|share price today|horoscope|viral video|cricket|bollywood)",
    re.IGNORECASE,
)

MATERIAL_FILING_REGEX = re.compile(
    r"(order|contract|acquisition|merger|amalgamation|capex|expansion|capacity|"
    r"usfda|approval|fund\s*raising|qip|preferential|rating|credit\s*rating|"
    r"joint\s*venture|agreement|launch|resignation|fraud|penalty|sebi|demerger|buyback)",
    re.IGNORECASE,
)

STOPWORDS = {
    "the", "and", "for", "with", "that", "from", "this", "into", "over", "after",
    "amid", "says", "said", "will", "have", "has", "are", "was", "were", "india",
    "indian", "stock", "stocks", "market", "markets", "share", "shares", "today",
    "news", "why", "how", "what", "here", "more", "than", "near", "hits", "sees",
}


def pct(series: pd.Series, periods: int) -> float:
    s = series.dropna()
    if len(s) <= periods:
        return 0.0
    prev, curr = float(s.iloc[-(periods + 1)]), float(s.iloc[-1])
    return round(((curr - prev) / prev) * 100, 2) if prev else 0.0


def compute_rsi(series: pd.Series, period: int = 14) -> float:
    s = series.dropna()
    if len(s) < period + 2:
        return 50.0
    delta = s.diff().dropna()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return round(float(rsi.iloc[-1]), 1) if not rsi.dropna().empty else 50.0


def compute_index_levels(series: pd.Series) -> dict:
    s = series.dropna()
    if len(s) < 50:
        return {}
    curr = float(s.iloc[-1])
    hi52 = float(s.max())
    dma20 = float(s.rolling(20).mean().iloc[-1])
    dma50 = float(s.rolling(50).mean().iloc[-1])
    dma200 = float(s.rolling(200).mean().iloc[-1]) if len(s) >= 200 else dma50
    return {
        "close": round(curr, 1),
        "chg_1d": pct(s, 1),
        "chg_1w": pct(s, 5),
        "chg_1m": pct(s, 21),
        "rsi_14": compute_rsi(s),
        "dma_20": round(dma20, 1),
        "dma_50": round(dma50, 1),
        "dma_200": round(dma200, 1),
        "support_20d": round(float(s.tail(20).min()), 1),
        "resistance_20d": round(float(s.tail(20).max()), 1),
        "pct_from_52w_high": round(((curr - hi52) / hi52) * 100, 2),
    }


def load_breadth_universe():
    if RELAY_URL:
        try:
            r = requests.get(f"{RELAY_URL}?route=nifty500", timeout=15)
            if r.status_code == 200 and len(r.text) > 1000:
                df = pd.read_csv(io.StringIO(r.text))
                sym_col = next((c for c in df.columns if c.strip().lower() == "symbol"), None)
                if sym_col:
                    syms = [
                        f"{str(s).strip()}.NS"
                        for s in df[sym_col].dropna().unique()
                        if "DUMMY" not in str(s).upper() and str(s).strip()
                    ]
                    if len(syms) >= 200:
                        print(f"Loaded {len(syms)} symbols from NSE Nifty 500 relay (using top 250).")
                        return syms[:250], f"Nifty Top {min(len(syms), 250)}"
        except Exception as e:
            print(f"Nifty 500 relay fallback: {e}")
    return FALLBACK_UNIVERSE, f"Nifty Liquid {len(FALLBACK_UNIVERSE)}"


def fetch_macro_sectors_and_chart():
    syms = list(set(MACRO_TICKERS.values()) | set(SECTOR_TICKERS.values()))
    close = yf.download(syms, period="1y", progress=False, auto_adjust=True)["Close"]

    macro = []
    for name, sym in MACRO_TICKERS.items():
        if sym not in close.columns or close[sym].dropna().empty:
            continue
        s = close[sym].dropna()
        macro.append({
            "name": name,
            "price": round(float(s.iloc[-1]), 2),
            "chg_1d": pct(s, 1),
            "chg_1w": pct(s, 5),
            "chg_1m": pct(s, 21),
        })

    nifty_s = close["^NSEI"].dropna()
    bank_s = close["^NSEBANK"].dropna() if "^NSEBANK" in close.columns else pd.Series(dtype=float)
    levels = {"nifty50": compute_index_levels(nifty_s), "banknifty": compute_index_levels(bank_s)}

    dma50_s = nifty_s.rolling(50).mean()
    chart_price, chart_dma50 = [], []
    for dt_idx, val in nifty_s.tail(120).items():
        t_str = dt_idx.strftime("%Y-%m-%d")
        chart_price.append({"time": t_str, "value": round(float(val), 2)})
        if pd.notna(dma50_s.loc[dt_idx]):
            chart_dma50.append({"time": t_str, "value": round(float(dma50_s.loc[dt_idx]), 2)})

    sectors = []
    for name, sym in SECTOR_TICKERS.items():
        if sym not in close.columns or close[sym].dropna().empty:
            continue
        s = close[sym].dropna()
        aligned = pd.concat([s, nifty_s], axis=1, join="inner").dropna()
        aligned.columns = ["sec", "nifty"]
        if len(aligned) < 25:
            continue
        rs = (aligned["sec"] / aligned["nifty"]) * 100
        rs_ratio = round((float(rs.iloc[-1]) / float(rs.tail(20).mean())) * 100, 2)
        rs_mom = pct(rs, 21)
        quad = (
            "Leading" if rs_ratio >= 100 and rs_mom >= 0 else
            "Improving" if rs_ratio < 100 and rs_mom >= 0 else
            "Weakening" if rs_ratio >= 100 and rs_mom < 0 else "Lagging"
        )
        sectors.append({
            "name": name,
            "chg_1d": pct(s, 1),
            "chg_1w": pct(s, 5),
            "chg_1m": pct(s, 21),
            "rs_ratio": rs_ratio,
            "rs_mom": rs_mom,
            "quadrant": quad,
        })
    sectors.sort(key=lambda x: x["rs_mom"], reverse=True)
    return macro, sectors, {"nifty": chart_price, "dma50": chart_dma50}, levels


def fetch_breadth_and_movers(vix_val: float):
    tickers, label = load_breadth_universe()
    close = yf.download(tickers, period="1y", progress=False, auto_adjust=True)["Close"]
    adv = dec = a20 = a50 = a200 = hi52 = lo52 = valid = 0
    movers, breakouts = [], []

    for sym in close.columns:
        s = close[sym].dropna()
        if len(s) < 200:
            continue
        valid += 1
        curr, prev = float(s.iloc[-1]), float(s.iloc[-2])
        hi_v, lo_v = float(s.max()), float(s.min())
        adv += int(curr >= prev)
        dec += int(curr < prev)
        a20 += int(curr > float(s.rolling(20).mean().iloc[-1]))
        a50 += int(curr > float(s.rolling(50).mean().iloc[-1]))
        a200 += int(curr > float(s.rolling(200).mean().iloc[-1]))
        hi52 += int(curr >= hi_v * 0.95)
        lo52 += int(curr <= lo_v * 1.05)

        c1w, c1m = pct(s, 5), pct(s, 21)
        clean = sym.replace(".NS", "")
        movers.append({"stock": clean, "price": round(curr, 1), "chg_1w": c1w, "chg_1m": c1m})
        if curr >= hi_v * 0.97 and c1w >= 1.5:
            breakouts.append({"stock": clean, "price": round(curr, 1), "chg_1w": c1w, "chg_1m": c1m})

    valid = max(valid, 1)
    p20, p50, p200 = round(a20 / valid * 100, 1), round(a50 / valid * 100, 1), round(a200 / valid * 100, 1)
    vix_score = max(0, min(100, (24 - vix_val) * 6.5))
    health = max(0, min(100, int(round(0.30 * p20 + 0.35 * p50 + 0.25 * p200 + 0.10 * vix_score))))
    regime = (
        "Risk-On · Broad Participation" if health >= 68 else
        "Rotational · Selective Market" if health >= 45 else
        "Defensive · Elevated Risk"
    )
    breadth = {
        "universe": label, "valid_stocks": valid, "advances": adv, "declines": dec,
        "ad_ratio": round(adv / max(dec, 1), 2), "pct_20dma": p20, "pct_50dma": p50,
        "pct_200dma": p200, "spread_20_50": round(p20 - p50, 1),
        "near_52w_high": hi52, "near_52w_low": lo52, "health_score": health, "regime": regime,
    }
    movers.sort(key=lambda x: x["chg_1w"], reverse=True)
    breakouts.sort(key=lambda x: x["chg_1w"], reverse=True)
    return breadth, {
        "top_gainers_1w": movers[:5],
        "top_losers_1w": movers[-5:][::-1],
        "fresh_52w_breakouts": breakouts[:6],
    }


def fetch_fii_dii():
    if RELAY_URL:
        try:
            r = requests.get(f"{RELAY_URL}?route=fiidii", timeout=15)
            if r.status_code == 200 and r.text.strip().startswith("["):
                out = {}
                for row in r.json():
                    cat = row.get("category", "").upper()
                    key = "fii" if "FII" in cat or "FPI" in cat else "dii" if "DII" in cat else None
                    if key:
                        out[key] = {
                            "date": row.get("date", ""),
                            "buy": round(float(row.get("buyValue", 0)), 2),
                            "sell": round(float(row.get("sellValue", 0)), 2),
                            "net": round(float(row.get("netValue", 0)), 2),
                        }
                if out:
                    print(f"FII/DII loaded via NSE relay: {out}")
                    return out
            else:
                print(f"NSE FII/DII relay returned HTTP {r.status_code}")
        except Exception as e:
            print(f"NSE FII/DII relay error: {e}")

    hist_path = DATA_DIR / "history.json"
    if hist_path.exists():
        for row in reversed(json.loads(hist_path.read_text())):
            if row.get("fii_net") is not None:
                return {
                    "fii": {"date": row["date"], "buy": 0, "sell": 0, "net": row["fii_net"]},
                    "dii": {"date": row["date"], "buy": 0, "sell": 0, "net": row.get("dii_net", 0)},
                }
    return None


def fetch_nse_announcements():
    filings, seen = [], set()

    # Tier 1: NSE Corporate Announcements via Cloudflare Worker
    if RELAY_URL:
        try:
            r = requests.get(f"{RELAY_URL}?route=announcements", timeout=15)
            if r.status_code == 200 and r.text.strip().startswith("["):
                for item in r.json()[:250]:
                    sym = str(item.get("symbol", "")).strip()
                    desc = str(item.get("desc", "")).strip()
                    att = str(item.get("attchmntText", "")).strip()
                    if not sym or sym in seen or not MATERIAL_FILING_REGEX.search(f"{desc} {att}"):
                        continue
                    seen.add(sym)
                    filings.append({
                        "symbol": sym,
                        "company": str(item.get("sm_name", sym)).strip(),
                        "subject": desc[:100],
                        "detail": re.sub(r"\s+", " ", att)[:200],
                        "time": str(item.get("an_dt", "")).strip(),
                        "pdf": str(item.get("attchmntFile", "")).strip(),
                    })
                    if len(filings) >= 15:
                        break
                if filings:
                    print(f"Loaded {len(filings)} material filings from NSE relay.")
                    return filings
            else:
                print(f"NSE announcements relay HTTP {r.status_code} — switching to BSE official API.")
        except Exception as e:
            print(f"NSE announcements error: {e}")

    # Tier 2: BSE India Official Corporate Filings API
    try:
        today_ist = datetime.now(IST).date()
        to_dt = today_ist.strftime("%Y%m%d")
        from_dt = (today_ist - timedelta(days=4)).strftime("%Y%m%d")
        bse_url = (
            "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w"
            f"?pageno=1&strCat=-1&strPrevDate={from_dt}&strScrip=&strSearch=P&strToDate={to_dt}&strType=C"
        )
        bse_headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
            "Referer": "https://www.bseindia.com/",
            "Origin": "https://www.bseindia.com",
            "Accept": "application/json, text/plain, */*",
        }
        r = requests.get(bse_url, headers=bse_headers, timeout=15)
        if r.status_code == 200:
            for item in r.json().get("Table", []):
                comp = str(item.get("SLONGNAME", "")).strip()
                subj = str(item.get("NEWSSUB", "")).strip()
                head = str(item.get("HEADLINE", "")).strip()
                if not comp or comp in seen or not MATERIAL_FILING_REGEX.search(f"{subj} {head}"):
                    continue
                seen.add(comp)
                att_name = str(item.get("ATTACHMENTNAME", "")).strip()
                pdf_url = f"https://www.bseindia.com/xml-data/corpfiling/AttachLive/{att_name}" if att_name else ""
                filings.append({
                    "symbol": comp.split()[0].upper()[:14],
                    "company": comp,
                    "subject": subj[:110],
                    "detail": re.sub(r"\s+", " ", head)[:200],
                    "time": str(item.get("NEWS_DT", ""))[:16],
                    "pdf": pdf_url,
                })
                if len(filings) >= 12:
                    break
            if filings:
                print(f"Loaded {len(filings)} material filings from BSE official API.")
                return filings
    except Exception as e:
        print(f"BSE filings fallback error: {e}")

    return filings


def _fetch_single_feed(feed_tuple):
    src_label, url, category, weight = feed_tuple
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "application/rss+xml, application/xml, text/xml, */*",
    }
    rows = []
    try:
        r = requests.get(url, headers=headers, timeout=10)
        if r.status_code != 200:
            return rows
        parsed = feedparser.parse(r.content)
        limit = 22 if "news.google.com" in url else 10
        for e in parsed.entries[:limit]:
            raw_title = e.get("title", "").strip()
            if not raw_title or NOISE_REGEX.search(raw_title):
                continue
            publisher = src_label
            if "news.google.com" in url:
                src_obj = e.get("source")
                if isinstance(src_obj, dict) and src_obj.get("title"):
                    publisher = src_obj["title"].strip()
                elif " - " in raw_title:
                    publisher = raw_title.rsplit(" - ", 1)[-1].strip()
                title = re.sub(r"\s+-\s+[^-]+$", "", raw_title).strip()
            else:
                title = raw_title

            raw_desc = BeautifulSoup(e.get("summary", ""), "html.parser").get_text(" ", strip=True)
            snippet = re.sub(r"\s+", " ", raw_desc)[:220]
            rows.append({
                "title": title,
                "snippet": snippet,
                "publisher": publisher,
                "category": category,
                "weight": weight,
                "link": e.get("link", "#"),
            })
    except Exception:
        pass
    return rows


def tokenize(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]{3,}", text.lower()) if w not in STOPWORDS}


def ingest_and_cluster_sources(is_weekly: bool):
    all_feeds = DIRECT_FEEDS + build_wide_feeds(is_weekly)
    raw_items = []

    with ThreadPoolExecutor(max_workers=16) as pool:
        for fut in as_completed([pool.submit(_fetch_single_feed, f) for f in all_feeds]):
            raw_items.extend(fut.result())

    unique_publishers = sorted({item["publisher"] for item in raw_items if item["publisher"]})

    clusters = []
    for item in raw_items:
        toks = tokenize(item["title"])
        if len(toks) < 3:
            continue
        matched = None
        for cl in clusters:
            inter = len(toks & cl["tokens"])
            union = len(toks | cl["tokens"])
            if union and (inter / union) >= 0.36:
                matched = cl
                break
        if matched:
            matched["publishers"].add(item["publisher"])
            matched["score"] += item["weight"]
            matched["tokens"] |= toks
            if len(item["snippet"]) > len(matched["snippet"]):
                matched["snippet"] = item["snippet"]
        else:
            clusters.append({
                "title": item["title"],
                "snippet": item["snippet"],
                "category": item["category"],
                "link": item["link"],
                "publishers": {item["publisher"]},
                "score": item["weight"],
                "tokens": set(toks),
            })

    formatted = []
    for cl in clusters:
        pubs = sorted(cl["publishers"])
        formatted.append({
            "title": cl["title"],
            "snippet": cl["snippet"],
            "category": cl["category"],
            "link": cl["link"],
            "source_count": len(pubs),
            "publishers": pubs[:6],
            "rank_score": cl["score"] + len(pubs) * 2,
        })

    formatted.sort(key=lambda x: x["rank_score"], reverse=True)
    meta = {
        "feeds_polled": len(all_feeds),
        "raw_items_scanned": len(raw_items),
        "unique_publishers": len(unique_publishers),
        "sample_publishers": unique_publishers[:18],
    }
    print(f"Scanned {len(raw_items)} items across {len(unique_publishers)} unique publishers -> {len(formatted)} clusters.")
    return formatted[:75], meta


def fetch_events():
    events, seen = [], set()
    today = datetime.now(IST).date()

    cal_urls = (
        [f"{RELAY_URL}?route=calendar", f"{RELAY_URL}?route=calendar_next"]
        if RELAY_URL
        else [
            "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
            "https://nfs.faireconomy.media/ff_calendar_nextweek.json",
        ]
    )
    for cal_url in cal_urls:
        try:
            r = requests.get(cal_url, timeout=12)
            if r.status_code == 200 and r.text.strip().startswith("["):
                for item in r.json():
                    if item.get("impact") != "High" or item.get("country") not in {"USD", "EUR", "JPY", "CNY"}:
                        continue
                    ev_dt = datetime.fromisoformat(item["date"]).astimezone(IST)
                    ev_date = ev_dt.date()
                    if ev_date < today:
                        continue
                    key = (ev_date.isoformat(), item.get("title", ""))
                    if key in seen:
                        continue
                    seen.add(key)
                    events.append({
                        "date": ev_date.strftime("%Y-%m-%d"),
                        "time_ist": ev_dt.strftime("%I:%M %p IST"),
                        "title": item.get("title", ""),
                        "region": item.get("country", "Global"),
                        "note": f"Forecast: {item.get('forecast') or '—'} · Prev: {item.get('previous') or '—'}",
                        "status": "TODAY" if ev_date == today else ("THIS WEEK" if ev_date <= today + timedelta(days=7) else "NEXT WEEK"),
                    })
        except Exception as e:
            print(f"Global calendar skipped ({cal_url}): {e}")

    custom_events = list(BUILTIN_MACRO_EVENTS)
    india_file = DATA_DIR / "india_events.json"
    if india_file.exists():
        try:
            custom_events.extend(json.loads(india_file.read_text()))
        except Exception:
            pass

    for ev in custom_events:
        try:
            ev_date = datetime.strptime(ev["date"], "%Y-%m-%d").date()
            if today <= ev_date <= today + timedelta(days=75):
                key = (ev_date.isoformat(), ev["title"])
                if key in seen:
                    continue
                seen.add(key)
                events.append({
                    "date": ev["date"],
                    "time_ist": ev.get("time_ist", ""),
                    "title": ev["title"],
                    "region": ev.get("region", "India"),
                    "note": ev.get("note", ""),
                    "status": (
                        "TODAY" if ev_date == today
                        else ("THIS WEEK" if ev_date <= today + timedelta(days=7) else "UPCOMING")
                    ),
                })
        except Exception:
            pass

    print(f"Queued {len(events)} upcoming macro catalysts.")
    return sorted(events, key=lambda x: x["date"])[:10]


def fetch_ipos():
    ipos, seen = [], set()

    # Tier 1: NSE Official Current & Upcoming IPO APIs via Cloudflare Worker
    if RELAY_URL:
        for route in ("ipos", "upcoming_ipos"):
            try:
                r = requests.get(f"{RELAY_URL}?route={route}", timeout=15)
                if r.status_code == 200 and r.text.strip().startswith("["):
                    for row in r.json():
                        if str(row.get("series", "")).upper() in {"DEBT", "NCD"}:
                            continue
                        name = str(row.get("companyName") or row.get("symbol") or "").strip()
                        if not name or name in seen:
                            continue
                        seen.add(name)
                        ipos.append({
                            "company": name,
                            "open": str(row.get("issueStartDate") or "TBA"),
                            "close": str(row.get("issueEndDate") or "TBA"),
                            "band": str(row.get("issuePrice") or "TBA"),
                            "size": str(row.get("issueSize") or row.get("noOfSharesOffered") or "—"),
                            "link": "",
                        })
            except Exception as e:
                print(f"NSE IPO route {route} skipped: {e}")
        if ipos:
            print(f"Loaded {len(ipos)} IPOs from NSE relay.")
            return ipos[:8]

    # Tier 2: Live Mainboard IPO Radar from Google News India
    try:
        q = requests.utils.quote('(IPO AND ("price band" OR "opens" OR "listing" OR "DRHP" OR "SEBI approval")) India when:7d')
        url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=12)
        if r.status_code == 200:
            feed = feedparser.parse(r.content)
            for e in feed.entries[:10]:
                title = re.sub(r"\s+-\s+[^-]+$", "", e.get("title", "").strip())
                if not title or title in seen or NOISE_REGEX.search(title):
                    continue
                seen.add(title)
                pub = e.get("published", "")[5:16] or "Recent"
                ipos.append({
                    "company": title[:72] + ("…" if len(title) > 72 else ""),
                    "open": pub,
                    "close": "Radar",
                    "band": "Watch",
                    "size": "Mainboard",
                    "link": e.get("link", ""),
                })
                if len(ipos) >= 6:
                    break
            print(f"Loaded {len(ipos)} IPO radar items from fallback feed.")
    except Exception as e:
        print(f"IPO fallback skipped: {e}")

    return ipos[:7]


def update_history(date_str: str, nifty_close: float, breadth: dict, fii_dii: dict | None):
    hist_path = DATA_DIR / "history.json"
    history = json.loads(hist_path.read_text()) if hist_path.exists() else []
    entry = {
        "date": date_str,
        "nifty": nifty_close,
        "health_score": breadth["health_score"],
        "pct_50dma": breadth["pct_50dma"],
        "fii_net": fii_dii["fii"]["net"] if fii_dii and "fii" in fii_dii else None,
        "dii_net": fii_dii["dii"]["net"] if fii_dii and "dii" in fii_dii else None,
    }
    history = [h for h in history if h["date"] != date_str]
    history.append(entry)
    history = sorted(history, key=lambda x: x["date"])[-90:]
    hist_path.write_text(json.dumps(history, indent=2))
    return history


def build_consensus_intelligence(snapshot: dict, clusters: list, mode: str, now_ist: datetime) -> dict:
    b = snapshot["breadth"]
    n50 = snapshot["levels"].get("nifty50", {})
    bull_pct = min(85, max(15, b["health_score"]))

    fallback = {
        "ai_powered": False,
        "model": "rule-based",
        "verdict": "Moderately Bullish" if bull_pct >= 58 else "Bearish" if bull_pct <= 42 else "Neutral / Selective",
        "bullish_pct": bull_pct,
        "bearish_pct": 100 - bull_pct,
        "headline": b["regime"],
        "executive_summary": f"Nifty 50 sits at {n50.get('close', '—')} (RSI {n50.get('rsi_14', '—')}) with {b['pct_50dma']}% of stocks above 50 DMA.",
        "narrative_vs_tape": f"Short-term breadth ({b['pct_20dma']}% > 20 DMA) vs swing trend ({b['pct_50dma']}% > 50 DMA) shows a {b['spread_20_50']:+.1f} pt spread.",
        "bull_case": [
            f"{b['pct_50dma']}% of tracked stocks hold above 50 DMA",
            f"Leading sectors: {', '.join(s['name'] for s in snapshot['sectors'] if s['quadrant'] == 'Leading') or 'Selective'}",
        ],
        "bear_case": [
            f"Lagging sectors: {', '.join(s['name'] for s in snapshot['sectors'] if s['quadrant'] == 'Lagging') or 'Broad laggards'}",
        ],
        "common_themes": [
            {
                "theme": c["title"],
                "sentiment": "Watch",
                "source_count": c["source_count"],
                "sources": c["publishers"][:4],
                "synthesis": c["snippet"] or "Covered across multiple market sources.",
                "impacted": c["category"],
            }
            for c in clusters[:6]
        ],
        "sector_verdicts": [
            {
                "sector": s["name"],
                "sentiment": "Bullish" if s["quadrant"] == "Leading" else "Bearish" if s["quadrant"] == "Lagging" else "Neutral",
                "reason": f"1W {s['chg_1w']:+}% · {s['quadrant']} vs Nifty 50",
            }
            for s in snapshot["sectors"][:8]
        ],
        "key_levels": f"Support {n50.get('support_20d', '—')} · 50 DMA {n50.get('dma_50', '—')} · Resistance {n50.get('resistance_20d', '—')}",
    }

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("GEMINI_API_KEY not set — using rule-based synthesis.")
        return fallback

    client = genai.Client(api_key=api_key)
    prompt = f"""
You are Chief Market Strategist synthesizing a ONE-PAGE {mode.upper()} CONSENSUS INTELLIGENCE REPORT for Indian markets.
CURRENT DATE: {now_ist.strftime("%A, %d %B %Y, %I:%M %p IST")}.

You have {snapshot['coverage']['raw_items_scanned']} items gathered from {snapshot['coverage']['unique_publishers']} unique publishers (Zerodha Daily Brief, Finshots, RBI/SEBI, Indian financial press, brokerage coverage, global macro) ALREADY clustered by cross-source convergence, PLUS live corporate filings and hard quantitative tape data.

ANTI-SLOP RULES:
1. COMMON OUT the signal: Merge related clusters into 6 high-conviction themes. Do NOT copy headlines verbatim—explain WHAT IS HAPPENING and WHETHER IT IS BULLISH OR BEARISH for Indian equities.
2. NEVER invent numbers, session counts, or past events as upcoming. Only cite events strictly >= {now_ist.strftime("%Y-%m-%d")}.
3. ALWAYS check Narrative vs Tape: explicitly state whether news sentiment agrees or disagrees with Nifty Breadth (20/50/200 DMA), VIX, FII/DII flows, Crude, and US 10Y.
4. Use crisp institutional phrasing ("%", "₹", "Cr"). Zero filler clichés.

HARD QUANTITATIVE DATA:
- Technicals: {json.dumps(snapshot['levels'])}
- Breadth: {json.dumps(snapshot['breadth'])}
- FII/DII Flows (₹ Cr): {json.dumps(snapshot['fii_dii'])} | History: {json.dumps(snapshot['history'][-5:])}
- Sector RRG: {json.dumps(snapshot['sectors'])}
- Top Movers & 52W Breakouts: {json.dumps(snapshot['movers'])}
- Macro: {json.dumps(snapshot['macro'])}
- Upcoming Catalysts (>= Today): {json.dumps(snapshot['events'][:6])}
- Material Corporate Filings: {json.dumps([{'sym': f['symbol'], 'subj': f['subject'], 'detail': f['detail']} for f in snapshot['filings'][:12]])}

CLUSTERED CROSS-SOURCE INTELLIGENCE (Sorted by source convergence):
{json.dumps([{'title': c['title'], 'sources_n': c['source_count'], 'pubs': c['publishers'], 'cat': c['category'], 'snippet': c['snippet']} for c in clusters[:65]])}

RETURN STRICT JSON ONLY:
{{
  "verdict": "Bullish | Moderately Bullish | Neutral / Selective | Moderately Bearish | Bearish",
  "bullish_pct": 62,
  "bearish_pct": 38,
  "headline": "Sharp 7-11 word consensus takeaway",
  "executive_summary": "2 tight sentences synthesizing overall market direction, cross-source consensus, and global/domestic drivers.",
  "narrative_vs_tape": "1 sharp sentence comparing what news/newsletters are saying vs what breadth, VIX, and FII/DII flows actually show.",
  "bull_case": ["4 concrete, data-backed bullish drivers synthesized across sources & tape (max 18 words each)"],
  "bear_case": ["4 concrete, data-backed bearish risks synthesized across sources & macro (max 18 words each)"],
  "common_themes": [
    {{
      "theme": "Crisp 4-8 word theme title (synthesized, not raw headline)",
      "sentiment": "Bullish | Bearish | Mixed",
      "source_count": 7,
      "sources": ["Publisher 1", "Publisher 2", "Publisher 3"],
      "synthesis": "2 sharp sentences explaining the common consensus across these sources and the exact market takeaway.",
      "impacted": "Specific sectors or NSE tickers impacted"
    }}
  ],
  "sector_verdicts": [
    {{
      "sector": "Bank | IT | Pharma | Auto | Metal | Energy | FMCG | Realty | PSU Bank | Infra",
      "sentiment": "Bullish | Neutral | Bearish",
      "reason": "1 concise line combining price/RRG momentum + news/brokerage sentiment"
    }}
  ],
  "key_levels": "Exact Nifty 50 support, 50 DMA, resistance, and RSI from Technicals"
}}
Include exactly 6 items in common_themes and 8 key sectors in sector_verdicts. Ensure bullish_pct + bearish_pct == 100.
"""

    for model_id in ("gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"):
        try:
            resp = client.models.generate_content(
                model=model_id,
                contents=prompt,
                config={"response_mime_type": "application/json"},
            )
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", resp.text.strip())
            parsed = json.loads(raw)
            parsed["ai_powered"] = True
            parsed["model"] = model_id
            print(f"Consensus intelligence synthesized via {model_id}.")
            return parsed
        except Exception as e:
            print(f"Model {model_id} failed: {type(e).__name__}: {e}")

    return fallback


def main():
    now_ist = datetime.now(IST)
    forced = os.getenv("RUN_MODE", "").strip().lower()
    is_weekly = forced == "weekly" or (not forced and now_ist.weekday() == 5)
    mode = "weekly" if is_weekly else "daily"

    macro, sectors, charts, levels = fetch_macro_sectors_and_chart()
    vix_val = next((m["price"] for m in macro if m["name"] == "INDIA VIX"), 14.0)
    nifty_val = next((m["price"] for m in macro if m["name"] == "NIFTY 50"), 0.0)

    breadth, movers = fetch_breadth_and_movers(vix_val)
    fii_dii = fetch_fii_dii()
    filings = fetch_nse_announcements()
    clusters, coverage = ingest_and_cluster_sources(is_weekly)
    events = fetch_events()
    ipos = fetch_ipos()
    history = update_history(now_ist.strftime("%Y-%m-%d"), nifty_val, breadth, fii_dii)

    snapshot = {
        "updated_at": now_ist.strftime("%d %b %Y · %I:%M %p IST"),
        "mode": mode,
        "coverage": coverage,
        "macro": macro,
        "levels": levels,
        "sectors": sectors,
        "charts": charts,
        "breadth": breadth,
        "movers": movers,
        "fii_dii": fii_dii,
        "filings": filings,
        "history": history[-30:],
        "events": events,
        "ipos": ipos,
    }
    snapshot["consensus"] = build_consensus_intelligence(snapshot, clusters, mode, now_ist)

    target = DATA_DIR / ("weekly_snapshot.json" if is_weekly else "daily_snapshot.json")
    target.write_text(json.dumps(snapshot, indent=2))

    for sibling in ("daily_snapshot.json", "weekly_snapshot.json"):
        p = DATA_DIR / sibling
        if not p.exists():
            p.write_text(json.dumps(snapshot, indent=2))

    print(f"Saved {target} successfully.")


if __name__ == "__main__":
    main()
