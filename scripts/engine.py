import io
import json
import os
import re
import time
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

MODEL_CASCADE = (
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
)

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
    "NIFTY 50": "^NSEI", "SENSEX": "^BSESN", "NIFTY BANK": "^NSEBANK",
    "INDIA VIX": "^INDIAVIX", "S&P 500": "^GSPC", "NASDAQ 100": "^NDX",
    "US 10Y YIELD": "^TNX", "BRENT CRUDE": "BZ=F", "GOLD": "GC=F", "USD / INR": "INR=X",
}

SECTOR_TICKERS = {
    "Bank": "^NSEBANK", "IT": "^CNXIT", "Pharma": "^CNXPHARMA", "Auto": "^CNXAUTO",
    "FMCG": "^CNXFMCG", "Metal": "^CNXMETAL", "Realty": "^CNXREALTY",
    "Energy": "^CNXENERGY", "PSU Bank": "^CNXPSUBANK", "Infra": "^CNXINFRA",
}

BUILTIN_MACRO_EVENTS = [
    {"date": "2026-12-31", "title": "India Core Sector & Fiscal Deficit Data", "region": "India", "note": "Tracks government capex speed and factory output"},
    {"date": "2027-01-12", "title": "India CPI Inflation & IIP Print (Dec)", "region": "India", "note": "Key inflation read after RBI's December rate hike to 6.00%"},
    {"date": "2027-01-27", "title": "US FOMC Rate Decision", "region": "US", "note": "Jan 26–27 meeting (Fed range 4.00%–4.25%); drives 10Y yields and FII flows"},
    {"date": "2027-02-01", "title": "Union Budget 2027–28", "region": "India", "note": "Capex allocation, fiscal deficit target, and tax announcements"},
    {"date": "2027-02-05", "title": "RBI MPC Rate Decision", "region": "India", "note": "Feb 3–5 meeting; repo currently at 6.00% under calibrated tightening"},
    {"date": "2027-03-17", "title": "US FOMC Rate Decision & Projections", "region": "US", "note": "Mar 16–17 meeting; major global rates and dollar trigger"},
    {"date": "2027-04-28", "title": "US FOMC Rate Decision", "region": "US", "note": "Apr 27–28 Federal Reserve policy meeting"},
]

# ---------------------------------------------------------------------------
# 200+ MARKET, NEWSLETTER, RESEARCH, PLATFORM & GLOBAL MACRO SOURCES
# ---------------------------------------------------------------------------
DIRECT_MARKET_FEEDS = [
    ("The Daily Brief by Zerodha", "https://thedailybrief.zerodha.com/feed", "Newsletter", 3),
    ("Zerodha Mind Over Markets", "https://zerodhavarsity.substack.com/feed", "Newsletter", 3),
    ("Zerodha Z-Connect", "https://zerodha.com/z-connect/feed", "Newsletter", 2),
    ("Finshots", "https://finshots.in/archive/rss/", "Newsletter", 3),
    ("Capitalmind", "https://www.capitalmind.in/feed/", "Research", 3),
    ("Alpha Ideas", "https://alphaideas.in/feed/", "Research", 2),
    ("Value Research", "https://www.valueresearchonline.com/rss/stories/", "Research", 2),
    ("Livemint Markets", "https://www.livemint.com/rss/markets", "Markets", 2),
    ("Livemint Economy", "https://www.livemint.com/rss/economy", "Macro", 2),
    ("Livemint Companies", "https://www.livemint.com/rss/companies", "Corporate", 2),
    ("Livemint Money", "https://www.livemint.com/rss/money", "Markets", 2),
    ("ET Markets", "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms", "Markets", 2),
    ("ET Economy", "https://economictimes.indiatimes.com/news/economy/rssfeeds/1373380680.cms", "Macro", 2),
    ("ET Industry", "https://economictimes.indiatimes.com/industry/rssfeeds/13352306.cms", "Sectors", 2),
    ("Business Standard Markets", "https://www.business-standard.com/rss/markets-106.rss", "Markets", 2),
    ("Business Standard Economy", "https://www.business-standard.com/rss/economy-policy-102.rss", "Macro", 2),
    ("Business Standard Companies", "https://www.business-standard.com/rss/companies-101.rss", "Corporate", 2),
    ("Hindu BusinessLine Markets", "https://www.thehindubusinessline.com/markets/feeder/default.rss", "Markets", 2),
    ("Hindu BusinessLine Economy", "https://www.thehindubusinessline.com/economy/feeder/default.rss", "Macro", 2),
    ("Moneycontrol Markets", "https://www.moneycontrol.com/rss/marketreports.xml", "Markets", 2),
    ("Moneycontrol Business", "https://www.moneycontrol.com/rss/business.xml", "Corporate", 2),
    ("Financial Express Markets", "https://www.financialexpress.com/market/feed/", "Markets", 2),
    ("Financial Express Economy", "https://www.financialexpress.com/policy/economy/feed/", "Macro", 2),
    ("CNBC-TV18 Markets", "https://www.cnbctv18.com/commonfeeds/v1/cne/rss/market.xml", "Markets", 2),
    ("CNBC-TV18 Economy", "https://www.cnbctv18.com/commonfeeds/v1/cne/rss/economy.xml", "Macro", 2),
    ("OilPrice Energy", "https://oilprice.com/rss/main", "Commodities", 2),
    ("Wolf Street Macro", "https://wolfstreet.com/feed/", "Global", 2),
    ("FXStreet Macro", "https://www.fxstreet.com/rss/news", "Global", 2),
]


def build_wide_market_feeds(is_weekly: bool):
    w = "7d" if is_weekly else "2d"
    queries = [
        ("India Equities Tape", f'(Nifty OR Sensex OR "Dalal Street" OR "Indian equities") when:{w}', "Markets"),
        ("Global Brokerages India", f'(Jefferies OR CLSA OR Nomura OR Goldman OR "Morgan Stanley" OR JPMorgan OR Citi OR UBS OR HSBC) India stocks when:{w}', "Brokerage"),
        ("Domestic Brokerages India", f'("Motilal Oswal" OR "Kotak Institutional" OR Nuvama OR Emkay OR JM Financial OR IIFL OR ICICI Direct OR HDFC Securities) India stocks when:{w}', "Brokerage"),
        ("Stock Research Platforms", f'(Trendlyne OR Screener OR Tickertape OR Tijori OR "NDTV Profit" OR "Morningstar India" OR "Equitymaster") India stocks when:{w}', "Research"),
        ("FII DII & Mutual Funds", f'(FII OR FPI OR DII OR "mutual fund inflows" OR SIP OR AMFI OR "bulk deal" OR "block deal") India when:{w}', "Flows"),
        ("India Capex & Manufacturing Tailwinds", f'(India AND (capex OR PLI OR semiconductor OR "data centre" OR EMS OR "electronics manufacturing" OR "China plus one")) when:{w}', "Tailwinds"),
        ("India Consumption & Digital Tailwinds", f'(India AND (UPI OR "premiumisation" OR "tourism boom" OR "quick commerce" OR "rural recovery" OR "credit demand")) when:{w}', "Tailwinds"),
        ("India Macro & Inflation Headwinds", f'(India AND (inflation OR "rate hike" OR "rupee falls" OR "FII outflow" OR "slowdown" OR "margin pressure" OR "valuation concern")) when:{w}', "Headwinds"),
        ("Global Trade & Tariff Headwinds", f'(India AND (tariff OR "trade deficit" OR "crude oil surge" OR "US yields" OR "export slowdown" OR "geopolitical")) when:{w}', "Headwinds"),
        ("Corporate Earnings & Guidance", f'("earnings growth" OR guidance OR "order book" OR "margin expansion" OR "capex plan") India NSE when:{w}', "Corporate"),
        ("Banking & NBFC Pulse", f'("credit growth" OR "deposit growth" OR NIM OR NPA OR NBFC OR MFI OR "Nifty Bank") India when:{w}', "Sectors"),
        ("IT Services & AI Deals", f'("Nifty IT" OR TCS OR Infosys OR "US tech spending" OR "AI deals" OR "GCC India") when:{w}', "Sectors"),
        ("Pharma Hospitals & CDMO", f'("Nifty Pharma" OR USFDA OR CDMO OR "generic drugs" OR "hospital expansion" OR biosimilars) India when:{w}', "Sectors"),
        ("Auto EV & Ancillaries", f'("auto sales" OR EV OR "two-wheeler" OR "commercial vehicle" OR "tyre" OR "auto components") India when:{w}', "Sectors"),
        ("Power Solar & Green Energy", f'("power demand" OR solar OR "renewable energy" OR "grid transmission" OR "battery storage" OR "green hydrogen") India when:{w}', "Sectors"),
        ("Defence Railways & Infra", f'("defence order" OR "railway capex" OR "highway award" OR shipbuilding OR "EPC order" OR metro) India when:{w}', "Sectors"),
        ("Metals Cement & Chemicals", f'(steel OR aluminium OR copper OR "cement prices" OR "specialty chemicals" OR "China dumping") India when:{w}', "Sectors"),
        ("Real Estate & Housing", f'("housing sales" OR "real estate" OR "office leasing" OR REIT OR "home loan") India when:{w}', "Sectors"),
        ("FMCG Retail & Telecom", f'(FMCG OR "rural demand" OR "telecom tariff" OR ARPU OR "jewellery" OR aviation OR hotel) India when:{w}', "Sectors"),
        ("IPO QIP & M&A Deals", f'(IPO OR DRHP OR QIP OR OFS OR "private equity" OR acquisition) India SEBI when:{w}', "IPO"),
        ("Global Central Banks & Markets", f'(Fed OR FOMC OR BOJ OR ECB OR "US 10-year" OR "S&P 500" OR "China stimulus" OR "dollar index") markets when:{w}', "Global"),
        ("Global Tier-1 Press on India", f'(site:reuters.com OR site:bloomberg.com OR site:ft.com OR site:wsj.com OR site:cnbc.com OR site:economist.com) India when:{w}', "Global"),
    ]
    return [
        (label, f"https://news.google.com/rss/search?q={requests.utils.quote(q)}&hl=en-IN&gl=IN&ceid=IN:en", cat, 1)
        for label, q, cat in queries
    ]


# ---------------------------------------------------------------------------
# 58 INDIAN GOVERNMENT & REGULATORY PORTALS
# ---------------------------------------------------------------------------
GOVT_DOMAINS_TRACKED = [
    "pib.gov.in", "pmindia.gov.in", "finmin.nic.in", "dea.gov.in", "mospi.gov.in",
    "incometaxindia.gov.in", "cbic.gov.in", "gstcouncil.gov.in", "cga.nic.in",
    "niti.gov.in", "dipam.gov.in", "dfs.gov.in",
    "rbi.org.in", "sebi.gov.in", "irdai.gov.in", "pfrda.org.in", "ibbi.gov.in",
    "cci.gov.in", "trai.gov.in", "cercind.gov.in", "pngrb.gov.in", "ifsca.gov.in",
    "mca.gov.in", "npci.org.in",
    "commerce.gov.in", "dpiit.gov.in", "dgft.gov.in", "heavyindustries.gov.in",
    "meity.gov.in", "dot.gov.in", "msme.gov.in", "texmin.gov.in", "mofpi.gov.in", "isro.gov.in",
    "powermin.gov.in", "cea.nic.in", "mnre.gov.in", "coal.gov.in", "mines.gov.in",
    "steel.gov.in", "mopng.gov.in", "ppac.gov.in", "morth.nic.in", "nhai.gov.in",
    "indianrailways.gov.in", "mod.gov.in", "ddpmod.gov.in", "civilaviation.gov.in",
    "dgca.gov.in", "shipmin.gov.in", "mohua.gov.in", "mohfw.gov.in", "cdsco.gov.in",
    "pharmaceuticals.gov.in", "chemicals.gov.in", "fert.nic.in", "agricoop.gov.in", "moef.gov.in",
]

DIRECT_GOVT_FEEDS = [
    ("PIB India", "https://pib.gov.in/RssMain.aspx?ModId=6&Lang=1&Regid=1", "Union Govt", 3),
    ("RBI Press Releases", "https://rbi.org.in/pressreleases_rss.xml", "RBI", 3),
    ("RBI Notifications", "https://rbi.org.in/notifications_rss.xml", "RBI", 3),
    ("RBI Speeches", "https://www.rbi.org.in/speeches_rss.xml", "RBI", 2),
    ("RBI Publications", "https://www.rbi.org.in/Publication_rss.xml", "RBI", 2),
    ("SEBI Circulars", "https://www.sebi.gov.in/sebirss.xml", "SEBI", 3),
]


def build_govt_portal_feeds(is_weekly: bool):
    w = "14d" if is_weekly else "5d"
    groups = [
        ("Finance Tax & Macro Portals", "(site:pib.gov.in OR site:finmin.nic.in OR site:dea.gov.in OR site:mospi.gov.in OR site:cbic.gov.in OR site:gstcouncil.gov.in OR site:incometaxindia.gov.in OR site:niti.gov.in OR site:dipam.gov.in OR site:cga.nic.in OR site:dfs.gov.in)", "Finance & Macro"),
        ("Financial Regulators", "(site:rbi.org.in OR site:sebi.gov.in OR site:irdai.gov.in OR site:pfrda.org.in OR site:ibbi.gov.in OR site:cci.gov.in OR site:trai.gov.in OR site:cercind.gov.in OR site:pngrb.gov.in OR site:ifsca.gov.in OR site:mca.gov.in OR site:npci.org.in)", "Regulators"),
        ("Commerce Industry & Tech", "(site:commerce.gov.in OR site:dpiit.gov.in OR site:dgft.gov.in OR site:heavyindustries.gov.in OR site:meity.gov.in OR site:dot.gov.in OR site:msme.gov.in OR site:texmin.gov.in OR site:mofpi.gov.in OR site:isro.gov.in)", "Industry & Tech"),
        ("Energy Metals & Infra", "(site:powermin.gov.in OR site:cea.nic.in OR site:mnre.gov.in OR site:coal.gov.in OR site:mines.gov.in OR site:steel.gov.in OR site:mopng.gov.in OR site:ppac.gov.in OR site:morth.nic.in OR site:nhai.gov.in OR site:indianrailways.gov.in)", "Energy & Infra"),
        ("Defence Aviation Pharma Agri", "(site:mod.gov.in OR site:ddpmod.gov.in OR site:civilaviation.gov.in OR site:dgca.gov.in OR site:shipmin.gov.in OR site:mohua.gov.in OR site:cdsco.gov.in OR site:pharmaceuticals.gov.in OR site:fert.nic.in OR site:agricoop.gov.in OR site:moef.gov.in)", "Sectoral"),
        ("Cabinet & Ministry Policy News", '("Union Cabinet" OR "Finance Ministry" OR "MoSPI" OR "DPIIT" OR "DGFT" OR "GST Council" OR "NITI Aayog") (approves OR notifies OR releases OR cuts OR hikes) India', "Cabinet & Finance"),
        ("Infra Energy & Defence Policy", '("Ministry of Power" OR "MNRE" OR "Ministry of Defence" OR "DAC clears" OR "NHAI" OR "Indian Railways" OR "MeitY" OR "Steel Ministry") India', "Infra & Defence"),
        ("Regulator Rules & Official Data", '("RBI notifies" OR "SEBI circular" OR "TRAI" OR "IRDAI" OR "CERC" OR "CCI approves" OR "NPCI UPI" OR "DGCA" OR "PPAC" OR "CDSCO") India', "Regulators"),
    ]
    return [
        (label, f"https://news.google.com/rss/search?q={requests.utils.quote(f'{q} when:{w}')}&hl=en-IN&gl=IN&ceid=IN:en", cat, 2)
        for label, q, cat in groups
    ]


NOISE_REGEX = re.compile(
    r"(penny stock|multibagger|turn \d+|stocks to buy under|prediction|check target|"
    r"upper circuit|should you buy|crorepati|astrology|buy or sell|hot stock|bumper return|"
    r"live updates|share price today|horoscope|viral video|cricket|bollywood)",
    re.IGNORECASE,
)

STOPWORDS = {
    "the", "and", "for", "with", "that", "from", "this", "into", "over", "after",
    "amid", "says", "said", "will", "have", "has", "are", "was", "were", "india",
    "indian", "stock", "stocks", "market", "markets", "share", "shares", "today",
    "news", "why", "how", "what", "here", "more", "than", "near", "hits", "sees",
    "ministry", "government", "press", "release", "department", "union",
}

_last_gemini_call = 0.0


def call_gemini_json(client, prompt: str, label: str):
    """Spaces requests by 13s for free-tier RPM limits and cascades through free models."""
    global _last_gemini_call
    elapsed = time.time() - _last_gemini_call
    if _last_gemini_call > 0 and elapsed < 13.0:
        time.sleep(13.0 - elapsed)

    for model_id in MODEL_CASCADE:
        try:
            _last_gemini_call = time.time()
            resp = client.models.generate_content(
                model=model_id,
                contents=prompt,
                config={"response_mime_type": "application/json"},
            )
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", resp.text.strip())
            parsed = json.loads(raw)
            print(f"[{label}] OK via {model_id}.")
            return parsed, model_id
        except Exception as e:
            print(f"[{label}] {model_id} failed: {type(e).__name__}: {e}")
            time.sleep(2)
    return None, "rule-based"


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
        "close": round(curr, 1), "chg_1d": pct(s, 1), "chg_1w": pct(s, 5), "chg_1m": pct(s, 21),
        "rsi_14": compute_rsi(s), "dma_20": round(dma20, 1), "dma_50": round(dma50, 1),
        "dma_200": round(dma200, 1), "support_20d": round(float(s.tail(20).min()), 1),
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
            "name": name, "price": round(float(s.iloc[-1]), 2),
            "chg_1d": pct(s, 1), "chg_1w": pct(s, 5), "chg_1m": pct(s, 21),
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
            "name": name, "chg_1d": pct(s, 1), "chg_1w": pct(s, 5), "chg_1m": pct(s, 21),
            "rs_ratio": rs_ratio, "rs_mom": rs_mom, "quadrant": quad,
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
        "Strong Uptrend" if health >= 68 else
        "Selective / Stock Picker's Market" if health >= 45 else
        "Weak / Cautious Tape"
    )
    breadth = {
        "universe": label, "valid_stocks": valid, "advances": adv, "declines": dec,
        "ad_ratio": round(adv / max(dec, 1), 2), "pct_20dma": p20, "pct_50dma": p50,
        "pct_200dma": p200, "near_52w_high": hi52, "near_52w_low": lo52,
        "health_score": health, "regime": regime,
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
                    return out
        except Exception as e:
            print(f"FII/DII relay error: {e}")

    hist_path = DATA_DIR / "history.json"
    if hist_path.exists():
        for row in reversed(json.loads(hist_path.read_text())):
            if row.get("fii_net") is not None:
                return {
                    "fii": {"date": row["date"], "buy": 0, "sell": 0, "net": row["fii_net"]},
                    "dii": {"date": row["date"], "buy": 0, "sell": 0, "net": row.get("dii_net", 0)},
                }
    return None


# ---------------------------------------------------------------------------
# 1,500+ EXCHANGE FILINGS -> TOP 15-20 HIGHLY BULLISH ACTIONABLE FILINGS
# ---------------------------------------------------------------------------
def _fetch_bse_page(args):
    page, from_dt, to_dt = args
    url = (
        "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w"
        f"?pageno={page}&strCat=-1&strPrevDate={from_dt}&strScrip=&strSearch=P&strToDate={to_dt}&strType=C"
    )
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
        "Referer": "https://www.bseindia.com/",
        "Origin": "https://www.bseindia.com",
        "Accept": "application/json, text/plain, */*",
    }
    try:
        r = requests.get(url, headers=headers, timeout=12)
        if r.status_code == 200:
            return r.json().get("Table", [])
    except Exception:
        pass
    return []


def fetch_bulk_exchange_announcements(is_weekly: bool):
    today_ist = datetime.now(IST).date()
    start_ist = today_ist - timedelta(days=7 if is_weekly else 3)
    all_filings = []
    source_used = "None"

    # Tier 1: NSE date-range corporate announcements
    if RELAY_URL:
        try:
            f_str, t_str = start_ist.strftime("%d-%m-%Y"), today_ist.strftime("%d-%m-%Y")
            r = requests.get(f"{RELAY_URL}?route=announcements&from_date={f_str}&to_date={t_str}", timeout=25)
            if r.status_code == 200 and r.text.strip().startswith("["):
                for idx, item in enumerate(r.json()[:2000], start=1):
                    sym = str(item.get("symbol", "")).strip()
                    if not sym:
                        continue
                    all_filings.append({
                        "id": idx,
                        "symbol": sym,
                        "company": str(item.get("sm_name", sym)).strip(),
                        "subject": re.sub(r"\s+", " ", str(item.get("desc", "")).strip())[:90],
                        "detail": re.sub(r"\s+", " ", str(item.get("attchmntText", "")).strip())[:160],
                        "time": str(item.get("an_dt", "")).strip(),
                        "pdf": str(item.get("attchmntFile", "")).strip(),
                    })
                if all_filings:
                    source_used = "NSE"
        except Exception as e:
            print(f"NSE bulk filings error: {e}")

    # Tier 2: BSE Official Paginated API (36 pages ≈ 1,800 filings)
    if len(all_filings) < 400:
        from_bse, to_bse = start_ist.strftime("%Y%m%d"), today_ist.strftime("%Y%m%d")
        bse_rows = []
        with ThreadPoolExecutor(max_workers=8) as pool:
            tasks = [(p, from_bse, to_bse) for p in range(1, 37)]
            for fut in as_completed([pool.submit(_fetch_bse_page, t) for t in tasks]):
                bse_rows.extend(fut.result())

        seen = set()
        next_id = len(all_filings) + 1
        for item in bse_rows:
            comp = str(item.get("SLONGNAME", "")).strip()
            subj = re.sub(r"\s+", " ", str(item.get("NEWSSUB", "")).strip())
            head = re.sub(r"\s+", " ", str(item.get("HEADLINE", "")).strip())
            key = (comp, subj[:55])
            if not comp or key in seen:
                continue
            seen.add(key)
            att = str(item.get("ATTACHMENTNAME", "")).strip()
            pdf = f"https://www.bseindia.com/xml-data/corpfiling/AttachLive/{att}" if att else ""
            all_filings.append({
                "id": next_id,
                "symbol": comp.split()[0].upper()[:14],
                "company": comp,
                "subject": subj[:90],
                "detail": head[:160],
                "time": str(item.get("NEWS_DT", ""))[:16],
                "pdf": pdf,
            })
            next_id += 1
        if bse_rows:
            source_used = "BSE" if source_used == "None" else "NSE + BSE"

    print(f"[Filings] Collected {len(all_filings)} raw exchange announcements ({source_used}).")
    return all_filings, source_used


def pick_top_bullish_filings(client, all_filings: list, source_used: str, now_ist: datetime) -> dict:
    total = len(all_filings)
    if not all_filings:
        return {"total_scanned": 0, "exchange": source_used, "items": []}

    capped = all_filings[:1800]
    by_id = {f["id"]: f for f in capped}
    compact_lines = "\n".join(
        f"{f['id']}|{f['symbol']}|{f['subject']}|{f['detail'][:115]}"
        for f in capped
    )

    if not client:
        return {"total_scanned": total, "exchange": source_used, "items": []}

    prompt = f"""
You are a top Indian stock analyst reading ALL {len(capped)} corporate filings below from {source_used} (as of {now_ist.strftime("%d %b %Y")}).

GOAL:
Filter out ALL routine compliance noise and select ONLY the TOP 16 to 20 HIGHLY BULLISH, ACTIONABLE corporate announcements that genuinely create positive business value for shareholders.

STRICTLY REJECT (DO NOT PICK):
- Trading window closures, lost/duplicate share certificates, newspaper clippings, routine board/AGM/postal ballot notices, routine investor meetings, small ESOP allotments, registrar compliance certificates, or bearish/negative news (penalties, resignations, downgrades).

ONLY PICK HIGH-CONVICTION BULLISH CATALYSTS:
- Large order wins, LOAs, or government/export contracts (always mention ₹ Cr value if present)
- New plant commissioning, major capacity expansion, or commercial production start
- USFDA / regulatory drug or product approvals, patent grants
- Value-accretive acquisitions, strategic joint ventures, global partnerships, or demergers
- Credit rating upgrades, share buybacks, major debt reduction, or strong earnings/sales beats

STYLE:
Write in super simple, everyday English. Anyone should understand in 5 seconds why this filing is bullish.

RAW FILINGS (ID|SYMBOL|SUBJECT|DETAIL):
{compact_lines}

RETURN STRICT JSON ONLY:
{{
  "items": [
    {{
      "id": 123,
      "tag": "Order Win | Capex | USFDA | M&A / JV | Earnings | Rating Upgrade | Buyback | Contract",
      "conviction": "Very High | High",
      "headline": "Simple 6-11 word headline stating what the company won or achieved",
      "why_bullish": "1 short, easy-to-understand sentence explaining how this helps revenue, profit, or growth"
    }}
  ]
}}
Pick strictly 15 to 20 distinct companies using ONLY exact IDs from the list above. Sort strongest first.
"""
    parsed, model_used = call_gemini_json(client, prompt, "Top Bullish Filings")
    if not parsed or not parsed.get("items"):
        return {"total_scanned": total, "exchange": source_used, "items": []}

    picks, used_syms = [], set()
    for item in parsed["items"][:20]:
        orig = by_id.get(item.get("id"))
        if not orig or orig["symbol"] in used_syms:
            continue
        used_syms.add(orig["symbol"])
        picks.append({
            "symbol": orig["symbol"],
            "company": orig["company"],
            "tag": item.get("tag", "Catalyst"),
            "conviction": item.get("conviction", "High"),
            "headline": item.get("headline", orig["subject"]),
            "why_bullish": item.get("why_bullish", orig["detail"]),
            "time": orig["time"],
            "pdf": orig["pdf"],
        })

    return {
        "total_scanned": total,
        "exchange": source_used,
        "model": model_used,
        "items": picks,
    }


# ---------------------------------------------------------------------------
# FEED INGESTION & CONVERGENCE CLUSTERING (200+ MARKET + 58 GOVT PORTALS)
# ---------------------------------------------------------------------------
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
        limit = 28 if "news.google.com" in url else 12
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
            snippet = re.sub(r"\s+", " ", raw_desc)[:210]
            rows.append({
                "title": title, "snippet": snippet, "publisher": publisher,
                "category": category, "weight": weight, "link": e.get("link", "#"),
            })
    except Exception:
        pass
    return rows


def tokenize(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]{3,}", text.lower()) if w not in STOPWORDS}


def cluster_items(raw_items: list, threshold: float = 0.35):
    clusters = []
    for item in raw_items:
        toks = tokenize(item["title"])
        if len(toks) < 3:
            continue
        matched = None
        for cl in clusters:
            inter = len(toks & cl["tokens"])
            union = len(toks | cl["tokens"])
            if union and (inter / union) >= threshold:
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
                "title": item["title"], "snippet": item["snippet"], "category": item["category"],
                "link": item["link"], "publishers": {item["publisher"]},
                "score": item["weight"], "tokens": set(toks),
            })

    formatted = []
    for cl in clusters:
        pubs = sorted(cl["publishers"])
        formatted.append({
            "title": cl["title"], "snippet": cl["snippet"], "category": cl["category"],
            "link": cl["link"], "source_count": len(pubs), "publishers": pubs[:6],
            "rank_score": cl["score"] + len(pubs) * 2,
        })
    formatted.sort(key=lambda x: x["rank_score"], reverse=True)
    return formatted


def ingest_market_sources(is_weekly: bool):
    feeds = DIRECT_MARKET_FEEDS + build_wide_market_feeds(is_weekly)
    raw_items = []
    with ThreadPoolExecutor(max_workers=20) as pool:
        for fut in as_completed([pool.submit(_fetch_single_feed, f) for f in feeds]):
            raw_items.extend(fut.result())

    pubs = sorted({x["publisher"] for x in raw_items if x["publisher"]})
    clusters = cluster_items(raw_items)
    meta = {
        "raw_items_scanned": len(raw_items),
        "unique_publishers": len(pubs),
        "sample_publishers": pubs[:20],
    }
    print(f"[200+ Market Sites] {len(raw_items)} stories across {len(pubs)} unique sites -> {len(clusters)} clusters.")
    return clusters[:115], meta


def ingest_govt_sources(is_weekly: bool):
    feeds = DIRECT_GOVT_FEEDS + build_govt_portal_feeds(is_weekly)
    raw_items = []
    with ThreadPoolExecutor(max_workers=14) as pool:
        for fut in as_completed([pool.submit(_fetch_single_feed, f) for f in feeds]):
            raw_items.extend(fut.result())

    clusters = cluster_items(raw_items, threshold=0.33)
    meta = {
        "portals_tracked": len(GOVT_DOMAINS_TRACKED),
        "raw_releases_scanned": len(raw_items),
        "deduped_clusters": len(clusters),
    }
    print(f"[58 Govt Portals] {len(raw_items)} releases -> {len(clusters)} deduplicated items.")
    return clusters[:75], meta


def synthesize_govt_top15(client, govt_clusters: list, govt_meta: dict, now_ist: datetime) -> dict:
    fallback = {
        "portals_tracked": govt_meta["portals_tracked"],
        "releases_scanned": govt_meta["raw_releases_scanned"],
        "summary": "Official updates tracked across Indian ministries, RBI, SEBI, and sectoral regulators.",
        "items": [
            {
                "ministry": c["publishers"][0] if c["publishers"] else c["category"],
                "sentiment": "Neutral",
                "title": c["title"],
                "simple_summary": c["snippet"] or "Official update issued.",
                "impacted": c["category"],
                "link": c["link"],
            }
            for c in govt_clusters[:15]
        ],
    }
    if not client or not govt_clusters:
        return fallback

    prompt = f"""
You are explaining official Government of India & Regulator updates to a busy Indian investor (as of {now_ist.strftime("%d %b %Y")}).
These updates were collected from {govt_meta['portals_tracked']} official portals (PIB, Finance Ministry, MoSPI, GST Council, RBI, SEBI, TRAI, IRDAI, CERC, CCI, DGFT, Power, MNRE, Defence, Railways, Aviation, Pharma, etc.).

RULES:
1. MERGE duplicate or overlapping releases into ONE clean point.
2. DROP ceremonial/political fluff (speeches, visits, awards, small co-op bank penalties).
3. PICK ONLY THE TOP 15 MOST IMPORTANT updates that actually affect the Indian economy, taxes, interest rates, or stock market sectors.
4. WRITE IN VERY SIMPLE, EASY-TO-UNDERSTAND ENGLISH. Short sentences. Zero bureaucratic jargon.
5. Tag every point clearly as Bullish, Bearish, or Neutral for Indian businesses/markets.

DEDUPLICATED GOVT RELEASES:
{json.dumps([{'title': c['title'], 'src': c['publishers'][:3], 'cat': c['category'], 'snippet': c['snippet'], 'link': c['link']} for c in govt_clusters[:70]])}

RETURN STRICT JSON ONLY:
{{
  "summary": "2 simple sentences explaining the overall direction of government policy and official data right now.",
  "items": [
    {{
      "ministry": "Short agency name (e.g. RBI, SEBI, Finance Ministry, Cabinet, MoSPI, Power Ministry, Defence, DGFT)",
      "sentiment": "Bullish | Bearish | Neutral",
      "title": "Simple 6-11 word headline of what was announced",
      "simple_summary": "1-2 short, plain-English sentences explaining what changed and why it matters to investors.",
      "impacted": "Specific sectors affected (e.g. Banks, Solar & Power, Defence, Exporters, Infra)",
      "link": "exact matching link URL from input"
    }}
  ]
}}
Return strictly 15 distinct, non-overlapping points ranked most important first.
"""
    parsed, model_used = call_gemini_json(client, prompt, "Govt Top 15")
    if not parsed:
        return fallback
    return {
        "portals_tracked": govt_meta["portals_tracked"],
        "releases_scanned": govt_meta["raw_releases_scanned"],
        "model": model_used,
        "summary": parsed.get("summary", fallback["summary"]),
        "items": parsed.get("items", fallback["items"])[:15],
    }


def synthesize_overview_and_tailwinds(client, snapshot: dict, market_clusters: list, mode: str, now_ist: datetime) -> dict:
    b = snapshot["breadth"]
    n50 = snapshot["levels"].get("nifty50", {})
    bull_pct = min(85, max(15, b["health_score"]))

    fallback = {
        "ai_powered": False, "model": "rule-based",
        "verdict": "Moderately Bullish" if bull_pct >= 58 else "Bearish" if bull_pct <= 42 else "Neutral / Selective",
        "bullish_pct": bull_pct, "bearish_pct": 100 - bull_pct,
        "headline": b["regime"],
        "simple_summary": f"Nifty 50 is at {n50.get('close', '—')} with {b['pct_50dma']}% of tracked stocks above their 50-day average.",
        "tape_check": f"{b['pct_20dma']}% of stocks are above 20 DMA vs {b['pct_50dma']}% above 50 DMA.",
        "bull_case": [f"{b['pct_50dma']}% of tracked stocks remain above their 50-day trend."],
        "bear_case": ["Global yields and crude prices remain key watchpoints."],
        "major_insights": [
            {
                "title": c["title"], "sentiment": "Mixed", "source_count": c["source_count"],
                "summary": c["snippet"] or "Covered across multiple market outlets.", "impacted": c["category"],
            }
            for c in market_clusters[:6]
        ],
        "sector_verdicts": [
            {"sector": s["name"], "sentiment": "Bullish" if s["quadrant"] == "Leading" else "Bearish" if s["quadrant"] == "Lagging" else "Neutral", "reason": f"1W {s['chg_1w']:+}%"}
            for s in snapshot["sectors"][:8]
        ],
        "key_levels": f"Support {n50.get('support_20d', '—')} · 50 DMA {n50.get('dma_50', '—')} · Resistance {n50.get('resistance_20d', '—')}",
        "tailwinds": [],
        "headwinds": [],
    }
    if not client:
        return fallback

    prompt = f"""
You are a plain-speaking Indian market strategist writing an ULTRA-CLEAR, EASY-TO-READ {mode.upper()} SUMMARY and an INDIA TAILWINDS & HEADWINDS guide.
CURRENT DATE: {now_ist.strftime("%A, %d %B %Y, %I:%M %p IST")}.

WRITING RULES (STRICT):
1. SIMPLE ENGLISH ONLY. Write so clearly that an investor understands the entire Indian market in 60 seconds.
2. ZERO JARGON. Ban complex words like "dispersion", "asymmetric", "confluence", "cautious optimism", "rotational headwinds". Explain things directly ("Money is moving into Pharma and Banks while IT is falling").
3. FILTER OUT NOISE. Common out overlapping stories from {snapshot['coverage']['unique_publishers']} sites into only the biggest real drivers.
4. NEVER invent numbers or call past dates (< {now_ist.strftime("%Y-%m-%d")}) upcoming. Use exact numbers from the JSON.

MARKET TAPE DATA:
- Nifty 50 & Bank Nifty Levels: {json.dumps(snapshot['levels'])}
- Breadth ({b['universe']}): {json.dumps(b)}
- FII/DII Flows (₹ Cr): {json.dumps(snapshot['fii_dii'])} | History: {json.dumps(snapshot['history'][-5:])}
- Sector Performance: {json.dumps(snapshot['sectors'])}
- Top Breakouts & Movers: {json.dumps(snapshot['movers'])}
- Global Macro: {json.dumps(snapshot['macro'])}
- Upcoming Catalysts (>= Today): {json.dumps(snapshot['events'][:6])}

CLUSTERED INTELLIGENCE FROM {snapshot['coverage']['unique_publishers']} WEBSITES, NEWSLETTERS & BROKERAGES:
{json.dumps([{'title': c['title'], 'n_sources': c['source_count'], 'pubs': c['publishers'], 'cat': c['category'], 'snippet': c['snippet']} for c in market_clusters[:110]])}

RETURN STRICT JSON ONLY:
{{
  "verdict": "Bullish | Moderately Bullish | Neutral / Selective | Moderately Bearish | Bearish",
  "bullish_pct": 62,
  "bearish_pct": 38,
  "headline": "Clear, simple 6-10 word headline summing up the market right now",
  "simple_summary": "2 short, plain-English sentences explaining where Indian markets stand and what is driving them.",
  "tape_check": "1 plain sentence comparing what news headlines say vs what prices, breadth, and VIX actually show.",
  "bull_case": ["4 short, plain-English bullish points (max 15 words each, with real numbers/sectors)"],
  "bear_case": ["4 short, plain-English bearish risks (max 15 words each, with real numbers/sectors)"],
  "major_insights": [
    {{
      "title": "Simple 5-8 word theme title (not a raw headline)",
      "sentiment": "Bullish | Bearish | Mixed",
      "source_count": 8,
      "summary": "2 very clear, simple sentences explaining what is happening and what it means for investors.",
      "impacted": "Specific sectors or themes affected"
    }}
  ],
  "sector_verdicts": [
    {{
      "sector": "Bank | IT | Pharma | Auto | Metal | Energy | FMCG | Realty | PSU Bank | Infra",
      "sentiment": "Bullish | Neutral | Bearish",
      "reason": "1 simple line combining price trend and news mood"
    }}
  ],
  "key_levels": "Support, 50 DMA, Resistance, and RSI for Nifty 50 in one crisp line",
  "tailwinds": [
    {{
      "title": "Simple 4-8 word India growth driver / tailwind",
      "horizon": "Structural | Near-Term",
      "source_count": 9,
      "simple_explanation": "2 easy-to-read sentences explaining why this is pushing India or specific sectors upward.",
      "winners": "Exact sectors or business types benefiting"
    }}
  ],
  "headwinds": [
    {{
      "title": "Simple 4-8 word India risk / headwind",
      "horizon": "Structural | Near-Term",
      "source_count": 7,
      "simple_explanation": "2 easy-to-read sentences explaining how this hurts margins, growth, or market flows.",
      "losers": "Exact sectors or business types hurt"
    }}
  ]
}}
Provide strictly: 6 major_insights, 8 sector_verdicts, 6 major India tailwinds, and 6 major India headwinds. Ensure bullish_pct + bearish_pct == 100.
"""
    parsed, model_used = call_gemini_json(client, prompt, "Overview & Tailwinds")
    if not parsed:
        return fallback
    parsed["ai_powered"] = True
    parsed["model"] = model_used
    return parsed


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
        except Exception:
            pass

    custom = list(BUILTIN_MACRO_EVENTS)
    india_file = DATA_DIR / "india_events.json"
    if india_file.exists():
        try:
            custom.extend(json.loads(india_file.read_text()))
        except Exception:
            pass

    for ev in custom:
        try:
            ev_date = datetime.strptime(ev["date"], "%Y-%m-%d").date()
            if today <= ev_date <= today + timedelta(days=80):
                key = (ev_date.isoformat(), ev["title"])
                if key in seen:
                    continue
                seen.add(key)
                events.append({
                    "date": ev["date"], "time_ist": ev.get("time_ist", ""),
                    "title": ev["title"], "region": ev.get("region", "India"),
                    "note": ev.get("note", ""),
                    "status": "TODAY" if ev_date == today else ("THIS WEEK" if ev_date <= today + timedelta(days=7) else "UPCOMING"),
                })
        except Exception:
            pass

    return sorted(events, key=lambda x: x["date"])[:10]


def fetch_ipos():
    ipos, seen = [], set()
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
            except Exception:
                pass
        if ipos:
            return ipos[:8]

    try:
        q = requests.utils.quote('(IPO AND ("price band" OR "opens" OR "listing" OR "DRHP" OR "SEBI approval")) India when:7d')
        r = requests.get(f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en", headers={"User-Agent": "Mozilla/5.0"}, timeout=12)
        if r.status_code == 200:
            for e in feedparser.parse(r.content).entries[:8]:
                title = re.sub(r"\s+-\s+[^-]+$", "", e.get("title", "").strip())
                if not title or title in seen or NOISE_REGEX.search(title):
                    continue
                seen.add(title)
                ipos.append({
                    "company": title[:70] + ("…" if len(title) > 70 else ""),
                    "open": e.get("published", "")[5:16] or "Recent",
                    "close": "Radar", "band": "Watch", "size": "Mainboard", "link": e.get("link", ""),
                })
                if len(ipos) >= 6:
                    break
    except Exception:
        pass
    return ipos[:7]


def update_history(date_str: str, nifty_close: float, breadth: dict, fii_dii: dict | None):
    hist_path = DATA_DIR / "history.json"
    history = json.loads(hist_path.read_text()) if hist_path.exists() else []
    entry = {
        "date": date_str, "nifty": nifty_close,
        "health_score": breadth["health_score"], "pct_50dma": breadth["pct_50dma"],
        "fii_net": fii_dii["fii"]["net"] if fii_dii and "fii" in fii_dii else None,
        "dii_net": fii_dii["dii"]["net"] if fii_dii and "dii" in fii_dii else None,
    }
    history = [h for h in history if h["date"] != date_str]
    history.append(entry)
    history = sorted(history, key=lambda x: x["date"])[-90:]
    hist_path.write_text(json.dumps(history, indent=2))
    return history


def main():
    now_ist = datetime.now(IST)
    forced = os.getenv("RUN_MODE", "").strip().lower()
    is_weekly = forced == "weekly" or (not forced and now_ist.weekday() == 5)
    mode = "weekly" if is_weekly else "daily"

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    client = genai.Client(api_key=api_key) if api_key else None

    macro, sectors, charts, levels = fetch_macro_sectors_and_chart()
    vix_val = next((m["price"] for m in macro if m["name"] == "INDIA VIX"), 14.0)
    nifty_val = next((m["price"] for m in macro if m["name"] == "NIFTY 50"), 0.0)

    breadth, movers = fetch_breadth_and_movers(vix_val)
    fii_dii = fetch_fii_dii()
    events = fetch_events()
    ipos = fetch_ipos()
    history = update_history(now_ist.strftime("%Y-%m-%d"), nifty_val, breadth, fii_dii)

    # Parallel multi-source ingestion (200+ market sites, 58 govt portals, 1,500+ exchange filings)
    market_clusters, market_meta = ingest_market_sources(is_weekly)
    govt_clusters, govt_meta = ingest_govt_sources(is_weekly)
    raw_filings, filing_exchange = fetch_bulk_exchange_announcements(is_weekly)

    snapshot = {
        "updated_at": now_ist.strftime("%d %b %Y · %I:%M %p IST"),
        "mode": mode,
        "coverage": market_meta,
        "macro": macro,
        "levels": levels,
        "sectors": sectors,
        "charts": charts,
        "breadth": breadth,
        "movers": movers,
        "fii_dii": fii_dii,
        "history": history[-30:],
        "events": events,
        "ipos": ipos,
    }

    # 3 focused AI calls (spaced safely for Gemini free tier)
    snapshot["overview"] = synthesize_overview_and_tailwinds(client, snapshot, market_clusters, mode, now_ist)
    snapshot["bullish_filings"] = pick_top_bullish_filings(client, raw_filings, filing_exchange, now_ist)
    snapshot["govt_radar"] = synthesize_govt_top15(client, govt_clusters, govt_meta, now_ist)

    target = DATA_DIR / ("weekly_snapshot.json" if is_weekly else "daily_snapshot.json")
    target.write_text(json.dumps(snapshot, indent=2))

    for sibling in ("daily_snapshot.json", "weekly_snapshot.json"):
        p = DATA_DIR / sibling
        if not p.exists():
            p.write_text(json.dumps(snapshot, indent=2))

    print(f"Saved {target} successfully.")


if __name__ == "__main__":
    main()
