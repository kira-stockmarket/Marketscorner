import io
import json
import os
import re
import time
import zipfile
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
RELAY_URL = os.getenv("NSE_RELAY_URL", "").strip().rstrip("/")

MODEL_CASCADE = (
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
)

FALLBACK_UNIVERSE = [
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS", "AXISBANK.NS",
    "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS", "BEL.NS", "BHARTIARTL.NS",
    "BRITANNIA.NS", "CIPLA.NS", "COALINDIA.NS", "DRREDDY.NS", "EICHERMOT.NS",
    "ETERNAL.NS", "GRASIM.NS", "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS",
    "HEROMOTOCO.NS", "HINDALCO.NS", "HINDUNILVR.NS", "ICICIBANK.NS", "INDIGO.NS",
    "INFY.NS", "ITC.NS", "JIOFIN.NS", "JSWSTEEL.NS", "KOTAKBANK.NS",
    "LT.NS", "M&M.NS", "MARUTI.NS", "MAXHEALTH.NS", "NESTLEIND.NS",
    "NTPC.NS", "ONGC.NS", "POWERGRID.NS", "RELIANCE.NS", "SBILIFE.NS",
    "SBIN.NS", "SHRIRAMFIN.NS", "SUNPHARMA.NS", "TATACONSUM.NS", "TATASTEEL.NS",
    "TCS.NS", "TECHM.NS", "TITAN.NS", "TRENT.NS", "ULTRACEMCO.NS",
    "WIPRO.NS", "HAL.NS", "DLF.NS", "VBL.NS", "PIDILITIND.NS",
    "SIEMENS.NS", "ABB.NS", "DMART.NS", "CHOLAFIN.NS", "BAJAJHLDNG.NS",
    "DIVISLAB.NS", "GODREJCP.NS", "HAVELLS.NS", "IOC.NS", "BPCL.NS",
    "GAIL.NS", "PNB.NS", "BANKBARODA.NS", "CANBK.NS", "TVSMOTOR.NS",
    "AMBUJACEM.NS", "VEDL.NS", "NAUKRI.NS", "ICICIGI.NS", "POLYCAB.NS",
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
    {"date": "2026-12-31", "title": "India Core Sector & Fiscal Deficit Data", "region": "India", "note": "Tracks government capex pace and factory output"},
    {"date": "2027-01-12", "title": "India CPI Inflation & IIP Print (Dec)", "region": "India", "note": "Key inflation read following RBI's December rate hike to 6.00%"},
    {"date": "2027-01-27", "title": "US FOMC Rate Decision", "region": "US", "note": "Jan 26–27 meeting; drives US 10Y yields and FII flows"},
    {"date": "2027-02-01", "title": "Union Budget 2027–28", "region": "India", "note": "Capex allocation, fiscal deficit path, and tax announcements"},
    {"date": "2027-02-05", "title": "RBI MPC Rate Decision", "region": "India", "note": "Feb 3–5 meeting; repo rate currently at 6.00%"},
    {"date": "2027-03-17", "title": "US FOMC Rate Decision & Projections", "region": "US", "note": "Mar 16–17 meeting; major global rates and dollar trigger"},
    {"date": "2027-04-28", "title": "US FOMC Rate Decision", "region": "US", "note": "Apr 27–28 Federal Reserve policy meeting"},
]

# ---------------------------------------------------------------------------
# LAYER 1: DIRECT RSS — ALL MAJOR INDIAN NEWSPAPERS, NEWSLETTERS & RESEARCH
# ---------------------------------------------------------------------------
DIRECT_MARKET_FEEDS = [
    ("The Daily Brief by Zerodha", "https://thedailybrief.zerodha.com/feed", "Newsletter", 3),
    ("Zerodha Mind Over Markets", "https://zerodhavarsity.substack.com/feed", "Newsletter", 3),
    ("Zerodha Z-Connect", "https://zerodha.com/z-connect/feed", "Newsletter", 2),
    ("Finshots", "https://finshots.in/archive/rss/", "Newsletter", 3),
    ("Capitalmind", "https://www.capitalmind.in/feed/", "Research", 3),
    ("Alpha Ideas", "https://alphaideas.in/feed/", "Research", 2),
    ("Value Research", "https://www.valueresearchonline.com/rss/stories/", "Research", 2),
    ("Livemint Markets", "https://www.livemint.com/rss/markets", "Markets", 3),
    ("Livemint Economy", "https://www.livemint.com/rss/economy", "Macro", 3),
    ("Livemint Companies", "https://www.livemint.com/rss/companies", "Corporate", 2),
    ("Livemint Money", "https://www.livemint.com/rss/money", "Markets", 2),
    ("ET Markets", "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms", "Markets", 3),
    ("ET Economy", "https://economictimes.indiatimes.com/news/economy/rssfeeds/1373380680.cms", "Macro", 3),
    ("ET Industry", "https://economictimes.indiatimes.com/industry/rssfeeds/13352306.cms", "Sectors", 2),
    ("Business Standard Markets", "https://www.business-standard.com/rss/markets-106.rss", "Markets", 3),
    ("Business Standard Economy", "https://www.business-standard.com/rss/economy-policy-102.rss", "Macro", 3),
    ("Business Standard Companies", "https://www.business-standard.com/rss/companies-101.rss", "Corporate", 2),
    ("Hindu BusinessLine Markets", "https://www.thehindubusinessline.com/markets/feeder/default.rss", "Markets", 2),
    ("Hindu BusinessLine Economy", "https://www.thehindubusinessline.com/economy/feeder/default.rss", "Macro", 2),
    ("Financial Express Markets", "https://www.financialexpress.com/market/feed/", "Markets", 2),
    ("Financial Express Economy", "https://www.financialexpress.com/policy/economy/feed/", "Macro", 2),
    ("Moneycontrol Markets", "https://www.moneycontrol.com/rss/marketreports.xml", "Markets", 2),
    ("Moneycontrol Business", "https://www.moneycontrol.com/rss/business.xml", "Corporate", 2),
    ("CNBC-TV18 Markets", "https://www.cnbctv18.com/commonfeeds/v1/cne/rss/market.xml", "Markets", 2),
    ("CNBC-TV18 Economy", "https://www.cnbctv18.com/commonfeeds/v1/cne/rss/economy.xml", "Macro", 2),
    ("The Hindu Business", "https://www.thehindu.com/business/feeder/default.rss", "Newspaper", 2),
    ("The Hindu Economy", "https://www.thehindu.com/business/Economy/feeder/default.rss", "Newspaper", 2),
    ("The Indian Express Business", "https://indianexpress.com/section/business/feed/", "Newspaper", 2),
    ("Times of India Business", "https://timesofindia.indiatimes.com/rssfeeds/1898055.cms", "Newspaper", 2),
    ("Hindustan Times Business", "https://www.hindustantimes.com/feeds/rss/business/rssfeed.xml", "Newspaper", 2),
    ("NDTV Profit / Business", "https://feeds.feedburner.com/ndtvprofit-latest", "Markets", 2),
    ("India Today Business", "https://www.indiatoday.in/rss/1206513", "Newspaper", 2),
    ("ThePrint Economy", "https://theprint.in/category/economy/feed/", "Newspaper", 2),
    ("OilPrice Energy", "https://oilprice.com/rss/main", "Commodities", 2),
    ("Wolf Street Macro", "https://wolfstreet.com/feed/", "Global", 2),
    ("FXStreet Macro", "https://www.fxstreet.com/rss/news", "Global", 2),
]


def build_wide_market_feeds(is_weekly: bool):
    w = "7d" if is_weekly else "2d"
    queries = [
        ("India Equities Tape", f'(Nifty OR Sensex OR "Dalal Street" OR "Indian equities") when:{w}', "Markets"),
        ("Global Brokerages India", f'(Jefferies OR CLSA OR Nomura OR Goldman OR "Morgan Stanley" OR JPMorgan OR Citi OR UBS OR HSBC OR Bernstein OR Macquarie) India stocks when:{w}', "Brokerage"),
        ("Domestic Brokerages India", f'("Motilal Oswal" OR "Kotak Institutional" OR Nuvama OR Emkay OR "JM Financial" OR IIFL OR "ICICI Direct" OR "HDFC Securities" OR "Axis Securities" OR Prabhudas) India stocks when:{w}', "Brokerage"),
        ("Stock Research Platforms", f'(Trendlyne OR Screener OR Tickertape OR Tijori OR "NDTV Profit" OR "Morningstar India" OR Equitymaster OR MarketsMojo OR StockEdge) India stocks when:{w}', "Research"),
        ("FII DII & Mutual Funds", f'(FII OR FPI OR DII OR "mutual fund inflows" OR SIP OR AMFI OR "bulk deal" OR "block deal" OR NSDL) India when:{w}', "Flows"),
        ("India Capex & Manufacturing", f'(India AND (capex OR PLI OR semiconductor OR "data centre" OR EMS OR "electronics manufacturing" OR "China plus one")) when:{w}', "Tailwinds"),
        ("India Consumption & Digital", f'(India AND (UPI OR premiumisation OR "tourism boom" OR "quick commerce" OR "rural recovery" OR "credit demand" OR GCC)) when:{w}', "Tailwinds"),
        ("India Macro & Inflation Risks", f'(India AND (inflation OR "rate hike" OR "rupee falls" OR "FII outflow" OR slowdown OR "margin pressure" OR "valuation concern")) when:{w}', "Headwinds"),
        ("Global Trade & Tariff Risks", f'(India AND (tariff OR "trade deficit" OR "crude oil surge" OR "US yields" OR "export slowdown" OR geopolitical OR "supply chain")) when:{w}', "Headwinds"),
        ("Corporate Earnings & Guidance", f'("earnings growth" OR guidance OR "order book" OR "margin expansion" OR "capex plan" OR concall) India NSE when:{w}', "Corporate"),
        ("Banking & NBFC Pulse", f'("credit growth" OR "deposit growth" OR NIM OR NPA OR NBFC OR MFI OR "Nifty Bank" OR "PSU banks") India when:{w}', "Sectors"),
        ("IT Services & AI Deals", f'("Nifty IT" OR TCS OR Infosys OR "US tech spending" OR "AI deals" OR "GCC India" OR SaaS) when:{w}', "Sectors"),
        ("Pharma Hospitals & CDMO", f'("Nifty Pharma" OR USFDA OR CDMO OR "generic drugs" OR "hospital expansion" OR biosimilars OR API) India when:{w}', "Sectors"),
        ("Auto EV & Ancillaries", f'("auto sales" OR EV OR "two-wheeler" OR "commercial vehicle" OR tyre OR "auto components") India when:{w}', "Sectors"),
        ("Power Solar & Green Energy", f'("power demand" OR solar OR "renewable energy" OR "grid transmission" OR "battery storage" OR "green hydrogen" OR nuclear) India when:{w}', "Sectors"),
        ("Defence Railways & Infra", f'("defence order" OR "railway capex" OR "highway award" OR shipbuilding OR "EPC order" OR metro OR ports) India when:{w}', "Sectors"),
        ("Metals Cement & Chemicals", f'(steel OR aluminium OR copper OR "cement prices" OR "specialty chemicals" OR "China dumping" OR "safeguard duty") India when:{w}', "Sectors"),
        ("Real Estate & Housing", f'("housing sales" OR "real estate" OR "office leasing" OR REIT OR "home loan" OR pre-sales) India when:{w}', "Sectors"),
        ("FMCG Retail & Telecom", f'(FMCG OR "rural demand" OR "telecom tariff" OR ARPU OR jewellery OR aviation OR hotel OR QSR) India when:{w}', "Sectors"),
        ("IPO QIP & M&A Deals", f'(IPO OR DRHP OR QIP OR OFS OR "private equity" OR acquisition OR demerger) India SEBI when:{w}', "IPO"),
        ("Global Central Banks & Markets", f'(Fed OR FOMC OR BOJ OR ECB OR "US 10-year" OR "S&P 500" OR "China stimulus" OR "dollar index" OR gold) markets when:{w}', "Global"),
        ("Global Tier-1 Press on India", f'(site:reuters.com OR site:bloomberg.com OR site:ft.com OR site:wsj.com OR site:cnbc.com OR site:economist.com OR site:nikkei.com) India when:{w}', "Global"),
        ("Business Magazines & Tech Press", f'(site:deccanherald.com OR site:telegraphindia.com OR site:tribuneindia.com OR site:businesstoday.in OR site:forbesindia.com OR site:fortuneindia.com OR site:inc42.com OR site:entrackr.com OR site:yourstory.com OR site:the-ken.com) India when:{w}', "Markets"),
        ("Commodities Shipping & Logistics", f'("Baltic Dry" OR container OR freight OR LNG OR "iron ore" OR "coking coal" OR "palm oil" OR sugar OR cotton) India when:{w}', "Commodities"),
        ("Startups Fintech & Digital", f'(fintech OR "payment aggregator" OR AI OR "cloud capex" OR "quick commerce" OR "EV charging") India when:{w}', "Tech"),
    ]
    return [
        (label, f"https://news.google.com/rss/search?q={requests.utils.quote(q)}&hl=en-IN&gl=IN&ceid=IN:en", cat, 1)
        for label, q, cat in queries
    ]


GOVT_DOMAINS_TRACKED = [
    "pib.gov.in", "pmindia.gov.in", "finmin.nic.in", "dea.gov.in", "doe.gov.in",
    "dor.gov.in", "dfs.gov.in", "dipam.gov.in", "dpe.gov.in", "mospi.gov.in",
    "incometaxindia.gov.in", "cbic.gov.in", "gstcouncil.gov.in", "gst.gov.in",
    "cga.nic.in", "niti.gov.in", "indiabudget.gov.in", "data.gov.in",
    "cag.gov.in", "fincomindia.nic.in", "fiuindia.gov.in", "enforcementdirectorate.gov.in",
    "icegate.gov.in", "egazette.gov.in",
    "rbi.org.in", "sebi.gov.in", "irdai.gov.in", "pfrda.org.in", "ibbi.gov.in",
    "cci.gov.in", "trai.gov.in", "cercind.gov.in", "pngrb.gov.in", "ifsca.gov.in",
    "mca.gov.in", "npci.org.in", "nabard.org", "sidbi.in", "nhb.org.in",
    "eximbankindia.in", "nclt.gov.in", "nclat.nic.in", "nfra.gov.in", "dicgc.org.in",
    "ccilindia.com", "nsdl.co.in", "cdslindia.com", "aera.gov.in",
    "commerce.gov.in", "dpiit.gov.in", "dgft.gov.in", "dgtr.gov.in", "investindia.gov.in",
    "heavyindustries.gov.in", "meity.gov.in", "dot.gov.in", "msme.gov.in", "texmin.gov.in",
    "mofpi.gov.in", "isro.gov.in", "inspace.gov.in", "dst.gov.in", "dbtindia.gov.in",
    "csir.res.in", "bis.gov.in", "ipindia.gov.in", "gem.gov.in", "startupindia.gov.in",
    "stpi.in", "cert-in.org.in", "uidai.gov.in", "ecgc.in",
    "powermin.gov.in", "cea.nic.in", "mnre.gov.in", "ireda.in", "seci.co.in",
    "beeindia.gov.in", "grid-india.in", "coal.gov.in", "mines.gov.in", "ibm.gov.in",
    "gsi.gov.in", "steel.gov.in", "mopng.gov.in", "ppac.gov.in", "dghindia.gov.in",
    "dae.gov.in", "aerb.gov.in", "npcil.nic.in", "mercomindia.com", "pfclindia.com",
    "morth.nic.in", "nhai.gov.in", "nhidcl.com", "indianrailways.gov.in", "dfccil.com",
    "mod.gov.in", "ddpmod.gov.in", "drdo.gov.in", "civilaviation.gov.in", "dgca.gov.in",
    "aai.aero", "shipmin.gov.in", "iwai.nic.in", "dgshipping.gov.in", "mohua.gov.in",
    "smartcities.gov.in", "jalshakti-dowr.gov.in", "cwc.gov.in", "moef.gov.in", "cpcb.nic.in",
    "mohfw.gov.in", "cdsco.gov.in", "pharmaceuticals.gov.in", "nppaindia.nic.in", "icmr.gov.in",
    "fssai.gov.in", "chemicals.gov.in", "fert.nic.in", "agricoop.gov.in", "dfpd.gov.in",
    "fci.gov.in", "apeda.gov.in", "mpeda.gov.in", "spicesboard.in", "teaboard.gov.in",
    "rural.nic.in", "labour.gov.in", "epfindia.gov.in", "esic.gov.in", "imd.gov.in",
    "midcindia.org", "gidb.org", "guidance.tn.gov.in", "investkarnataka.co.in", "invest.up.gov.in",
    "investpunjab.gov.in", "federalreserve.gov", "treasury.gov", "bls.gov", "bea.gov",
    "imf.org", "worldbank.org", "ecb.europa.eu", "boj.or.jp", "bankofengland.co.uk",
    "opec.org", "iea.org", "bis.org",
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
    feeds = []
    for i in range(0, len(GOVT_DOMAINS_TRACKED), 10):
        batch = GOVT_DOMAINS_TRACKED[i:i + 10]
        site_q = "(" + " OR ".join(f"site:{d}" for d in batch) + f") when:{w}"
        url = f"https://news.google.com/rss/search?q={requests.utils.quote(site_q)}&hl=en-IN&gl=IN&ceid=IN:en"
        feeds.append((f"Govt Portals Batch {i // 10 + 1}", url, "Official Portal", 2))

    extra = [
        ("Cabinet & Ministry Policy", f'("Union Cabinet" OR "Finance Ministry" OR "MoSPI" OR "DPIIT" OR "DGFT" OR "DGTR" OR "GST Council" OR "NITI Aayog") (approves OR notifies OR releases OR cuts OR hikes) India when:{w}', "Cabinet & Finance"),
        ("Infra Energy & Defence Policy", f'("Ministry of Power" OR "MNRE" OR "Ministry of Defence" OR "DAC clears" OR "NHAI" OR "Indian Railways" OR "MeitY" OR "Steel Ministry" OR "Coal Ministry") India when:{w}', "Infra & Defence"),
        ("Regulator Rules & Official Data", f'("RBI notifies" OR "SEBI circular" OR "TRAI" OR "IRDAI" OR "CERC" OR "CCI approves" OR "NPCI UPI" OR "DGCA" OR "PPAC" OR "CDSCO" OR "NPPA") India when:{w}', "Regulators"),
    ]
    for label, q, cat in extra:
        feeds.append((label, f"https://news.google.com/rss/search?q={requests.utils.quote(q)}&hl=en-IN&gl=IN&ceid=IN:en", cat, 2))
    return feeds


STOPWORDS = {
    "the", "and", "for", "with", "that", "from", "this", "into", "over", "after",
    "amid", "says", "said", "will", "have", "has", "are", "was", "were", "india",
    "indian", "stock", "stocks", "market", "markets", "share", "shares", "today",
    "news", "why", "how", "what", "here", "more", "than", "near", "hits", "sees",
    "ministry", "government", "press", "release", "department", "union",
}

_last_gemini_call = 0.0


def call_gemini_json(client, prompt: str, label: str):
    """Spaces calls by 13s for free-tier RPM limits and retries temporary 503/429 spikes."""
    global _last_gemini_call
    elapsed = time.time() - _last_gemini_call
    if _last_gemini_call > 0 and elapsed < 13.0:
        time.sleep(13.0 - elapsed)

    for attempt in range(2):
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
                err_txt = str(e)
                print(f"[{label}] {model_id} (try {attempt + 1}) failed: {type(e).__name__}: {err_txt[:140]}")
                time.sleep(6 if ("503" in err_txt or "429" in err_txt) else 2)
        if attempt == 0:
            print(f"[{label}] High demand — waiting 25s before retry round 2...")
            time.sleep(25)
    return None, "rule-based"


# ---------------------------------------------------------------------------
# QUANTITATIVE TAPE, BREADTH, LEVELS, MOVERS & FLOWS
# ---------------------------------------------------------------------------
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


def normalize_sector_name(industry: str) -> str:
    ind = str(industry or "").strip().lower()
    if not ind:
        return "Other"
    if "financial" in ind or "bank" in ind:
        return "Financials & Banks"
    if "information technology" in ind or "software" in ind:
        return "IT"
    if "healthcare" in ind or "pharma" in ind:
        return "Pharma & Healthcare"
    if "automobile" in ind or "auto" in ind:
        return "Auto"
    if "fast moving" in ind or "fmcg" in ind:
        return "FMCG"
    if "metal" in ind or "mining" in ind:
        return "Metal & Mining"
    if "realty" in ind or "real estate" in ind:
        return "Realty"
    if "oil" in ind or "gas" in ind or "power" in ind or "energy" in ind:
        return "Energy & Power"
    if "capital goods" in ind or "construction" in ind or "infra" in ind:
        return "Infra & Cap Goods"
    if "chemical" in ind:
        return "Chemicals"
    if "telecomm" in ind or "media" in ind:
        return "Telecom & Media"
    if "consumer durables" in ind or "consumer services" in ind:
        return "Consumer & Retail"
    return industry.strip()[:22]


def load_breadth_universe():
    """Returns (yf_tickers, label, symbol_to_sector_map) from NSE Nifty 500 CSV."""
    sector_map = {}
    if RELAY_URL:
        try:
            r = requests.get(f"{RELAY_URL}?route=nifty500", timeout=15)
            if r.status_code == 200 and len(r.text) > 1000:
                df = pd.read_csv(io.StringIO(r.text))
                df.columns = [c.strip() for c in df.columns]
                sym_col = next((c for c in df.columns if c.lower() == "symbol"), None)
                ind_col = next((c for c in df.columns if c.lower() == "industry"), None)
                if sym_col:
                    syms = []
                    for _, row in df.iterrows():
                        s = str(row.get(sym_col, "")).strip().upper()
                        if not s or "DUMMY" in s:
                            continue
                        syms.append(f"{s}.NS")
                        if ind_col:
                            sector_map[s] = normalize_sector_name(row.get(ind_col, ""))
                    syms = list(dict.fromkeys(syms))
                    if len(syms) >= 200:
                        print(f"Loaded {len(syms)} symbols + sector map from NSE Nifty 500 relay (using top 250).")
                        return syms[:250], f"Nifty Top {min(len(syms), 250)}", sector_map
        except Exception as e:
            print(f"Nifty 500 relay fallback: {e}")
    return FALLBACK_UNIVERSE, f"Nifty Liquid {len(FALLBACK_UNIVERSE)}", sector_map


# ---------------------------------------------------------------------------
# SMART MONEY ROTATION: SECTOR DELIVERY % + F&O OI LONG BUILDUP (NSE ARCHIVES)
# ---------------------------------------------------------------------------
NSE_ARCHIVE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/csv,application/zip,application/octet-stream,*/*;q=0.8",
    "Accept-Language": "en-IN,en;q=0.9",
    "Referer": "https://www.nseindia.com/all-reports",
}


def _download_cm_delivery_csv(dt: datetime.date):
    url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{dt.strftime('%d%m%Y')}.csv"
    try:
        r = requests.get(url, headers=NSE_ARCHIVE_HEADERS, timeout=15)
        if r.status_code == 200 and len(r.content) > 10000 and b"DELIV_PER" in r.content[:600]:
            df = pd.read_csv(io.BytesIO(r.content))
            df.columns = [c.strip() for c in df.columns]
            if "SERIES" in df.columns:
                df["SERIES"] = df["SERIES"].astype(str).str.strip()
                df = df[df["SERIES"] == "EQ"].copy()
            df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip().str.upper()
            for col in ("PREV_CLOSE", "CLOSE_PRICE", "TTL_TRD_QNTY", "TURNOVER_LACS", "DELIV_QTY", "DELIV_PER"):
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col].astype(str).str.strip(), errors="coerce")
            df = df.dropna(subset=["SYMBOL", "CLOSE_PRICE", "TTL_TRD_QNTY", "DELIV_QTY"])
            return df
    except Exception:
        pass
    return None


def _download_fo_bhavcopy(dt: datetime.date):
    url = f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{dt.strftime('%Y%m%d')}_F_0000.csv.zip"
    try:
        r = requests.get(url, headers=NSE_ARCHIVE_HEADERS, timeout=18)
        if r.status_code == 200 and len(r.content) > 5000:
            with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                csv_name = next((n for n in zf.namelist() if n.lower().endswith(".csv")), None)
                if not csv_name:
                    return None
                df = pd.read_csv(zf.open(csv_name), low_memory=False)
                df.columns = [c.strip() for c in df.columns]
                if "FinInstrmTp" not in df.columns or "TckrSymb" not in df.columns:
                    return None
                df["FinInstrmTp"] = df["FinInstrmTp"].astype(str).str.strip()
                stf = df[df["FinInstrmTp"] == "STF"].copy()
                if stf.empty:
                    return None
                stf["TckrSymb"] = stf["TckrSymb"].astype(str).str.strip().str.upper()
                for col in ("OpnIntrst", "ChngInOpnIntrst", "ClsPric", "PrvsClsgPric", "TtlTrfVal"):
                    if col in stf.columns:
                        stf[col] = pd.to_numeric(stf[col], errors="coerce").fillna(0.0)
                return stf
    except Exception:
        pass
    return None


def _sector_delivery_from_df(cm_df: pd.DataFrame, sector_map: dict) -> dict:
    sub = cm_df[cm_df["SYMBOL"].isin(sector_map)].copy()
    if sub.empty:
        return {}
    sub["SECTOR"] = sub["SYMBOL"].map(sector_map)
    sub["DELIV_VAL"] = (sub["DELIV_QTY"] / sub["TTL_TRD_QNTY"].replace(0, np.nan)).clip(0, 1) * sub["TURNOVER_LACS"]
    grp = sub.groupby("SECTOR").agg(
        turn=("TURNOVER_LACS", "sum"),
        deliv_val=("DELIV_VAL", "sum"),
        cnt=("SYMBOL", "count"),
    )
    out = {}
    for sec, row in grp.iterrows():
        if row["turn"] > 0 and row["cnt"] >= 3:
            out[sec] = round((row["deliv_val"] / row["turn"]) * 100, 2)
    return out


def fetch_smart_money_rotation(sector_map: dict) -> dict:
    """Computes sector-wise cash Delivery % delta + all-expiry F&O Stock Futures OI Buildup."""
    empty = {
        "as_of": None, "sectors": [], "top_accumulation_stocks": [],
        "rotation_in": [], "rotation_out": [], "status": "unavailable",
    }
    if not sector_map:
        return empty

    today = datetime.now(IST).date()
    cm_df, fo_df, valid_dt = None, None, None
    for delta in range(0, 8):
        cand = today - timedelta(days=delta)
        if cand.weekday() >= 5:
            continue
        df_try = _download_cm_delivery_csv(cand)
        if df_try is not None and not df_try.empty:
            cm_df = df_try
            valid_dt = cand
            fo_df = _download_fo_bhavcopy(cand)
            break

    if cm_df is None or valid_dt is None:
        print("[Smart Money] Could not fetch NSE EOD delivery bhavcopy in last 7 days.")
        return empty

    # Load or backfill rolling 10-day sector delivery baseline
    dh_path = DATA_DIR / "delivery_history.json"
    deliv_hist = json.loads(dh_path.read_text()) if dh_path.exists() else {}

    today_key = valid_dt.strftime("%Y-%m-%d")
    today_sec_deliv = _sector_delivery_from_df(cm_df, sector_map)
    deliv_hist[today_key] = today_sec_deliv

    # If fewer than 4 historical sessions stored, backfill up to 4 prior trading days once
    if len(deliv_hist) < 4:
        backfilled = 0
        for delta in range(1, 10):
            if backfilled >= 4:
                break
            prev_dt = valid_dt - timedelta(days=delta)
            if prev_dt.weekday() >= 5:
                continue
            pk = prev_dt.strftime("%Y-%m-%d")
            if pk in deliv_hist:
                continue
            prev_cm = _download_cm_delivery_csv(prev_dt)
            if prev_cm is not None and not prev_cm.empty:
                deliv_hist[pk] = _sector_delivery_from_df(prev_cm, sector_map)
                backfilled += 1

    # Keep latest 12 sessions sorted
    sorted_keys = sorted(deliv_hist.keys())[-12:]
    deliv_hist = {k: deliv_hist[k] for k in sorted_keys}
    dh_path.write_text(json.dumps(deliv_hist, indent=2))

    prior_keys = [k for k in sorted_keys if k != today_key]

    # Aggregate Stock Futures OI across ALL expiries per symbol (avoids rollover noise)
    fo_by_sym = {}
    if fo_df is not None and not fo_df.empty:
        for sym, g in fo_df.groupby("TckrSymb"):
            tot_oi = float(g["OpnIntrst"].sum())
            chg_oi = float(g["ChngInOpnIntrst"].sum())
            prev_oi = tot_oi - chg_oi
            oi_pct = round((chg_oi / prev_oi) * 100, 2) if prev_oi > 0 else 0.0
            # Near-month (largest OI contract) price move
            top_row = g.sort_values("OpnIntrst", ascending=False).iloc[0]
            p_prev = float(top_row.get("PrvsClsgPric", 0))
            p_cls = float(top_row.get("ClsPric", 0))
            p_chg = round(((p_cls - p_prev) / p_prev) * 100, 2) if p_prev > 0 else 0.0
            fo_by_sym[sym] = {
                "oi": tot_oi, "chg_oi": chg_oi, "oi_pct": oi_pct, "fo_pchg": p_chg,
            }

    # Combine Cash Delivery + F&O OI at stock level, then roll up to sector level
    sub = cm_df[cm_df["SYMBOL"].isin(sector_map)].copy()
    sub["SECTOR"] = sub["SYMBOL"].map(sector_map)
    sub["P_CHG"] = ((sub["CLOSE_PRICE"] - sub["PREV_CLOSE"]) / sub["PREV_CLOSE"].replace(0, np.nan)) * 100
    sub["DELIV_RATIO"] = (sub["DELIV_QTY"] / sub["TTL_TRD_QNTY"].replace(0, np.nan)).clip(0, 1) * 100

    stock_signals = []
    sector_rows = []

    for sec, g in sub.groupby("SECTOR"):
        if len(g) < 3:
            continue
        sec_deliv = today_sec_deliv.get(sec, round(float(g["DELIV_RATIO"].mean()), 2))
        prior_vals = [deliv_hist[k][sec] for k in prior_keys if sec in deliv_hist[k]]
        avg_deliv = round(sum(prior_vals) / len(prior_vals), 2) if prior_vals else sec_deliv
        deliv_delta = round(sec_deliv - avg_deliv, 2)

        # Turnover-weighted sector 1D price change
        tot_turn = float(g["TURNOVER_LACS"].sum())
        sec_pchg = round(float((g["P_CHG"].fillna(0) * g["TURNOVER_LACS"]).sum() / tot_turn), 2) if tot_turn > 0 else 0.0

        # F&O stocks in this sector
        fo_oi_pcts, long_cnt, short_cnt, sc_cnt, lu_cnt = [], 0, 0, 0, 0
        sec_top_stocks = []
        for _, row in g.iterrows():
            sym = row["SYMBOL"]
            fo = fo_by_sym.get(sym)
            if not fo:
                continue
            fo_oi_pcts.append(fo["oi_pct"])
            p_c = float(row["P_CHG"]) if pd.notna(row["P_CHG"]) else fo["fo_pchg"]
            oi_c = fo["oi_pct"]
            d_pct = round(float(row["DELIV_RATIO"]), 1)

            if p_c >= 0.2 and oi_c >= 0.5:
                long_cnt += 1
                if d_pct >= max(35.0, avg_deliv):
                    sec_top_stocks.append({
                        "symbol": sym, "sector": sec, "price": round(float(row["CLOSE_PRICE"]), 1),
                        "price_chg": round(p_c, 2), "oi_chg": oi_c, "deliv_pct": d_pct,
                        "signal": "Long Buildup + High Delivery",
                    })
            elif p_c <= -0.2 and oi_c >= 0.5:
                short_cnt += 1
            elif p_c >= 0.2 and oi_c <= -0.5:
                sc_cnt += 1
            elif p_c <= -0.2 and oi_c <= -0.5:
                lu_cnt += 1

        stock_signals.extend(sec_top_stocks)
        avg_oi_chg = round(sum(fo_oi_pcts) / len(fo_oi_pcts), 2) if fo_oi_pcts else 0.0

        # Classify OI stance & Institutional Rotation Signal
        if sec_pchg >= 0.15 and avg_oi_chg >= 0.4:
            oi_stance = "Long Buildup"
        elif sec_pchg >= 0.15 and avg_oi_chg <= -0.4:
            oi_stance = "Short Covering"
        elif sec_pchg <= -0.15 and avg_oi_chg >= 0.4:
            oi_stance = "Short Buildup"
        elif sec_pchg <= -0.15 and avg_oi_chg <= -0.4:
            oi_stance = "Long Unwinding"
        else:
            oi_stance = "Neutral OI"

        if oi_stance == "Long Buildup" and deliv_delta >= 1.5:
            rot_signal = "Fund Rotation In"
            rot_score = 3
        elif (sec_pchg > 0 and deliv_delta >= 2.5) or (oi_stance == "Long Buildup" and deliv_delta >= 0):
            rot_signal = "Accumulation"
            rot_score = 2
        elif oi_stance == "Short Covering":
            rot_signal = "Short Covering"
            rot_score = 1
        elif oi_stance == "Short Buildup":
            rot_signal = "Fund Rotation Out"
            rot_score = -3
        elif oi_stance == "Long Unwinding" or (sec_pchg < -0.3 and deliv_delta <= -2.0):
            rot_signal = "Distribution"
            rot_score = -2
        else:
            rot_signal = "Neutral"
            rot_score = 0

        sec_top_stocks.sort(key=lambda x: (x["oi_chg"] + x["deliv_pct"] * 0.2), reverse=True)
        sector_rows.append({
            "sector": sec,
            "delivery_pct": sec_deliv,
            "delivery_avg": avg_deliv,
            "delivery_delta": deliv_delta,
            "oi_chg_pct": avg_oi_chg,
            "price_chg_1d": sec_pchg,
            "oi_stance": oi_stance,
            "rotation_signal": rot_signal,
            "rotation_score": rot_score,
            "fo_stocks": len(fo_oi_pcts),
            "long_buildup_cnt": long_cnt,
            "short_buildup_cnt": short_cnt,
            "leaders": [x["symbol"] for x in sec_top_stocks[:3]],
        })

    sector_rows.sort(key=lambda x: (x["rotation_score"], x["delivery_delta"], x["oi_chg_pct"]), reverse=True)
    stock_signals.sort(key=lambda x: (x["oi_chg"] * 0.6 + x["deliv_pct"] * 0.25 + x["price_chg"] * 1.5), reverse=True)

    rot_in = [x["sector"] for x in sector_rows if x["rotation_score"] >= 2][:3]
    rot_out = [x["sector"] for x in sector_rows if x["rotation_score"] <= -2][-3:]

    print(f"[Smart Money] EOD {today_key} loaded ({len(sector_rows)} sectors, {len(fo_by_sym)} F&O stocks, {len(prior_keys)}D baseline). In: {rot_in} | Out: {rot_out}")
    return {
        "as_of": valid_dt.strftime("%d %b %Y"),
        "baseline_days": len(prior_keys),
        "fo_available": bool(fo_by_sym),
        "rotation_in": rot_in,
        "rotation_out": rot_out,
        "sectors": sector_rows,
        "top_accumulation_stocks": stock_signals[:12],
        "status": "ok",
    }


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
        q_base = {"Leading": 30, "Improving": 24, "Weakening": 15, "Lagging": 8}[quad]
        mom_adj = max(-8, min(10, int(round(rs_mom * 1.4))))
        tape_score = max(2, min(40, q_base + mom_adj))

        sectors.append({
            "name": name, "chg_1d": pct(s, 1), "chg_1w": pct(s, 5), "chg_1m": pct(s, 21),
            "rs_ratio": rs_ratio, "rs_mom": rs_mom, "quadrant": quad, "tape_score": tape_score,
        })
    sectors.sort(key=lambda x: x["tape_score"], reverse=True)
    return macro, sectors, {"nifty": chart_price, "dma50": chart_dma50}, levels


def fetch_breadth_and_movers(vix_val: float, tickers: list, label: str):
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
                    print(f"FII/DII loaded via NSE relay: FII {out.get('fii', {}).get('net')} Cr, DII {out.get('dii', {}).get('net')} Cr")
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
# UNFILTERED INGESTION + DEDUPLICATION (ZERO PYTHON CENSORSHIP)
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
        limit = 30 if "news.google.com" in url else 15
        for e in parsed.entries[:limit]:
            raw_title = e.get("title", "").strip()
            if not raw_title:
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
                "title": title, "snippet": snippet, "publisher": publisher,
                "category": category, "weight": weight, "link": e.get("link", "#"),
            })
    except Exception:
        pass
    return rows


def tokenize(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]{3,}", text.lower()) if w not in STOPWORDS}


def deduplicate_clusters(raw_items: list, threshold: float = 0.36):
    clusters = []
    for item in raw_items:
        toks = tokenize(item["title"])
        if len(toks) < 2:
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

    out = []
    for cl in clusters:
        pubs = sorted(cl["publishers"])
        out.append({
            "title": cl["title"], "snippet": cl["snippet"], "category": cl["category"],
            "link": cl["link"], "source_count": len(pubs), "publishers": pubs[:6],
            "rank_score": cl["score"] + len(pubs) * 2,
        })
    out.sort(key=lambda x: x["rank_score"], reverse=True)
    return out


def ingest_market_sources(is_weekly: bool):
    feeds = DIRECT_MARKET_FEEDS + build_wide_market_feeds(is_weekly)
    raw_items = []
    with ThreadPoolExecutor(max_workers=24) as pool:
        for fut in as_completed([pool.submit(_fetch_single_feed, f) for f in feeds]):
            raw_items.extend(fut.result())

    pubs = sorted({x["publisher"] for x in raw_items if x["publisher"]})
    clusters = deduplicate_clusters(raw_items)
    meta = {
        "raw_items_scanned": len(raw_items),
        "unique_publishers": len(pubs),
        "sample_publishers": pubs[:25],
    }
    print(f"[Market & Newspapers] {len(raw_items)} stories across {len(pubs)} unique sites -> {len(clusters)} unique clusters.")
    return clusters[:240], meta


def ingest_govt_sources(is_weekly: bool):
    feeds = DIRECT_GOVT_FEEDS + build_govt_portal_feeds(is_weekly)
    raw_items = []
    with ThreadPoolExecutor(max_workers=18) as pool:
        for fut in as_completed([pool.submit(_fetch_single_feed, f) for f in feeds]):
            raw_items.extend(fut.result())

    clusters = deduplicate_clusters(raw_items, threshold=0.33)
    meta = {
        "portals_tracked": len(GOVT_DOMAINS_TRACKED),
        "raw_releases_scanned": len(raw_items),
        "deduped_clusters": len(clusters),
    }
    print(f"[{len(GOVT_DOMAINS_TRACKED)} Govt Portals] {len(raw_items)} releases -> {len(clusters)} unique items.")
    return clusters[:110], meta


# ---------------------------------------------------------------------------
# BULK CORPORATE FILINGS (1,500-1,800+ RAW NSE/BSE FILINGS)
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
        if r.status_code == 200 and r.text.strip().startswith("{"):
            return r.json().get("Table", [])
    except Exception:
        pass
    return []


def fetch_bulk_exchange_announcements(is_weekly: bool):
    today_ist = datetime.now(IST).date()
    start_ist = today_ist - timedelta(days=7 if is_weekly else 3)
    all_filings = []
    source_used = "None"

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
                        "id": idx, "symbol": sym,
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
                "id": next_id, "symbol": comp.split()[0].upper()[:14],
                "company": comp, "subject": subj[:90], "detail": head[:160],
                "time": str(item.get("NEWS_DT", ""))[:16], "pdf": pdf,
            })
            next_id += 1
        if bse_rows:
            source_used = "BSE" if source_used == "None" else "NSE + BSE"

    print(f"[Filings] Collected {len(all_filings)} raw exchange announcements ({source_used}).")
    return all_filings, source_used


# ---------------------------------------------------------------------------
# AUDITABLE FORWARD-RETURN SCORECARD FOR AI BULLISH FILINGS
# ---------------------------------------------------------------------------
def update_filing_scorecard(new_picks: list, date_str: str) -> dict:
    sc_path = DATA_DIR / "scorecard.json"
    records = json.loads(sc_path.read_text()) if sc_path.exists() else []

    existing_keys = {(r["symbol"], r["date"]) for r in records}
    for p in new_picks[:12]:
        sym = re.sub(r"[^A-Z0-9&-]", "", str(p.get("symbol", "")).upper())
        if not sym or len(sym) > 15 or (sym, date_str) in existing_keys:
            continue
        records.append({
            "date": date_str, "symbol": sym,
            "tag": p.get("tag", "Catalyst"),
            "headline": p.get("headline", "")[:90],
            "entry_price": None, "current_price": None, "return_pct": None,
        })
        existing_keys.add((sym, date_str))

    records = sorted(records, key=lambda x: x["date"], reverse=True)[:45]
    unique_syms = sorted({f"{r['symbol']}.NS" for r in records})

    if unique_syms:
        try:
            dl = yf.download(unique_syms, period="1mo", progress=False, auto_adjust=True)["Close"]
            if isinstance(dl, pd.Series):
                dl = dl.to_frame(name=unique_syms[0])
            for r in records:
                col = f"{r['symbol']}.NS"
                if col not in dl.columns:
                    continue
                s = dl[col].dropna()
                if s.empty:
                    continue
                curr_p = round(float(s.iloc[-1]), 2)
                if r["entry_price"] is None:
                    r["entry_price"] = curr_p
                r["current_price"] = curr_p
                if r["entry_price"] and r["entry_price"] > 0:
                    r["return_pct"] = round(((curr_p - r["entry_price"]) / r["entry_price"]) * 100, 2)
        except Exception as e:
            print(f"Scorecard price update note: {e}")

    sc_path.write_text(json.dumps(records, indent=2))
    tracked = [r for r in records if r["return_pct"] is not None]
    matured = [r for r in tracked if r["date"] < date_str]
    wins = sum(1 for r in matured if r["return_pct"] > 0)
    avg_ret = round(sum(r["return_pct"] for r in matured) / len(matured), 2) if matured else 0.0

    return {
        "total_tracked": len(tracked), "matured_count": len(matured),
        "win_rate_pct": round((wins / len(matured)) * 100, 1) if matured else None,
        "avg_return_pct": avg_ret if matured else None,
        "recent_picks": tracked[:10],
    }


# ---------------------------------------------------------------------------
# 4-PASS INSTITUTIONAL AI MAP-REDUCE PIPELINE
# ---------------------------------------------------------------------------
def pass1_macro_and_tailwinds(client, market_clusters: list, market_meta: dict, mode: str, now_ist: datetime) -> dict:
    fallback = {
        "editorial_digest": "Market themes clustered across Indian newspapers and research desks.",
        "tailwinds": [], "headwinds": [], "second_order_map": [],
    }
    if not client or not market_clusters:
        return fallback

    compact_news = "\n".join(
        f"[{c['source_count']}x|{c['category']}] {c['title']} — {c['snippet'][:140]}"
        for c in market_clusters[:220]
    )

    prompt = f"""
You are a Buy-Side Macro & Sector Strategist in India ({mode.upper()} edition, {now_ist.strftime("%A, %d %B %Y")}).
Below are ALL {len(market_clusters[:220])} unique stories from {market_meta['unique_publishers']} sites, all major Indian newspapers, Zerodha newsletters, Finshots, and brokerage notes — zero pre-filtering.

CRITICAL: Do NOT act like a news summarizer. Translate raw news into BUSINESS MECHANICS, TAILWINDS/HEADWINDS, and SECOND-ORDER P&L IMPACTS.
Discard all clickbait, celebrity/non-market fluff, and generic stock tips yourself.

ALL UNIQUE STORIES:
{compact_news}

RETURN STRICT JSON ONLY:
{{
  "editorial_digest": "3 crisp, factual sentences summarizing the dominant cross-market consensus right now.",
  "tailwinds": [
    {{
      "title": "Simple 4-8 word India growth driver",
      "horizon": "Structural | Near-Term",
      "source_count": 7,
      "simple_explanation": "2 plain-English sentences explaining what is lifting earnings or capex.",
      "winners": "Exact Indian sectors or sub-sectors benefiting"
    }}
  ],
  "headwinds": [
    {{
      "title": "Simple 4-8 word India risk / drag",
      "horizon": "Structural | Near-Term",
      "source_count": 6,
      "simple_explanation": "2 plain-English sentences explaining what is hurting margins, growth, or FII flows.",
      "losers": "Exact Indian sectors or sub-sectors hurt"
    }}
  ],
  "second_order_map": [
    {{
      "trigger": "Concrete macro, commodity, trade, or policy trigger happening right now (with real number/fact)",
      "pnl_effect": "1 crisp sentence explaining the direct margin, cost, or demand chain reaction",
      "winners": "Indian sectors/business models that gain from this trigger",
      "losers": "Indian sectors/business models that get squeezed by this trigger"
    }}
  ]
}}
Provide strictly 6 tailwinds, 6 headwinds, and 4 high-impact second_order_map chains. Plain English only, zero jargon.
"""
    parsed, model_used = call_gemini_json(client, prompt, "Pass 1 · Macro & Second-Order")
    if not parsed:
        return fallback
    parsed["model"] = model_used
    return parsed


def pass2_filings_analyst(client, all_filings: list, source_used: str, now_ist: datetime) -> dict:
    total = len(all_filings)
    if not all_filings or not client:
        return {"total_scanned": total, "exchange": source_used, "sector_waves": "", "items": []}

    capped = all_filings[:1800]
    by_id = {f["id"]: f for f in capped}
    compact_lines = "\n".join(
        f"{f['id']}|{f['symbol']}|{f['subject']}|{f['detail'][:115]}"
        for f in capped
    )

    prompt = f"""
You are a top Indian equity analyst screening ALL {len(capped)} raw corporate filings from {source_used} (as of {now_ist.strftime("%d %b %Y")}).

YOUR JOB:
1. Reject ALL routine compliance notices (trading window closures, lost certificates, postal ballots, routine investor meets, small ESOPs, newspaper clippings) and bearish/negative filings.
2. Select ONLY the TOP 16 to 20 HIGHLY BULLISH, ACTIONABLE filings that materially boost revenue, order book, capacity, or valuation:
   - Large order wins / LOAs / export or government contracts (always cite ₹ Cr size if present)
   - New plant commissioning, commercial production start, or major capex expansion
   - USFDA / regulatory approvals, patents, strategic JVs, acquisitions, demergers
   - Credit rating upgrades, share buybacks, debt reduction, strong earnings/sales beats
3. Quantify `sector_waves`: which Indian sectors saw the heaviest cluster of bullish orders/capex in these filings?

RAW FILINGS (ID|SYMBOL|SUBJECT|DETAIL):
{compact_lines}

RETURN STRICT JSON ONLY:
{{
  "sector_waves": "1-2 concrete sentences naming which sectors saw a wave of bullish order wins, capex, or approvals across these filings.",
  "items": [
    {{
      "id": 123,
      "tag": "Order Win | Capex | USFDA | M&A / JV | Earnings | Rating Upgrade | Buyback | Contract",
      "conviction": "Very High | High",
      "headline": "Simple 6-11 word headline stating what the company won or achieved",
      "why_bullish": "1 short, plain-English sentence explaining how this lifts revenue, profit, or growth"
    }}
  ]
}}
Pick strictly 15 to 20 distinct companies using ONLY exact IDs from above. Sort strongest first.
"""
    parsed, model_used = call_gemini_json(client, prompt, "Pass 2 · Filings Analyst")
    if not parsed or not parsed.get("items"):
        return {"total_scanned": total, "exchange": source_used, "sector_waves": "", "items": []}

    picks, used_syms = [], set()
    for item in parsed["items"][:20]:
        orig = by_id.get(item.get("id"))
        if not orig or orig["symbol"] in used_syms:
            continue
        used_syms.add(orig["symbol"])
        picks.append({
            "symbol": orig["symbol"], "company": orig["company"],
            "tag": item.get("tag", "Catalyst"), "conviction": item.get("conviction", "High"),
            "headline": item.get("headline", orig["subject"]),
            "why_bullish": item.get("why_bullish", orig["detail"]),
            "time": orig["time"], "pdf": orig["pdf"],
        })

    return {
        "total_scanned": total, "exchange": source_used, "model": model_used,
        "sector_waves": parsed.get("sector_waves", ""), "items": picks,
    }


def pass3_govt_analyst(client, govt_clusters: list, govt_meta: dict, now_ist: datetime) -> dict:
    fallback = {
        "portals_tracked": govt_meta["portals_tracked"],
        "releases_scanned": govt_meta["raw_releases_scanned"],
        "summary": "Official updates tracked across 150 Indian ministries, RBI, SEBI, and global macro institutions.",
        "items": [
            {
                "ministry": c["publishers"][0] if c["publishers"] else c["category"],
                "sentiment": "Neutral", "title": c["title"],
                "simple_summary": c["snippet"] or "Official release published.",
                "impacted": c["category"], "link": c["link"],
            }
            for c in govt_clusters[:15]
        ],
    }
    if not client or not govt_clusters:
        return fallback

    prompt = f"""
You are a Policy & Regulatory Analyst summarizing official releases from {govt_meta['portals_tracked']} Government of India & global macro portals (PIB, Finance, MoSPI, GST Council, RBI, SEBI, TRAI, IRDAI, CERC, CCI, DGFT, Power, MNRE, Defence, Railways, Aviation, Pharma, IMF, Fed) as of {now_ist.strftime("%d %b %Y")}.

YOUR JOB:
1. Merge overlapping releases into ONE clean point.
2. Reject ceremonial/political fluff (visits, speeches, awards, minor co-op bank penalties).
3. Pick ONLY the TOP 15 MARKET-MOVING policy decisions, duty/tax shifts, regulatory circulars, or macro data prints.
4. Explain in super simple English what changed and which Indian sectors win or lose.

OFFICIAL RELEASES:
{json.dumps([{'title': c['title'], 'src': c['publishers'][:3], 'cat': c['category'], 'snippet': c['snippet'], 'link': c['link']} for c in govt_clusters[:95]])}

RETURN STRICT JSON ONLY:
{{
  "summary": "2 crisp sentences summing up the big policy & official data direction for Indian markets right now.",
  "items": [
    {{
      "ministry": "Short agency name (e.g. RBI, SEBI, Finance Ministry, Cabinet, MoSPI, Power Ministry, Defence, DGFT)",
      "sentiment": "Bullish | Bearish | Neutral",
      "title": "Simple 6-11 word headline of what was announced",
      "simple_summary": "1-2 plain-English sentences explaining what changed and how it hits or helps company earnings.",
      "impacted": "Specific sectors affected",
      "link": "exact matching link URL from input"
    }}
  ]
}}
Return strictly 15 distinct points ranked most important first.
"""
    parsed, model_used = call_gemini_json(client, prompt, "Pass 3 · Govt Analyst")
    if not parsed:
        return fallback
    return {
        "portals_tracked": govt_meta["portals_tracked"],
        "releases_scanned": govt_meta["raw_releases_scanned"],
        "model": model_used,
        "summary": parsed.get("summary", fallback["summary"]),
        "items": parsed.get("items", fallback["items"])[:15],
    }


def load_thesis_memory(mode: str) -> list:
    p = DATA_DIR / "thesis_memory.json"
    if p.exists():
        try:
            data = json.loads(p.read_text())
            return data.get(mode, [])[-5:]
        except Exception:
            pass
    return []


def save_thesis_memory(mode: str, overview: dict, date_str: str):
    p = DATA_DIR / "thesis_memory.json"
    data = {}
    if p.exists():
        try:
            data = json.loads(p.read_text())
        except Exception:
            data = {}
    hist = [x for x in data.get(mode, []) if x.get("date") != date_str]
    hist.append({
        "date": date_str, "verdict": overview.get("verdict"),
        "bullish_pct": overview.get("bullish_pct"), "headline": overview.get("headline"),
        "best_sectors": overview.get("best_sectors", []),
        "avoid_sectors": overview.get("avoid_sectors", []),
    })
    data[mode] = hist[-14:]
    p.write_text(json.dumps(data, indent=2))


def pass4_chief_strategist(
    client,
    snapshot: dict,
    p1_macro: dict,
    p2_filings: dict,
    p3_govt: dict,
    memory: list,
    mode: str,
    now_ist: datetime,
) -> dict:
    b = snapshot["breadth"]
    n50 = snapshot["levels"].get("nifty50", {})
    bull_pct = min(85, max(15, b["health_score"]))

    fallback_ranking = []
    for s in snapshot["sectors"]:
        score = min(100, int(round(s["tape_score"] * 2.4)))
        fallback_ranking.append({
            "sector": s["name"], "conviction_score": score,
            "tape_score": s["tape_score"], "filing_score": 10, "policy_score": 10, "narrative_score": 10,
            "signal": "High-Conviction Leader" if s["quadrant"] == "Leading" else "Avoid / Headwind" if s["quadrant"] == "Lagging" else "Neutral / Watch",
            "chg_1w": s["chg_1w"], "chg_1m": s["chg_1m"], "quadrant": s["quadrant"],
            "reason": f"1W {s['chg_1w']:+}% · 1M {s['chg_1m']:+}% ({s['quadrant']})",
        })

    fallback = {
        "ai_powered": False, "model": "rule-based",
        "verdict": "Moderately Bullish" if bull_pct >= 58 else "Bearish" if bull_pct <= 42 else "Neutral / Selective",
        "bullish_pct": bull_pct, "bearish_pct": 100 - bull_pct,
        "headline": b["regime"],
        "simple_summary": f"Nifty 50 sits at {n50.get('close', '—')} with {b['pct_50dma']}% of tracked stocks above their 50-day average.",
        "tape_check": f"{b['pct_20dma']}% above 20 DMA vs {b['pct_50dma']}% above 50 DMA.",
        "best_sectors": [x["sector"] for x in fallback_ranking[:2]],
        "avoid_sectors": [x["sector"] for x in fallback_ranking[-2:]],
        "what_changed": [], "sector_ranking": fallback_ranking,
        "bull_case": [f"{b['pct_50dma']}% of tracked stocks hold above their 50-day trend."],
        "bear_case": ["Global rates and crude volatility remain key watchpoints."],
        "key_levels": f"Support {n50.get('support_20d', '—')} · 50 DMA {n50.get('dma_50', '—')} · Resistance {n50.get('resistance_20d', '—')}",
        "tailwinds": p1_macro.get("tailwinds", []),
        "headwinds": p1_macro.get("headwinds", []),
        "second_order_map": p1_macro.get("second_order_map", []),
    }
    if not client:
        return fallback

    sector_tape_lookup = {s["name"]: s for s in snapshot["sectors"]}
    sm = snapshot.get("smart_money", {})
    sm_compact = [
        {
            "sector": x["sector"], "deliv": x["delivery_pct"], "deliv_delta": x["delivery_delta"],
            "oi_chg": x["oi_chg_pct"], "signal": x["rotation_signal"],
        }
        for x in sm.get("sectors", [])[:10]
    ]

    prompt = f"""
You are Chief Investment Strategist writing the 60-SECOND ACTIONABLE {mode.upper()} ONE-PAGER for `marketscorner by Aastik Agarwal`.
CURRENT DATE: {now_ist.strftime("%A, %d %B %Y, %I:%M %p IST")}.

RULES (STRICT — INSTITUTIONAL DECISION ENGINE, NOT A NEWS AGGREGATOR):
1. Plain, sharp English. Zero fluff, zero generic news recaps.
2. DELTA FIRST: Compare today against `THESIS_MEMORY` and tell the investor strictly WHAT CHANGED (`what_changed`): New Inflections, Escalating Trends, or Fading Hype.
3. USE SMART MONEY ROTATION DATA: Factor in NSE Sector Delivery % Delta + F&O OI Long/Short Buildup (`SMART_MONEY_ROTATION`) when explaining where institutional funds are moving.
4. SCORE EVERY SECTOR (10 sectors): Python computed hard `tape_score` (0–40). You score:
   - `filing_score` (0–20): Based on Pass 2 corporate filings & order-book waves
   - `policy_score` (0–20): Based on Pass 3 govt/regulator decisions
   - `narrative_score` (0–20): Based on Pass 1 media, brokerage & macro consensus
5. SPOT DIVERGENCES: High `narrative_score` (>=14) + weak `tape_score` (<=16) -> `"Narrative Trap"`. Low `narrative_score` (<=9) + strong `tape_score` (>=26) -> `"Quiet Accumulation"`.
6. NEVER invent numbers or call past dates (< {now_ist.strftime("%Y-%m-%d")}) upcoming.

THESIS_MEMORY:
{json.dumps(memory) if memory else "First run — highlight the freshest shifts in today's tape, filings, and policy."}

SMART_MONEY_ROTATION (NSE Cash Delivery % Delta + F&O Stock Futures OI):
{json.dumps({'as_of': sm.get('as_of'), 'rotation_in': sm.get('rotation_in'), 'rotation_out': sm.get('rotation_out'), 'sectors': sm_compact})}

HARD MARKET TAPE:
- Levels: {json.dumps(snapshot['levels'])}
- Breadth ({b['universe']}): {json.dumps(b)}
- FII/DII Flows (₹ Cr): {json.dumps(snapshot['fii_dii'])} | History: {json.dumps(snapshot['history'][-5:])}
- Sector Tape Scores (0–40): {json.dumps([{'sector': s['name'], 'tape_score': s['tape_score'], 'chg_1w': s['chg_1w'], 'chg_1m': s['chg_1m'], 'quadrant': s['quadrant']} for s in snapshot['sectors']])}
- Global Macro: {json.dumps(snapshot['macro'])}

DISTILLED ANALYST OUTPUTS:
- Pass 1 (Macro & Tailwinds): {json.dumps({'digest': p1_macro.get('editorial_digest'), 'tailwinds': [x['title'] for x in p1_macro.get('tailwinds', [])], 'headwinds': [x['title'] for x in p1_macro.get('headwinds', [])]})}
- Pass 2 (1,500+ Filings Wave): {json.dumps({'waves': p2_filings.get('sector_waves'), 'top_picks': [{'sym': x['symbol'], 'tag': x['tag'], 'headline': x['headline']} for x in p2_filings.get('items', [])[:10]]})}
- Pass 3 (150 Govt Portals): {json.dumps({'summary': p3_govt.get('summary'), 'top_policy': [{'min': x['ministry'], 'sent': x['sentiment'], 'title': x['title'], 'impacted': x.get('impacted', '')} for x in p3_govt.get('items', [])[:8]]})}

RETURN STRICT JSON ONLY:
{{
  "verdict": "Bullish | Moderately Bullish | Neutral / Selective | Moderately Bearish | Bearish",
  "bullish_pct": 62,
  "bearish_pct": 38,
  "headline": "Sharp 6-10 word actionable market verdict",
  "simple_summary": "2 crisp sentences stating where institutional capital is rotating, what changed, and how to position right now.",
  "tape_check": "1 plain sentence checking whether news hype matches actual Nifty breadth, delivery %, OI buildup, and FII/DII flows.",
  "what_changed": [
    {{
      "type": "New Inflection | Escalating | Fading / Trap",
      "title": "Crisp 5-8 word shift",
      "detail": "1-2 short sentences explaining what specifically changed vs recent days and why it is actionable."
    }}
  ],
  "sector_scores": [
    {{
      "sector": "Bank | IT | Pharma | Auto | FMCG | Metal | Realty | Energy | PSU Bank | Infra",
      "filing_score": 14,
      "policy_score": 15,
      "narrative_score": 14,
      "signal": "High-Conviction Leader | Quiet Accumulation | Improving | Narrative Trap | Avoid / Headwind | Neutral",
      "reason": "1 sharp sentence explaining the exact actionable angle (tape + delivery/OI + orders + policy)"
    }}
  ],
  "bull_case": ["4 short, concrete bullish drivers (max 15 words each)"],
  "bear_case": ["4 short, concrete bearish risks (max 15 words each)"],
  "key_levels": "Nifty Support, 50 DMA, Resistance, and RSI in one crisp line"
}}
Provide strictly 3 to 4 items in `what_changed` and ALL 10 sectors in `sector_scores`. Ensure bullish_pct + bearish_pct == 100.
"""
    parsed, model_used = call_gemini_json(client, prompt, "Pass 4 · Chief Strategist")
    if not parsed:
        return fallback

    ranked = []
    ai_sec_map = {str(x.get("sector", "")).strip().lower(): x for x in parsed.get("sector_scores", [])}
    for sec_name, tape in sector_tape_lookup.items():
        ai_s = ai_sec_map.get(sec_name.lower(), {})
        f_sc = max(0, min(20, int(ai_s.get("filing_score", 10))))
        p_sc = max(0, min(20, int(ai_s.get("policy_score", 10))))
        n_sc = max(0, min(20, int(ai_s.get("narrative_score", 10))))
        t_sc = tape["tape_score"]
        total = max(0, min(100, t_sc + f_sc + p_sc + n_sc))

        sig = ai_s.get("signal") or "Neutral"
        if n_sc >= 14 and t_sc <= 16:
            sig = "Narrative Trap"
        elif n_sc <= 9 and t_sc >= 26:
            sig = "Quiet Accumulation"

        ranked.append({
            "sector": sec_name, "conviction_score": total,
            "tape_score": t_sc, "filing_score": f_sc, "policy_score": p_sc, "narrative_score": n_sc,
            "signal": sig, "chg_1w": tape["chg_1w"], "chg_1m": tape["chg_1m"],
            "quadrant": tape["quadrant"],
            "reason": ai_s.get("reason", f"1W {tape['chg_1w']:+}% ({tape['quadrant']})"),
        })
    ranked.sort(key=lambda x: x["conviction_score"], reverse=True)

    return {
        "ai_powered": True, "model": model_used,
        "verdict": parsed.get("verdict", fallback["verdict"]),
        "bullish_pct": parsed.get("bullish_pct", bull_pct),
        "bearish_pct": parsed.get("bearish_pct", 100 - bull_pct),
        "headline": parsed.get("headline", fallback["headline"]),
        "simple_summary": parsed.get("simple_summary", fallback["simple_summary"]),
        "tape_check": parsed.get("tape_check", fallback["tape_check"]),
        "best_sectors": [x["sector"] for x in ranked[:2]],
        "avoid_sectors": [x["sector"] for x in ranked[-2:]],
        "what_changed": parsed.get("what_changed", [])[:4],
        "sector_ranking": ranked,
        "bull_case": parsed.get("bull_case", fallback["bull_case"]),
        "bear_case": parsed.get("bear_case", fallback["bear_case"]),
        "key_levels": parsed.get("key_levels", fallback["key_levels"]),
        "tailwinds": p1_macro.get("tailwinds", []),
        "headwinds": p1_macro.get("headwinds", []),
        "second_order_map": p1_macro.get("second_order_map", []),
    }


# ---------------------------------------------------------------------------
# EVENTS, IPOS & HISTORY
# ---------------------------------------------------------------------------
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
                if not title or title in seen:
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
    date_str = now_ist.strftime("%Y-%m-%d")
    forced = os.getenv("RUN_MODE", "").strip().lower()
    is_weekly = forced == "weekly" or (not forced and now_ist.weekday() == 5)
    mode = "weekly" if is_weekly else "daily"

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    client = genai.Client(api_key=api_key) if api_key else None

    macro, sectors, charts, levels = fetch_macro_sectors_and_chart()
    vix_val = next((m["price"] for m in macro if m["name"] == "INDIA VIX"), 14.0)
    nifty_val = next((m["price"] for m in macro if m["name"] == "NIFTY 50"), 0.0)

    tickers, uni_label, sector_map = load_breadth_universe()
    breadth, movers = fetch_breadth_and_movers(vix_val, tickers, uni_label)
    smart_money = fetch_smart_money_rotation(sector_map)
    fii_dii = fetch_fii_dii()
    events = fetch_events()
    ipos = fetch_ipos()
    history = update_history(date_str, nifty_val, breadth, fii_dii)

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
        "smart_money": smart_money,
        "fii_dii": fii_dii,
        "history": history[-30:],
        "events": events,
        "ipos": ipos,
    }

    memory = load_thesis_memory(mode)
    p1_macro = pass1_macro_and_tailwinds(client, market_clusters, market_meta, mode, now_ist)
    p2_filings = pass2_filings_analyst(client, raw_filings, filing_exchange, now_ist)
    p3_govt = pass3_govt_analyst(client, govt_clusters, govt_meta, now_ist)
    p4_overview = pass4_chief_strategist(client, snapshot, p1_macro, p2_filings, p3_govt, memory, mode, now_ist)

    snapshot["overview"] = p4_overview
    snapshot["bullish_filings"] = p2_filings
    snapshot["govt_radar"] = p3_govt
    snapshot["scorecard"] = update_filing_scorecard(p2_filings.get("items", []), date_str)

    save_thesis_memory(mode, p4_overview, date_str)

    target = DATA_DIR / ("weekly_snapshot.json" if is_weekly else "daily_snapshot.json")
    target.write_text(json.dumps(snapshot, indent=2))

    for sibling in ("daily_snapshot.json", "weekly_snapshot.json"):
        p = DATA_DIR / sibling
        if not p.exists():
            p.write_text(json.dumps(snapshot, indent=2))

    print(f"Saved {target} successfully (Institutional 4-Pass + Smart Money Rotation complete).")


if __name__ == "__main__":
    main()
