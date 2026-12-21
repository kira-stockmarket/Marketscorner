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
    # High-Signal Indian Newsletters & Research Desks
    ("The Daily Brief by Zerodha", "https://thedailybrief.zerodha.com/feed", "Newsletter", 3),
    ("Zerodha Mind Over Markets", "https://zerodhavarsity.substack.com/feed", "Newsletter", 3),
    ("Zerodha Z-Connect", "https://zerodha.com/z-connect/feed", "Newsletter", 2),
    ("Finshots", "https://finshots.in/archive/rss/", "Newsletter", 3),
    ("Capitalmind", "https://www.capitalmind.in/feed/", "Research", 3),
    ("Alpha Ideas", "https://alphaideas.in/feed/", "Research", 2),
    ("Value Research", "https://www.valueresearchonline.com/rss/stories/", "Research", 2),
    # Financial Newspapers & Business Press (Direct)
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
    # Major National Newspapers (Business & Economy Sections)
    ("The Hindu Business", "https://www.thehindu.com/business/feeder/default.rss", "Newspaper", 2),
    ("The Hindu Economy", "https://www.thehindu.com/business/Economy/feeder/default.rss", "Newspaper", 2),
    ("The Indian Express Business", "https://indianexpress.com/section/business/feed/", "Newspaper", 2),
    ("Times of India Business", "https://timesofindia.indiatimes.com/rssfeeds/1898055.cms", "Newspaper", 2),
    ("Hindustan Times Business", "https://www.hindustantimes.com/feeds/rss/business/rssfeed.xml", "Newspaper", 2),
    ("NDTV Profit / Business", "https://feeds.feedburner.com/ndtvprofit-latest", "Markets", 2),
    ("India Today Business", "https://www.indiatoday.in/rss/1206513", "Newspaper", 2),
    ("ThePrint Economy", "https://theprint.in/category/economy/feed/", "Newspaper", 2),
    # Global Macro, Commodities & Smart Research
    ("OilPrice Energy", "https://oilprice.com/rss/main", "Commodities", 2),
    ("Wolf Street Macro", "https://wolfstreet.com/feed/", "Global", 2),
    ("FXStreet Macro", "https://www.fxstreet.com/rss/news", "Global", 2),
]


# ---------------------------------------------------------------------------
# LAYER 2: WIDE-NET 500+ SITES, BROKERAGES, PLATFORMS & SECTORAL FEEDS
# ---------------------------------------------------------------------------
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
        ("Startups Fintech & Digital", f'(fintech OR "payment aggregator" OR AI OR "cloud capex" OR "quick commerce" OR EV charging) India when:{w}', "Tech"),
    ]
    return [
        (label, f"https://news.google.com/rss/search?q={requests.utils.quote(q)}&hl=en-IN&gl=IN&ceid=IN:en", cat, 1)
        for label, q, cat in queries
    ]


# ---------------------------------------------------------------------------
# LAYER 3: 150 OFFICIAL INDIAN & GLOBAL GOVERNMENT / REGULATORY PORTALS
# ---------------------------------------------------------------------------
GOVT_DOMAINS_TRACKED = [
    # Union Cabinet, Finance, Tax, Budgets & Macro Data (24)
    "pib.gov.in", "pmindia.gov.in", "finmin.nic.in", "dea.gov.in", "doe.gov.in",
    "dor.gov.in", "dfs.gov.in", "dipam.gov.in", "dpe.gov.in", "mospi.gov.in",
    "incometaxindia.gov.in", "cbic.gov.in", "gstcouncil.gov.in", "gst.gov.in",
    "cga.nic.in", "niti.gov.in", "indiabudget.gov.in", "data.gov.in",
    "cag.gov.in", "fincomindia.nic.in", "fiuindia.gov.in", "enforcementdirectorate.gov.in",
    "icegate.gov.in", "egazette.gov.in",
    # Financial, Corporate & Sectoral Regulators (24)
    "rbi.org.in", "sebi.gov.in", "irdai.gov.in", "pfrda.org.in", "ibbi.gov.in",
    "cci.gov.in", "trai.gov.in", "cercind.gov.in", "pngrb.gov.in", "ifsca.gov.in",
    "mca.gov.in", "npci.org.in", "nabard.org", "sidbi.in", "nhb.org.in",
    "eximbankindia.in", "nclt.gov.in", "nclat.nic.in", "nfra.gov.in", "dicgc.org.in",
    "ccilindia.com", "nsdl.co.in", "cdslindia.com", "aera.gov.in",
    # Trade, Commerce, Industry, Tech & Science (24)
    "commerce.gov.in", "dpiit.gov.in", "dgft.gov.in", "dgtr.gov.in", "investindia.gov.in",
    "heavyindustries.gov.in", "meity.gov.in", "dot.gov.in", "msme.gov.in", "texmin.gov.in",
    "mofpi.gov.in", "isro.gov.in", "inspace.gov.in", "dst.gov.in", "dbtindia.gov.in",
    "csir.res.in", "bis.gov.in", "ipindia.gov.in", "gem.gov.in", "startupindia.gov.in",
    "stpi.in", "cert-in.org.in", "uidai.gov.in", "ecgc.in",
    # Energy, Power, Renewables, Metals & Mining (20)
    "powermin.gov.in", "cea.nic.in", "mnre.gov.in", "ireda.in", "seci.co.in",
    "beeindia.gov.in", "grid-india.in", "coal.gov.in", "mines.gov.in", "ibm.gov.in",
    "gsi.gov.in", "steel.gov.in", "mopng.gov.in", "ppac.gov.in", "dghindia.gov.in",
    "dae.gov.in", "aerb.gov.in", "npcil.nic.in", "mercomindia.com", "pfclindia.com",
    # Infrastructure, Transport, Defence, Aviation & Urban (20)
    "morth.nic.in", "nhai.gov.in", "nhidcl.com", "indianrailways.gov.in", "dfccil.com",
    "mod.gov.in", "ddpmod.gov.in", "drdo.gov.in", "civilaviation.gov.in", "dgca.gov.in",
    "aai.aero", "shipmin.gov.in", "iwai.nic.in", "dgshipping.gov.in", "mohua.gov.in",
    "smartcities.gov.in", "jalshakti-dowr.gov.in", "cwc.gov.in", "moef.gov.in", "cpcb.nic.in",
    # Health, Pharma, Chemicals, Agriculture, Rural & Labour (20)
    "mohfw.gov.in", "cdsco.gov.in", "pharmaceuticals.gov.in", "nppaindia.nic.in", "icmr.gov.in",
    "fssai.gov.in", "chemicals.gov.in", "fert.nic.in", "agricoop.gov.in", "dfpd.gov.in",
    "fci.gov.in", "apeda.gov.in", "mpeda.gov.in", "spicesboard.in", "teaboard.gov.in",
    "rural.nic.in", "labour.gov.in", "epfindia.gov.in", "esic.gov.in", "imd.gov.in",
    # State Industrial & Economic Agencies + Global Official Macro Institutions (18)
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
    # Auto-batch ALL 150 official domains into clean 10-domain site: queries
    for i in range(0, len(GOVT_DOMAINS_TRACKED), 10):
        batch = GOVT_DOMAINS_TRACKED[i:i + 10]
        site_q = "(" + " OR ".join(f"site:{d}" for d in batch) + f") when:{w}"
        url = f"https://news.google.com/rss/search?q={requests.utils.quote(site_q)}&hl=en-IN&gl=IN&ceid=IN:en"
        feeds.append((f"Govt Portals Batch {i // 10 + 1}", url, "Official Portal", 2))

    # Secondary safety net: official policy decisions reported with ministry/regulator attribution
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
            print(f"[{label}] High demand across models — waiting 25s before retry round 2...")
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
    """Merges only duplicate/syndicated stories across outlets; drops nothing by keyword."""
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
    print(f"[Market & Newspapers] {len(raw_items)} raw stories across {len(pubs)} unique sites -> {len(clusters)} unique clusters.")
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
    print(f"[{len(GOVT_DOMAINS_TRACKED)} Govt Portals] {len(raw_items)} raw releases -> {len(clusters)} unique items.")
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
# 4-PASS AI MAP-REDUCE PIPELINE
# ---------------------------------------------------------------------------
def pass1_news_editor(client, market_clusters: list, market_meta: dict, mode: str, now_ist: datetime) -> dict:
    """Pass 1: AI reads ALL deduplicated stories from newspapers, newsletters & 500+ sites."""
    fallback = {
        "major_insights": [
            {
                "title": c["title"], "sentiment": "Mixed", "source_count": c["source_count"],
                "summary": c["snippet"] or "Covered across multiple outlets.", "impacted": c["category"],
            }
            for c in market_clusters[:6]
        ],
        "tailwinds": [],
        "headwinds": [],
        "editorial_digest": "Key stories clustered across Indian newspapers and market sites.",
    }
    if not client or not market_clusters:
        return fallback

    compact_news = "\n".join(
        f"[{c['source_count']}x|{c['category']}] {c['title']} — {c['snippet'][:140]}"
        for c in market_clusters[:220]
    )

    prompt = f"""
You are the Managing Editor of an Indian institutional research desk ({mode.upper()} edition, {now_ist.strftime("%A, %d %B %Y")}).
Below are ALL {len(market_clusters[:220])} unique stories from {market_meta['unique_publishers']} websites, major Indian newspapers (ET, Mint, BS, Hindu, Indian Express, TOI, HT, FE, Moneycontrol), Zerodha newsletters, Finshots, and brokerage notes—with ZERO pre-filtering.

YOUR JOB:
1. Discard all fluff, clickbait, celebrity/non-market news, and recycled noise yourself.
2. Identify the 6 BIGGEST market-moving insights right now (`major_insights`).
3. Identify the 6 strongest **India Tailwinds** (`tailwinds`) and 6 biggest **India Headwinds** (`headwinds`).
4. Write in CRYSTAL-CLEAR, SIMPLE ENGLISH. Zero Wall Street jargon. Concrete numbers, sectors, and facts only.

ALL UNIQUE STORIES (FORMAT: [source_count|category] title — snippet):
{compact_news}

RETURN STRICT JSON ONLY:
{{
  "editorial_digest": "3 crisp sentences summarizing the dominant media/brokerage/newspaper narrative across India right now.",
  "major_insights": [
    {{
      "title": "Simple 5-8 word theme title (synthesized, not raw headline)",
      "sentiment": "Bullish | Bearish | Mixed",
      "source_count": 8,
      "summary": "2 clear, simple sentences explaining what changed and why it matters to investors.",
      "impacted": "Exact Indian sectors or themes affected"
    }}
  ],
  "tailwinds": [
    {{
      "title": "Simple 4-8 word India growth driver",
      "horizon": "Structural | Near-Term",
      "source_count": 7,
      "simple_explanation": "2 plain-English sentences explaining what is lifting India or specific sectors.",
      "winners": "Exact sectors or business types benefiting"
    }}
  ],
  "headwinds": [
    {{
      "title": "Simple 4-8 word India risk / drag",
      "horizon": "Structural | Near-Term",
      "source_count": 6,
      "simple_explanation": "2 plain-English sentences explaining what is hurting growth, margins, or flows.",
      "losers": "Exact sectors or business types hurt"
    }}
  ]
}}
Provide strictly 6 major_insights, 6 tailwinds, and 6 headwinds.
"""
    parsed, model_used = call_gemini_json(client, prompt, "Pass 1 · News Editor")
    if not parsed:
        return fallback
    parsed["model"] = model_used
    return parsed


def pass2_filings_analyst(client, all_filings: list, source_used: str, now_ist: datetime) -> dict:
    """Pass 2: AI reads ALL 1,500-1,800+ raw filings -> Top 15-20 Highly Bullish Actionable Filings."""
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
You are a top Indian stock analyst screening ALL {len(capped)} raw corporate filings from {source_used} (as of {now_ist.strftime("%d %b %Y")}).

YOUR JOB:
1. Ignore all routine compliance filings (trading window closures, lost certificates, postal ballots, routine investor meets, small ESOPs, newspaper clippings) and ignore negative/bearish filings.
2. Select ONLY the TOP 16 to 20 HIGHLY BULLISH, ACTIONABLE filings that create real shareholder value:
   - Large order wins / LOAs / export or government contracts (cite ₹ Cr size if shown)
   - New plant commissioning, commercial production start, or major capacity expansion
   - USFDA / regulatory approvals, patents, strategic JVs, acquisitions, demergers
   - Credit rating upgrades, share buybacks, debt reduction, strong sales/earnings beats
3. Also note in `sector_waves` if multiple filings cluster in specific sectors (e.g., Power/Solar EPC, Defence, Pharma).
4. Write in simple, direct everyday English.

RAW FILINGS (ID|SYMBOL|SUBJECT|DETAIL):
{compact_lines}

RETURN STRICT JSON ONLY:
{{
  "sector_waves": "1-2 simple sentences summarizing which Indian sectors saw the heaviest cluster of bullish order wins, capex, or approvals.",
  "items": [
    {{
      "id": 123,
      "tag": "Order Win | Capex | USFDA | M&A / JV | Earnings | Rating Upgrade | Buyback | Contract",
      "conviction": "Very High | High",
      "headline": "Simple 6-11 word headline stating what the company won or achieved",
      "why_bullish": "1 short, plain-English sentence explaining how this boosts revenue, profit, or growth"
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
        "sector_waves": parsed.get("sector_waves", ""),
        "items": picks,
    }


def pass3_govt_analyst(client, govt_clusters: list, govt_meta: dict, now_ist: datetime) -> dict:
    """Pass 3: AI reads ALL releases from 150 govt & regulator portals -> Top 15 Policy Updates."""
    fallback = {
        "portals_tracked": govt_meta["portals_tracked"],
        "releases_scanned": govt_meta["raw_releases_scanned"],
        "summary": "Official updates tracked across Indian union ministries, RBI, SEBI, and sectoral regulators.",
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
You are summarizing official releases from {govt_meta['portals_tracked']} Government of India & global official portals (PIB, Finance, MoSPI, GST Council, RBI, SEBI, TRAI, IRDAI, CERC, CCI, DGFT, Power, MNRE, Defence, Railways, Aviation, Pharma, IMF, Fed) as of {now_ist.strftime("%d %b %Y")}.

YOUR JOB:
1. Merge overlapping releases into ONE clean point.
2. Ignore ceremonial/political fluff (visits, awards, speeches, tiny co-op bank penalties).
3. Pick ONLY the TOP 15 MOST IMPORTANT policy decisions, regulatory circulars, or macro data prints that impact Indian businesses, inflation, interest rates, or stock market sectors.
4. Explain in super simple, plain English. Tag each Bullish, Bearish, or Neutral.

OFFICIAL RELEASES:
{json.dumps([{'title': c['title'], 'src': c['publishers'][:3], 'cat': c['category'], 'snippet': c['snippet'], 'link': c['link']} for c in govt_clusters[:95]])}

RETURN STRICT JSON ONLY:
{{
  "summary": "2 simple sentences summing up the big policy & official data direction right now.",
  "items": [
    {{
      "ministry": "Short agency name (e.g. RBI, SEBI, Finance Ministry, Cabinet, MoSPI, Power Ministry, Defence, DGFT)",
      "sentiment": "Bullish | Bearish | Neutral",
      "title": "Simple 6-11 word headline of what was announced",
      "simple_summary": "1-2 plain-English sentences explaining what changed and how it helps or hurts sectors.",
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


def load_prev_brief(mode: str) -> dict:
    p = DATA_DIR / "prev_brief.json"
    if p.exists():
        try:
            data = json.loads(p.read_text())
            return data.get(mode, {})
        except Exception:
            pass
    return {}


def save_prev_brief(mode: str, overview: dict, updated_at: str):
    p = DATA_DIR / "prev_brief.json"
    data = {}
    if p.exists():
        try:
            data = json.loads(p.read_text())
        except Exception:
            data = {}
    data[mode] = {
        "updated_at": updated_at,
        "verdict": overview.get("verdict"),
        "bullish_pct": overview.get("bullish_pct"),
        "headline": overview.get("headline"),
        "simple_summary": overview.get("simple_summary"),
        "top_themes": [x.get("title") for x in overview.get("major_insights", [])[:4]],
    }
    p.write_text(json.dumps(data, indent=2))


def pass4_chief_strategist(
    client,
    snapshot: dict,
    p1_news: dict,
    p2_filings: dict,
    p3_govt: dict,
    prev_brief: dict,
    mode: str,
    now_ist: datetime,
) -> dict:
    """Pass 4: Chief Strategist reads ONLY clean Passes 1-3 + hard tape + yesterday's memory."""
    b = snapshot["breadth"]
    n50 = snapshot["levels"].get("nifty50", {})
    bull_pct = min(85, max(15, b["health_score"]))

    fallback = {
        "ai_powered": False, "model": "rule-based",
        "verdict": "Moderately Bullish" if bull_pct >= 58 else "Bearish" if bull_pct <= 42 else "Neutral / Selective",
        "bullish_pct": bull_pct, "bearish_pct": 100 - bull_pct,
        "headline": b["regime"],
        "simple_summary": f"Nifty 50 sits at {n50.get('close', '—')} with {b['pct_50dma']}% of stocks above their 50-day average.",
        "tape_check": f"{b['pct_20dma']}% of stocks are above 20 DMA vs {b['pct_50dma']}% above 50 DMA.",
        "bull_case": [f"{b['pct_50dma']}% of tracked stocks hold above their 50-day trend."],
        "bear_case": ["Global rates and crude volatility remain key risks."],
        "key_levels": f"Support {n50.get('support_20d', '—')} · 50 DMA {n50.get('dma_50', '—')} · Resistance {n50.get('resistance_20d', '—')}",
        "sector_verdicts": [
            {"sector": s["name"], "sentiment": "Bullish" if s["quadrant"] == "Leading" else "Bearish" if s["quadrant"] == "Lagging" else "Neutral", "reason": f"1W {s['chg_1w']:+}%"}
            for s in snapshot["sectors"][:8]
        ],
        "major_insights": p1_news.get("major_insights", []),
        "tailwinds": p1_news.get("tailwinds", []),
        "headwinds": p1_news.get("headwinds", []),
    }
    if not client:
        return fallback

    prompt = f"""
You are Chief Market Strategist writing the final ONE-PAGE {mode.upper()} EXECUTIVE OVERVIEW for `marketscorner by Aastik Agarwal`.
CURRENT DATE: {now_ist.strftime("%A, %d %B %Y, %I:%M %p IST")}.

Your 3 specialist analysts have already screened 100% of newspapers/sites, 1,500+ exchange filings, and 150 government portals. Combine their clean findings with the hard market tape and PREVIOUS RUN MEMORY so the user immediately sees WHAT CHANGED and WHICH SECTORS ARE BEST RIGHT NOW.

WRITING RULES (STRICT):
1. SUPER CLEAR, SIMPLE ENGLISH. Zero Wall Street jargon.
2. Focus on WHAT SHIFTED compared to the previous brief (if provided) instead of repeating stale commentary.
3. Cross-check headlines against actual prices, breadth (20/50/200 DMA), VIX, and FII/DII flows.
4. NEVER invent numbers or call past dates (< {now_ist.strftime("%Y-%m-%d")}) upcoming.

PREVIOUS RUN MEMORY (For Delta Check):
{json.dumps(prev_brief) if prev_brief else "First run — no prior snapshot yet."}

HARD MARKET TAPE:
- Technical Levels: {json.dumps(snapshot['levels'])}
- Breadth ({b['universe']}): {json.dumps(b)}
- FII/DII Flows (₹ Cr): {json.dumps(snapshot['fii_dii'])} | History: {json.dumps(snapshot['history'][-5:])}
- Sector RRG Performance: {json.dumps(snapshot['sectors'])}
- 52W Breakouts & Movers: {json.dumps(snapshot['movers'])}
- Global Macro: {json.dumps(snapshot['macro'])}
- Upcoming Catalysts (>= Today): {json.dumps(snapshot['events'][:6])}

DISTILLED ANALYST INPUTS:
- Pass 1 (News & Newspapers): {json.dumps({'digest': p1_news.get('editorial_digest'), 'insights': p1_news.get('major_insights', [])[:6]})}
- Pass 2 (1,500+ Exchange Filings Wave): {json.dumps({'waves': p2_filings.get('sector_waves'), 'top_picks': [{'sym': x['symbol'], 'tag': x['tag'], 'headline': x['headline']} for x in p2_filings.get('items', [])[:8]]})}
- Pass 3 (150 Govt Portals Summary): {json.dumps({'summary': p3_govt.get('summary'), 'top_policy': [{'min': x['ministry'], 'sent': x['sentiment'], 'title': x['title']} for x in p3_govt.get('items', [])[:6]]})}

RETURN STRICT JSON ONLY:
{{
  "verdict": "Bullish | Moderately Bullish | Neutral / Selective | Moderately Bearish | Bearish",
  "bullish_pct": 62,
  "bearish_pct": 38,
  "headline": "Sharp, plain-English 6-10 word headline capturing the core market verdict",
  "simple_summary": "2 short, easy-to-read sentences synthesizing what changed across markets, policy, and filings today.",
  "tape_check": "1 plain sentence comparing media/policy mood vs what Nifty breadth, VIX, and FII/DII flows actually show.",
  "bull_case": ["4 short, concrete bullish drivers combining tape + filings + policy (max 15 words each)"],
  "bear_case": ["4 short, concrete bearish risks combining macro + tape + policy (max 15 words each)"],
  "key_levels": "Nifty Support, 50 DMA, Resistance, and RSI in one clean line",
  "sector_verdicts": [
    {{
      "sector": "Bank | IT | Pharma | Auto | Metal | Energy | FMCG | Realty | PSU Bank | Infra",
      "sentiment": "Bullish | Neutral | Bearish",
      "reason": "1 simple line fusing price trend, filing momentum, and policy/news tone"
    }}
  ]
}}
Provide strictly 8 sectors in sector_verdicts ranked strongest to weakest. Ensure bullish_pct + bearish_pct == 100.
"""
    parsed, model_used = call_gemini_json(client, prompt, "Pass 4 · Chief Strategist")
    if not parsed:
        return fallback

    parsed["ai_powered"] = True
    parsed["model"] = model_used
    parsed["major_insights"] = p1_news.get("major_insights", [])
    parsed["tailwinds"] = p1_news.get("tailwinds", [])
    parsed["headwinds"] = p1_news.get("headwinds", [])
    return parsed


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

    # Unfiltered concurrent ingestion across newspapers, 500+ sites, 150 govt portals & 1,500+ filings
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

    # 4-Pass AI Map-Reduce Pipeline (with previous-run delta memory)
    prev_brief = load_prev_brief(mode)
    p1_news = pass1_news_editor(client, market_clusters, market_meta, mode, now_ist)
    p2_filings = pass2_filings_analyst(client, raw_filings, filing_exchange, now_ist)
    p3_govt = pass3_govt_analyst(client, govt_clusters, govt_meta, now_ist)
    p4_overview = pass4_chief_strategist(client, snapshot, p1_news, p2_filings, p3_govt, prev_brief, mode, now_ist)

    snapshot["overview"] = p4_overview
    snapshot["bullish_filings"] = p2_filings
    snapshot["govt_radar"] = p3_govt

    save_prev_brief(mode, p4_overview, snapshot["updated_at"])

    target = DATA_DIR / ("weekly_snapshot.json" if is_weekly else "daily_snapshot.json")
    target.write_text(json.dumps(snapshot, indent=2))

    for sibling in ("daily_snapshot.json", "weekly_snapshot.json"):
        p = DATA_DIR / sibling
        if not p.exists():
            p.write_text(json.dumps(snapshot, indent=2))

    print(f"Saved {target} successfully (4-Pass AI Map-Reduce complete).")


if __name__ == "__main__":
    main()
