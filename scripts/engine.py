import io
import json
import os
import re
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
    "NIFTY 50": {"sym": "^NSEI", "group": "India"},
    "SENSEX": {"sym": "^BSESN", "group": "India"},
    "NIFTY BANK": {"sym": "^NSEBANK", "group": "India"},
    "INDIA VIX": {"sym": "^INDIAVIX", "group": "Volatility"},
    "S&P 500": {"sym": "^GSPC", "group": "Global"},
    "NASDAQ 100": {"sym": "^NDX", "group": "Global"},
    "US 10Y YIELD": {"sym": "^TNX", "group": "Rates"},
    "BRENT CRUDE": {"sym": "BZ=F", "group": "Commodities"},
    "GOLD": {"sym": "GC=F", "group": "Commodities"},
    "USD / INR": {"sym": "INR=X", "group": "FX"},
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
    "Media": "^CNXMEDIA",
}

NEWS_FEEDS = [
    ("Google News India Markets", "https://news.google.com/rss/search?q=(Nifty+OR+Sensex+OR+RBI+OR+SEBI+OR+FII+OR+India+GDP)+when:2d&hl=en-IN&gl=IN&ceid=IN:en", "Markets"),
    ("Livemint Markets", "https://www.livemint.com/rss/markets", "Markets"),
    ("Livemint Economy", "https://www.livemint.com/rss/economy", "Macro"),
    ("ET Markets", "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms", "Markets"),
    ("Business Standard", "https://www.business-standard.com/rss/markets-106.rss", "Markets"),
    ("RBI Press Releases", "https://www.rbi.org.in/pressreleases_rss.xml", "Policy"),
    ("SEBI Circulars", "https://www.sebi.gov.in/sebirss.xml", "Policy"),
]

NOISE_REGEX = re.compile(
    r"(penny stock|multibagger|turn \d+|stocks to buy under|prediction|check target|"
    r"upper circuit|should you buy|crorepati|astrology|buy or sell|hot stock|bumper return|"
    r"dividend alert|stock split|share price today|live updates)",
    re.IGNORECASE,
)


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
        "dist_20dma_pct": round(((curr - dma20) / dma20) * 100, 2),
        "dist_50dma_pct": round(((curr - dma50) / dma50) * 100, 2),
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
            else:
                print(f"Nifty 500 relay returned HTTP {r.status_code}, len={len(r.text)}")
        except Exception as e:
            print(f"Nifty 500 relay fallback: {e}")
    return FALLBACK_UNIVERSE, f"Nifty Liquid {len(FALLBACK_UNIVERSE)}"


def fetch_macro_sectors_and_chart():
    syms = list({v["sym"] for v in MACRO_TICKERS.values()} | set(SECTOR_TICKERS.values()))
    raw = yf.download(syms, period="1y", progress=False, auto_adjust=True)
    close = raw["Close"]

    macro = []
    for name, meta in MACRO_TICKERS.items():
        sym = meta["sym"]
        if sym not in close.columns or close[sym].dropna().empty:
            continue
        s = close[sym].dropna()
        macro.append({
            "name": name,
            "group": meta["group"],
            "price": round(float(s.iloc[-1]), 2),
            "chg_1d": pct(s, 1),
            "chg_1w": pct(s, 5),
            "chg_1m": pct(s, 21),
            "chg_3m": pct(s, 63),
            "sparkline": [round(float(x), 2) for x in s.tail(20).tolist()],
        })

    nifty_series = close["^NSEI"].dropna()
    bank_series = close["^NSEBANK"].dropna() if "^NSEBANK" in close.columns else pd.Series(dtype=float)

    levels = {
        "nifty50": compute_index_levels(nifty_series),
        "banknifty": compute_index_levels(bank_series),
    }

    nifty_50dma = nifty_series.rolling(50).mean()
    chart_price, chart_dma50 = [], []
    for dt_idx, val in nifty_series.tail(120).items():
        t_str = dt_idx.strftime("%Y-%m-%d")
        chart_price.append({"time": t_str, "value": round(float(val), 2)})
        dma_val = nifty_50dma.loc[dt_idx]
        if pd.notna(dma_val):
            chart_dma50.append({"time": t_str, "value": round(float(dma_val), 2)})

    sectors = []
    for name, sym in SECTOR_TICKERS.items():
        if sym not in close.columns or close[sym].dropna().empty:
            continue
        s = close[sym].dropna()
        aligned = pd.concat([s, nifty_series], axis=1, join="inner").dropna()
        aligned.columns = ["sec", "nifty"]
        if len(aligned) < 25:
            continue
        rs_line = (aligned["sec"] / aligned["nifty"]) * 100
        rs_now = float(rs_line.iloc[-1])
        rs_20d_avg = float(rs_line.tail(20).mean())
        rs_ratio = round((rs_now / rs_20d_avg) * 100, 2) if rs_20d_avg else 100.0
        rs_mom_1m = pct(rs_line, 21)

        if rs_ratio >= 100 and rs_mom_1m >= 0:
            quadrant = "Leading"
        elif rs_ratio < 100 and rs_mom_1m >= 0:
            quadrant = "Improving"
        elif rs_ratio >= 100 and rs_mom_1m < 0:
            quadrant = "Weakening"
        else:
            quadrant = "Lagging"

        sectors.append({
            "name": name,
            "chg_1d": pct(s, 1),
            "chg_1w": pct(s, 5),
            "chg_1m": pct(s, 21),
            "rs_ratio": rs_ratio,
            "rs_mom": rs_mom_1m,
            "quadrant": quadrant,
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
        hi_val, lo_val = float(s.max()), float(s.min())
        adv += int(curr >= prev)
        dec += int(curr < prev)
        a20 += int(curr > float(s.rolling(20).mean().iloc[-1]))
        a50 += int(curr > float(s.rolling(50).mean().iloc[-1]))
        a200 += int(curr > float(s.rolling(200).mean().iloc[-1]))
        hi52 += int(curr >= hi_val * 0.95)
        lo52 += int(curr <= lo_val * 1.05)

        c1d = pct(s, 1)
        c1w = pct(s, 5)
        c1m = pct(s, 21)
        clean = sym.replace(".NS", "")
        movers.append({"stock": clean, "price": round(curr, 1), "chg_1d": c1d, "chg_1w": c1w, "chg_1m": c1m})
        if curr >= hi_val * 0.97 and c1w >= 1.5:
            breakouts.append({"stock": clean, "price": round(curr, 1), "chg_1w": c1w, "chg_1m": c1m})

    valid = max(valid, 1)
    p20 = round(a20 / valid * 100, 1)
    p50 = round(a50 / valid * 100, 1)
    p200 = round(a200 / valid * 100, 1)
    ad_ratio = round(adv / max(dec, 1), 2)

    vix_score = max(0, min(100, (24 - vix_val) * 6.5))
    health_score = int(round(0.30 * p20 + 0.35 * p50 + 0.25 * p200 + 0.10 * vix_score))
    health_score = max(0, min(100, health_score))

    if health_score >= 68:
        regime = "Risk-On · Broad Institutional Participation"
    elif health_score >= 45:
        regime = "Rotational · Selective Stock Picker's Tape"
    else:
        regime = "Defensive · Elevated Distribution Risk"

    breadth = {
        "universe": label,
        "valid_stocks": valid,
        "advances": adv,
        "declines": dec,
        "ad_ratio": ad_ratio,
        "pct_20dma": p20,
        "pct_50dma": p50,
        "pct_200dma": p200,
        "spread_20_50": round(p20 - p50, 1),
        "near_52w_high": hi52,
        "near_52w_low": lo52,
        "health_score": health_score,
        "regime": regime,
    }

    movers.sort(key=lambda x: x["chg_1w"], reverse=True)
    breakouts.sort(key=lambda x: x["chg_1w"], reverse=True)
    movers_out = {
        "top_gainers_1w": movers[:5],
        "top_losers_1w": movers[-5:][::-1],
        "fresh_52w_breakouts": breakouts[:6],
    }
    return breadth, movers_out


def fetch_fii_dii():
    if not RELAY_URL:
        return None
    try:
        r = requests.get(f"{RELAY_URL}?route=fiidii", timeout=15)
        if r.status_code != 200:
            print(f"FII/DII relay HTTP {r.status_code}")
            return None
        rows = r.json()
        out = {}
        for row in rows:
            cat = row.get("category", "").upper()
            key = "fii" if "FII" in cat or "FPI" in cat else "dii" if "DII" in cat else None
            if key:
                out[key] = {
                    "date": row.get("date", ""),
                    "buy": round(float(row.get("buyValue", 0)), 2),
                    "sell": round(float(row.get("sellValue", 0)), 2),
                    "net": round(float(row.get("netValue", 0)), 2),
                }
        return out if out else None
    except Exception as e:
        print(f"FII/DII fetch skipped: {e}")
        return None


def fetch_events():
    events = []
    seen = set()
    today = datetime.now(IST).date()

    # Pull BOTH this week and next week so weekends always show upcoming catalysts
    for cal_url in (
        "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
        "https://nfs.faireconomy.media/ff_calendar_nextweek.json",
    ):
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
                    fc = item.get("forecast") or "—"
                    pv = item.get("previous") or "—"
                    events.append({
                        "date": ev_date.strftime("%Y-%m-%d"),
                        "time_ist": ev_dt.strftime("%I:%M %p IST"),
                        "title": item.get("title", ""),
                        "region": item.get("country", "Global"),
                        "impact": "High",
                        "note": f"Forecast: {fc} · Previous: {pv}",
                        "status": "TODAY" if ev_date == today else ("THIS WEEK" if ev_date <= today + timedelta(days=7) else "NEXT WEEK"),
                    })
        except Exception as e:
            print(f"Global calendar skipped ({cal_url}): {e}")

    india_file = DATA_DIR / "india_events.json"
    if india_file.exists():
        for ev in json.loads(india_file.read_text()):
            ev_date = datetime.strptime(ev["date"], "%Y-%m-%d").date()
            if today <= ev_date <= today + timedelta(days=25):
                ev["status"] = (
                    "TODAY" if ev_date == today
                    else ("THIS WEEK" if ev_date <= today + timedelta(days=7) else "UPCOMING")
                )
                events.append(ev)

    return sorted(events, key=lambda x: x["date"])[:14]


def fetch_ipos():
    url = "https://www.chittorgarh.com/report/ipo-in-india-list-main-board-sme/82/"
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    ipos = []
    try:
        res = requests.get(url, headers=headers, timeout=15)
        soup = BeautifulSoup(res.text, "html.parser")
        table = soup.find("table")
        if table:
            for row in table.find_all("tr")[1:12]:
                cols = [c.get_text(" ", strip=True) for c in row.find_all("td")]
                if len(cols) >= 6:
                    ipos.append({
                        "company": cols[0],
                        "open": cols[1],
                        "close": cols[2],
                        "band": cols[4],
                        "size": cols[5],
                    })
    except Exception as e:
        print(f"IPO fetch skipped: {e}")
    return ipos[:8]


def fetch_news():
    items, seen = [], set()
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "application/rss+xml, application/xml, text/xml, */*",
    }
    for src, url, cat in NEWS_FEEDS:
        try:
            r = requests.get(url, headers=headers, timeout=12)
            if r.status_code != 200:
                print(f"RSS HTTP {r.status_code} ({src})")
                continue
            feed = feedparser.parse(r.content)
            for e in feed.entries[:10]:
                title = re.sub(r"\s+-\s+[^-]+$", "", e.get("title", "").strip())
                if not title or title in seen or NOISE_REGEX.search(title):
                    continue
                seen.add(title)
                raw_desc = BeautifulSoup(e.get("summary", ""), "html.parser").get_text(" ", strip=True)
                snippet = re.sub(r"\s+", " ", raw_desc)[:220]
                items.append({
                    "title": title,
                    "snippet": snippet,
                    "link": e.get("link", "#"),
                    "source": src,
                    "category": cat,
                    "published": e.get("published", "")[:22],
                })
        except Exception as ex:
            print(f"RSS skipped ({src}): {ex}")
    print(f"Fetched {len(items)} filtered news stories.")
    return items[:30]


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


def build_ai_brief(snapshot: dict, mode: str, now_ist: datetime) -> dict:
    n50 = snapshot["levels"].get("nifty50", {})
    b = snapshot["breadth"]
    leading = [s["name"] for s in snapshot["sectors"] if s["quadrant"] == "Leading"][:3]
    lagging = [s["name"] for s in snapshot["sectors"] if s["quadrant"] == "Lagging"][:2]

    fallback = {
        "ai_powered": False,
        "model": "deterministic-fallback",
        "stance": "Selective Rotation" if b["health_score"] >= 45 else "Defensive / Raise Cash",
        "headline": b["regime"],
        "summary": f"Nifty 50 sits at {n50.get('close', '—')} (RSI {n50.get('rsi_14', '—')}) with {b['pct_50dma']}% of {b['universe']} above 50 DMA.",
        "hidden_signal": f"Short-term momentum ({b['pct_20dma']}% > 20 DMA) vs swing trend ({b['pct_50dma']}% > 50 DMA) shows a {b['spread_20_50']:+.1f} pt spread.",
        "playbook": {
            "overweight": [f"{s} (Leading quadrant vs Nifty 50)" for s in leading] or ["Selective large-cap defensives"],
            "avoid": [f"{s} (Lagging relative strength)" for s in lagging] or ["Weak-breadth high-beta names"],
            "key_levels": f"Support {n50.get('support_20d', '—')} · 50 DMA {n50.get('dma_50', '—')} · Resistance {n50.get('resistance_20d', '—')}",
            "biggest_risk": snapshot["events"][0]["title"] if snapshot["events"] else "Global yield / crude volatility",
        },
        "news_highlights": [
            {
                "tag": n["category"],
                "impact": "Watch",
                "title": n["title"],
                "why_it_matters": n.get("snippet") or f"Reported by {n['source']}.",
                "link": n["link"],
            }
            for n in snapshot["news"][:4]
        ],
    }

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("GEMINI_API_KEY secret is empty — using deterministic fallback.")
        return fallback

    client = genai.Client(api_key=api_key)
    prompt = f"""
You are Head of India Equity Strategy at an institutional research desk writing the {mode.upper()} Desk Note.
CURRENT DATE & TIME: {now_ist.strftime("%A, %d %B %Y, %I:%M %p IST")}.

STRICT RULES:
1. NEVER invent numbers, session counts, or multi-day flow totals that are NOT explicitly in the JSON below.
2. NEVER call any event before {now_ist.strftime("%Y-%m-%d")} "upcoming". Only reference events strictly on or after today.
3. NEVER spell out "percent"—always use "%" and "₹" / "Cr" cleanly.
4. DO NOT just repeat the ticker tape ("Nifty closed up X%"). Synthesize WHAT IT MEANS for positioning:
   - Look for divergences (e.g. Above 20 DMA vs Above 50/200 DMA, VIX vs Brent Crude, Nifty vs Bank Nifty, Leading vs Lagging sectors).
   - Name specific breakout stocks or weak sectors from the JSON when relevant.
5. Keep every line razor-sharp, concrete, and directly useful to an active Indian equity investor/trader.

QUANTITATIVE SNAPSHOT:
- Technical Levels (Nifty 50 & Bank Nifty): {json.dumps(snapshot['levels'])}
- Market Breadth ({b['universe']}): {json.dumps(b)}
- Latest FII/DII Flows (INR Cr): {json.dumps(snapshot['fii_dii'])}
- Recent Flow History (exact recorded days only): {json.dumps(snapshot['history'][-5:])}
- Sectoral Relative Strength Quadrants: {json.dumps(snapshot['sectors'])}
- Stock Movers & 52W High Breakouts: {json.dumps(snapshot['movers'])}
- Global Macro & Cross-Assets: {json.dumps([{k: v for k, v in m.items() if k != 'sparkline'} for m in snapshot['macro']])}
- Upcoming High-Impact Events (Strictly >= Today): {json.dumps(snapshot['events'][:6])}
- Filtered News with Context: {json.dumps([{'title': n['title'], 'snippet': n.get('snippet', ''), 'source': n['source'], 'category': n['category'], 'link': n['link']} for n in snapshot['news'][:16]])}

Return STRICT JSON ONLY matching this exact schema:
{{
  "stance": "Buy Dips | Selective Rotation | Neutral / Rangebound | Defensive / Raise Cash",
  "headline": "Sharp 7-11 word institutional verdict naming the core theme",
  "summary": "2 tight executive sentences connecting Nifty technicals, internal breadth, and global cues without parroting raw tape.",
  "hidden_signal": "1 sharp under-the-hood divergence or signal most retail traders are missing right now (cite exact numbers from JSON).",
  "playbook": {{
    "overweight": ["Sector/Theme 1 — concise reason + 1-2 breakout stocks if relevant", "Sector/Theme 2 — concise reason"],
    "avoid": ["Weak sector or crowding risk — concise reason"],
    "key_levels": "Nifty 50 exact Support, 50 DMA, Resistance, and RSI from Technical Levels JSON",
    "biggest_risk": "Specific upcoming event (>= today) or macro variable (Crude/Yield/VIX/INR) that breaks this setup"
  }},
  "news_highlights": [
    {{
      "tag": "Policy | Macro | Corporate | Markets",
      "impact": "Bullish | Bearish | Watch",
      "title": "Crisp 8-12 word takeaway headline",
      "why_it_matters": "1 sharp sentence explaining exact Indian sector/market impact grounded in the snippet",
      "link": "exact matching URL from Filtered News above"
    }}
  ]
}}
Pick the 4 highest-signal stories for news_highlights.
"""

    for model_id in ("gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"):
        try:
            resp = client.models.generate_content(
                model=model_id,
                contents=prompt,
                config={"response_mime_type": "application/json"},
            )
            raw = resp.text.strip()
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
            parsed = json.loads(raw)
            parsed["ai_powered"] = True
            parsed["model"] = model_id
            print(f"AI Desk Note generated successfully via {model_id}.")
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
    vix_item = next((m for m in macro if m["name"] == "INDIA VIX"), {"price": 14.0})
    nifty_item = next((m for m in macro if m["name"] == "NIFTY 50"), {"price": 0.0})

    breadth, movers = fetch_breadth_and_movers(vix_item["price"])
    fii_dii = fetch_fii_dii()
    events = fetch_events()
    ipos = fetch_ipos()
    news = fetch_news()
    history = update_history(now_ist.strftime("%Y-%m-%d"), nifty_item["price"], breadth, fii_dii)

    snapshot = {
        "updated_at": now_ist.strftime("%d %b %Y · %I:%M %p IST"),
        "mode": mode,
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
        "news": news,
    }
    snapshot["insights"] = build_ai_brief(snapshot, mode, now_ist)

    target = DATA_DIR / ("weekly_snapshot.json" if is_weekly else "daily_snapshot.json")
    target.write_text(json.dumps(snapshot, indent=2))

    for sibling in ("daily_snapshot.json", "weekly_snapshot.json"):
        p = DATA_DIR / sibling
        if not p.exists():
            p.write_text(json.dumps(snapshot, indent=2))

    print(f"Generated {target} successfully.")


if __name__ == "__main__":
    main()
