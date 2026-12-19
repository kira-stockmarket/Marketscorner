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
    "VEDL.NS", "LTIM.NS", "NAUKRI.NS", "ICICIGI.NS",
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
    ("Google News India Markets", "https://news.google.com/rss/search?q=(Nifty+OR+Sensex+OR+RBI+OR+SEBI+OR+FII)+when:2d&hl=en-IN&gl=IN&ceid=IN:en", "Markets"),
    ("Livemint Markets", "https://www.livemint.com/rss/markets", "Markets"),
    ("Livemint Economy", "https://www.livemint.com/rss/economy", "Macro"),
    ("ET Markets", "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms", "Markets"),
    ("Business Standard", "https://www.business-standard.com/rss/markets-106.rss", "Markets"),
    ("RBI Press Releases", "https://www.rbi.org.in/pressreleases_rss.xml", "Policy"),
    ("SEBI Circulars", "https://www.sebi.gov.in/sebirss.xml", "Policy"),
]

NOISE_REGEX = re.compile(
    r"(penny stock|multibagger|turn \d+|stocks to buy under|prediction|check target|"
    r"upper circuit|should you buy|crorepati|astrology|buy or sell|hot stock|bumper return)",
    re.IGNORECASE,
)


def pct(series: pd.Series, periods: int) -> float:
    s = series.dropna()
    if len(s) <= periods:
        return 0.0
    prev, curr = float(s.iloc[-(periods + 1)]), float(s.iloc[-1])
    return round(((curr - prev) / prev) * 100, 2) if prev else 0.0


def load_breadth_universe():
    if RELAY_URL:
        try:
            r = requests.get(f"{RELAY_URL}?route=nifty500", timeout=15)
            if r.status_code == 200 and "Symbol" in r.text:
                df = pd.read_csv(io.StringIO(r.text))
                syms = [
                    f"{s.strip()}.NS"
                    for s in df["Symbol"].dropna().unique()
                    if "DUMMY" not in str(s)
                ]
                if len(syms) >= 200:
                    return syms[:250], f"Nifty Top {min(len(syms), 250)}"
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
    return macro, sectors, {"nifty": chart_price, "dma50": chart_dma50}


def fetch_breadth(vix_val: float):
    tickers, label = load_breadth_universe()
    close = yf.download(tickers, period="1y", progress=False, auto_adjust=True)["Close"]
    adv = dec = a20 = a50 = a200 = hi52 = lo52 = valid = 0

    for sym in close.columns:
        s = close[sym].dropna()
        if len(s) < 200:
            continue
        valid += 1
        curr, prev = float(s.iloc[-1]), float(s.iloc[-2])
        adv += int(curr >= prev)
        dec += int(curr < prev)
        a20 += int(curr > float(s.rolling(20).mean().iloc[-1]))
        a50 += int(curr > float(s.rolling(50).mean().iloc[-1]))
        a200 += int(curr > float(s.rolling(200).mean().iloc[-1]))
        hi52 += int(curr >= float(s.max()) * 0.95)
        lo52 += int(curr <= float(s.min()) * 1.05)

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

    return {
        "universe": label,
        "valid_stocks": valid,
        "advances": adv,
        "declines": dec,
        "ad_ratio": ad_ratio,
        "pct_20dma": p20,
        "pct_50dma": p50,
        "pct_200dma": p200,
        "near_52w_high": hi52,
        "near_52w_low": lo52,
        "health_score": health_score,
        "regime": regime,
    }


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
    today = datetime.now(IST).date()

    try:
        r = requests.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json", timeout=12)
        if r.status_code == 200 and r.text.strip().startswith("["):
            for item in r.json():
                if item.get("impact") != "High" or item.get("country") not in {"USD", "EUR", "JPY", "CNY"}:
                    continue
                ev_dt = datetime.fromisoformat(item["date"]).astimezone(IST)
                ev_date = ev_dt.date()
                if ev_date < today - timedelta(days=1):
                    continue
                fc = item.get("forecast") or "—"
                pv = item.get("previous") or "—"
                events.append({
                    "date": ev_date.strftime("%Y-%m-%d"),
                    "time_ist": ev_dt.strftime("%I:%M %p IST"),
                    "title": item.get("title", ""),
                    "region": item.get("country", "Global"),
                    "impact": "High",
                    "note": f"Forecast: {fc} · Previous: {pv}",
                    "status": "TODAY" if ev_date == today else "THIS WEEK",
                })
    except Exception as e:
        print(f"Global calendar skipped: {e}")

    india_file = DATA_DIR / "india_events.json"
    if india_file.exists():
        for ev in json.loads(india_file.read_text()):
            ev_date = datetime.strptime(ev["date"], "%Y-%m-%d").date()
            if today - timedelta(days=1) <= ev_date <= today + timedelta(days=25):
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
                items.append({
                    "title": title,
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


def build_ai_brief(snapshot: dict, mode: str) -> dict:
    leading = [s["name"] for s in snapshot["sectors"] if s["quadrant"] == "Leading"][:3]
    lagging = [s["name"] for s in snapshot["sectors"] if s["quadrant"] == "Lagging"][:2]

    fallback_highlights = [
        {
            "tag": n["category"],
            "title": n["title"],
            "why_it_matters": f"Reported by {n['source']} — tap to read full market coverage.",
            "link": n["link"],
        }
        for n in snapshot["news"][:4]
    ]
    fallback = {
        "ai_powered": False,
        "model": "deterministic-fallback",
        "headline": snapshot["breadth"]["regime"],
        "summary": f"Market Health sits at {snapshot['breadth']['health_score']}/100 with {snapshot['breadth']['pct_50dma']}% of {snapshot['breadth']['universe']} stocks holding above their 50 DMA.",
        "bullets": [
            f"Breadth & Structure: {snapshot['breadth']['advances']} advances vs {snapshot['breadth']['declines']} declines; {snapshot['breadth']['pct_200dma']}% remain above 200 DMA.",
            f"Relative Rotation: Leadership in {', '.join(leading) or 'select defensives'}, while {', '.join(lagging) or 'laggards'} trail Nifty 50.",
            f"Catalyst Radar: {len(snapshot['events'])} high-impact domestic and global macro events queued ahead.",
        ],
        "news_highlights": fallback_highlights,
    }

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("GEMINI_API_KEY secret is empty — using deterministic fallback.")
        return fallback

    client = genai.Client(api_key=api_key)
    prompt = f"""
Act as Chief Equity Strategist for an Indian institutional desk writing a crisp {mode.upper()} intelligence brief.
No disclaimers, no filler adjectives, cite exact numbers from the JSON.

Data:
- Breadth: {json.dumps(snapshot['breadth'])}
- Macro: {json.dumps([{k: v for k, v in m.items() if k != 'sparkline'} for m in snapshot['macro']])}
- FII/DII Flows (INR Cr): {json.dumps(snapshot['fii_dii'])}
- Sector Quadrants: {json.dumps(snapshot['sectors'])}
- Upcoming Events: {json.dumps(snapshot['events'][:6])}
- Headlines: {json.dumps([{'title': n['title'], 'source': n['source'], 'link': n['link']} for n in snapshot['news'][:15]])}

Return strict JSON only:
{{
  "headline": "Sharp 7-11 word institutional market takeaway",
  "summary": "2 crisp sentences tying Indian equities, market breadth, FII/DII flows, and global cues together",
  "bullets": [
    "Price vs Breadth & Flows: specific confirmation or divergence",
    "Sectoral Rotation: where relative strength is building vs fading",
    "Risk & Playbook Ahead: key catalyst or macro trigger to watch"
  ],
  "news_highlights": [
    {{
      "tag": "Policy | Macro | Earnings | Markets",
      "title": "Crisp 8-12 word takeaway headline from the top stories",
      "why_it_matters": "1 sharp sentence explaining the direct market or sector impact",
      "link": "exact matching link URL from Headlines above"
    }}
  ]
}}
Pick the 4 highest-impact stories for news_highlights.
"""

    for model_id in ("gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"):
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
            print(f"AI brief & news highlights generated via {model_id}.")
            return parsed
        except Exception as e:
            print(f"Model {model_id} failed: {e}")

    return fallback


def main():
    now_ist = datetime.now(IST)
    forced = os.getenv("RUN_MODE", "").strip().lower()
    is_weekly = forced == "weekly" or (not forced and now_ist.weekday() == 5)
    mode = "weekly" if is_weekly else "daily"

    macro, sectors, charts = fetch_macro_sectors_and_chart()
    vix_item = next((m for m in macro if m["name"] == "INDIA VIX"), {"price": 14.0})
    nifty_item = next((m for m in macro if m["name"] == "NIFTY 50"), {"price": 0.0})

    breadth = fetch_breadth(vix_item["price"])
    fii_dii = fetch_fii_dii()
    events = fetch_events()
    ipos = fetch_ipos()
    news = fetch_news()
    history = update_history(now_ist.strftime("%Y-%m-%d"), nifty_item["price"], breadth, fii_dii)

    snapshot = {
        "updated_at": now_ist.strftime("%d %b %Y · %I:%M %p IST"),
        "mode": mode,
        "macro": macro,
        "sectors": sectors,
        "charts": charts,
        "breadth": breadth,
        "fii_dii": fii_dii,
        "history": history[-30:],
        "events": events,
        "ipos": ipos,
        "news": news,
    }
    snapshot["insights"] = build_ai_brief(snapshot, mode)

    target = DATA_DIR / ("weekly_snapshot.json" if is_weekly else "daily_snapshot.json")
    target.write_text(json.dumps(snapshot, indent=2))

    # Ensure both snapshots exist after the very first run so the UI toggle always works
    for sibling in ("daily_snapshot.json", "weekly_snapshot.json"):
        p = DATA_DIR / sibling
        if not p.exists():
            p.write_text(json.dumps(snapshot, indent=2))

    print(f"Generated {target} successfully.")


if __name__ == "__main__":
    main()
