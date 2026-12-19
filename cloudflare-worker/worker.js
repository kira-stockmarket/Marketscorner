export default {
  async fetch(request) {
    const url = new URL(request.url);
    const route = url.searchParams.get("route");

    const TARGETS = {
      fiidii: "https://www.nseindia.com/api/fiidiiTradeReact",
      nifty500: "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
    };
    if (!TARGETS[route]) {
      return new Response(JSON.stringify({ error: "Invalid route" }), { status: 400 });
    }

    const headers = {
      "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
      "Accept": "application/json, text/plain, */*",
      "Accept-Language": "en-US,en;q=0.9",
      "Referer": "https://www.nseindia.com/",
    };

    // Warm cookie from NSE homepage for API calls
    if (route === "fiidii") {
      const home = await fetch("https://www.nseindia.com/", { headers });
      const rawCookie = home.headers.get("set-cookie") || "";
      headers["Cookie"] = rawCookie.split(",").map(c => c.split(";")[0]).join("; ");
    }

    const res = await fetch(TARGETS[route], { headers });
    return new Response(await res.text(), {
      status: res.status,
      headers: {
        "Content-Type": route === "fiidii" ? "application/json" : "text/csv",
        "Access-Control-Allow-Origin": "*",
      },
    });
  },
};
