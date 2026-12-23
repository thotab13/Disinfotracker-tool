"""Search adapters (no API keys needed) and the page scraper."""
import hashlib, json, time, warnings
from datetime import datetime
from urllib.parse import parse_qs, unquote, urlparse

import requests
import trafilatura
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from .storage import cache_get, cache_set

def wayback_search(query: str, max_results=15) -> list[dict]:
    ck = f"wb_{hashlib.md5(query.encode()).hexdigest()}"
    if c := cache_get(ck): return c

    results = []
    try:
        # Strategy 1: URL pattern match
        r = requests.get("http://web.archive.org/cdx/search/cdx", params={
            "url": f"*{query.replace(' ','+')}*",
            "matchType": "domain", "output": "json",
            "fl": "timestamp,original,statuscode,mimetype",
            "filter": ["statuscode:200", "mimetype:text/html"],
            "limit": max_results, "from": "20080101", "collapse": "urlkey"
        }, timeout=15)
        rows = r.json() if r.status_code == 200 else []

        # Strategy 2: If few results, try text search via cdx
        if len(rows) <= 2:
            r2 = requests.get("http://web.archive.org/cdx/search/cdx", params={
                "url": "*", "output": "json", "limit": max_results,
                "fl": "timestamp,original", "from": "20080101",
                "filter": f"original:.*{query.split()[0].lower()}.*"
            }, timeout=15)
            try:
                rows2 = r2.json()
                rows = rows + rows2[1:]
            except Exception:
                pass

        for row in rows[1:]:
            if len(row) >= 2:
                ts, orig = row[0], row[1]
                try:
                    dt = datetime.strptime(ts[:8], "%Y%m%d")
                    results.append({
                        "url": f"https://web.archive.org/web/{ts}/{orig}",
                        "original_url": orig,
                        "date": dt.strftime("%Y-%m-%d"),
                        "timestamp": ts,
                        "source": "wayback"
                    })
                except Exception:
                    continue
        results.sort(key=lambda x: x["timestamp"])
        cache_set(ck, results)
    except Exception as e:
        print(f"[Wayback] {e}")
    return results

def ddg_search(query: str) -> list[dict]:
    ck = f"ddg_{hashlib.md5(query.encode()).hexdigest()}"
    if c := cache_get(ck): return c

    results = []
    try:
        r = requests.get("https://api.duckduckgo.com/", params={
            "q": query, "format": "json", "no_redirect": "1",
            "no_html": "1", "skip_disambig": "1"
        }, headers={"User-Agent": "DisInfoTracer-OSS/1.0"}, timeout=10)
        data = r.json()
        for item in data.get("RelatedTopics", [])[:6]:
            if "FirstURL" in item and item.get("FirstURL"):
                results.append({
                    "url": item["FirstURL"], "original_url": item["FirstURL"],
                    "date": "unknown", "timestamp": "00000000000000",
                    "snippet": item.get("Text", ""), "source": "duckduckgo"
                })
        if data.get("AbstractURL"):
            results.append({
                "url": data["AbstractURL"], "original_url": data["AbstractURL"],
                "date": "unknown", "timestamp": "00000000000000",
                "snippet": data.get("Abstract", ""), "source": "duckduckgo"
            })
        cache_set(ck, results)
    except Exception as e:
        print(f"[DDG] {e}")
    return results

def ddg_web_search(query: str, max_results: int = 8) -> list[dict]:
    """DuckDuckGo HTML results parser for generic web links."""
    ck = f"ddgweb_{hashlib.md5((query + str(max_results)).encode()).hexdigest()}"
    if c := cache_get(ck):
        return c

    results = []
    try:
        r = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=12,
        )
        soup = BeautifulSoup(r.text, "html.parser")
        for a in soup.select("a.result__a")[:max_results]:
            href = (a.get("href") or "").strip()
            if not href:
                continue

            # DuckDuckGo wraps outbound links in /l/?uddg=... redirect URLs.
            if "duckduckgo.com/l/?" in href and "uddg=" in href:
                try:
                    qs = parse_qs(urlparse(href).query)
                    href = unquote(qs.get("uddg", [href])[0])
                except Exception:
                    pass

            results.append({
                "url": href,
                "original_url": href,
                "date": "unknown",
                "timestamp": "99999999999999",
                "snippet": a.get_text(" ", strip=True),
                "source": "ddg_web",
            })

        cache_set(ck, results)
    except Exception as e:
        print(f"[DDGWeb] {e}")
    return results

def commoncrawl_search(query: str) -> list[dict]:
    ck = f"cc_{hashlib.md5(query.encode()).hexdigest()}"
    if c := cache_get(ck): return c

    results = []
    indexes = ["CC-MAIN-2023-50", "CC-MAIN-2021-25", "CC-MAIN-2019-09", "CC-MAIN-2017-13"]
    try:
        for index in indexes[:2]:
            r = requests.get(
                f"https://index.commoncrawl.org/{index}-index",
                params={"url": f"*{query.replace(' ','+')}*", "output": "json", "limit": 5},
                timeout=12
            )
            for line in r.text.strip().split("\n"):
                if line.strip():
                    try:
                        item = json.loads(line)
                        if item.get("url"):
                            ts = item.get("timestamp", "20200101000000")
                            try:
                                dt = datetime.strptime(ts[:8], "%Y%m%d")
                                date_str = dt.strftime("%Y-%m-%d")
                            except Exception:
                                date_str = "unknown"
                            results.append({
                                "url": item["url"], "original_url": item["url"],
                                "date": date_str, "timestamp": ts,
                                "source": "commoncrawl"
                            })
                    except Exception:
                        continue
            time.sleep(0.4)
        results.sort(key=lambda x: x["timestamp"])
        cache_set(ck, results)
    except Exception as e:
        print(f"[CommonCrawl] {e}")
    return results

def bing_news_free(query: str) -> list[dict]:
    """Scrape Bing News without API key — HTML scraping."""
    ck = f"bing_{hashlib.md5(query.encode()).hexdigest()}"
    if c := cache_get(ck): return c

    results = []
    try:
        r = requests.get("https://www.bing.com/news/search", params={
            "q": query, "format": "rss"
        }, headers={
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"
        }, timeout=10)
        soup = BeautifulSoup(r.text, "xml")
        for item in soup.find_all("item")[:6]:
            link = item.find("link")
            pubdate = item.find("pubdate")
            if link:
                url = link.text.strip() if link.text else ""
                date = "unknown"
                if pubdate:
                    try:
                        dt = datetime.strptime(pubdate.text[:16], "%a, %d %b %Y")
                        date = dt.strftime("%Y-%m-%d")
                    except Exception:
                        pass
                if url:
                    results.append({
                        "url": url, "original_url": url,
                        "date": date, "timestamp": date.replace("-","") + "000000",
                        "source": "bing_news"
                    })
        cache_set(ck, results)
    except Exception as e:
        print(f"[BingNews] {e}")
    return results

def reddit_search(query: str) -> list[dict]:
    """Search Reddit discussions via web search."""
    ck = f"reddit_{hashlib.md5(query.encode()).hexdigest()}"
    if c := cache_get(ck): return c

    results = []
    try:
        for item in ddg_web_search(f"site:reddit.com {query}", max_results=6):
            item["source"] = "reddit"
            results.append(item)
        cache_set(ck, results)
    except Exception as e:
        print(f"[Reddit] {e}")
    return results

def google_scholar_search(query: str) -> list[dict]:
    """Search Google Scholar for academic and credible sources."""
    ck = f"scholar_{hashlib.md5(query.encode()).hexdigest()}"
    if c := cache_get(ck): return c

    results = []
    try:
        for item in ddg_web_search(f"site:scholar.google.com {query}", max_results=4):
            item["source"] = "google_scholar"
            results.append(item)
        cache_set(ck, results)
    except Exception as e:
        print(f"[Google Scholar] {e}")
    return results

def archive_is_search(query: str) -> list[dict]:
    """Search Archive.is (Archivetoday) for alternative archives."""
    ck = f"archiveo_{hashlib.md5(query.encode()).hexdigest()}"
    if c := cache_get(ck): return c

    results = []
    try:
        for item in ddg_web_search(f"site:archive.is OR site:archive.today {query}", max_results=5):
            item["source"] = "archive_is"
            results.append(item)
        cache_set(ck, results)
    except Exception as e:
        print(f"[Archive.is] {e}")
    return results

def twitter_search(query: str) -> list[dict]:
    """Search Twitter/X discussions via DuckDuckGo."""
    ck = f"twitter_{hashlib.md5(query.encode()).hexdigest()}"
    if c := cache_get(ck): return c

    results = []
    try:
        for item in ddg_web_search(f"site:twitter.com OR site:x.com {query}", max_results=6):
            item["source"] = "twitter"
            results.append(item)
        cache_set(ck, results)
    except Exception as e:
        print(f"[Twitter] {e}")
    return results

def scrape_url(url: str) -> str:
    try:
        html = trafilatura.fetch_url(url)
        if html:
            text = trafilatura.extract(html, include_comments=False, include_tables=False)
            return text or ""
    except Exception:
        pass
    # Fallback: BeautifulSoup
    try:
        warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
        r = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)[:3000]
    except Exception:
        return ""
