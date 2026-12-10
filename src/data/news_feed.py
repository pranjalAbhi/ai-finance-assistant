
from email.utils import parsedate_to_datetime
from threading import Lock
from time import monotonic
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree

from datetime import timezone


CACHE_TTL_SECONDS = 600

_cache: dict[str, tuple[float, list[dict]]] = {}
_cache_lock = Lock()


REGION_CONFIG = {
    "IN": {"hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
    "US": {"hl": "en-US", "gl": "US", "ceid": "US:en"},
    "UK": {"hl": "en-GB", "gl": "GB", "ceid": "GB:en"},
}


def _parse_published_date(value: str | None) -> str | None:
    if not value:
        return None

    try:
        published = parsedate_to_datetime(value)

        if published.tzinfo is None:
            published = published.replace(tzinfo=timezone.utc)

        return published.isoformat()

    except (TypeError, ValueError, OverflowError):
        return None


def fetch_financial_news(
    query: str,
    region: str = "IN",
    limit: int = 8,
) -> list[dict]:
    """
    Fetch headlines through Google News RSS.

    The feed provides headline-level metadata and links.
    It does not guarantee full article access.
    """

    region = region.upper()

    if region not in REGION_CONFIG:
        region = "IN"

    if not query.strip():
        query = "financial markets economy stocks"

    limit = max(1, min(limit, 20))

    cache_key = f"{region}:{query.lower()}:{limit}"

    with _cache_lock:
        cached = _cache.get(cache_key)

        if cached:
            timestamp, items = cached

            if monotonic() - timestamp < CACHE_TTL_SECONDS:
                return [item.copy() for item in items]

    params = {
        "q": f"{query} when:7d",
        **REGION_CONFIG[region],
    }

    url = (
        "https://news.google.com/rss/search?"
        + urlencode(params)
    )

    request = Request(
        url,
        headers={
            "User-Agent": "AI-Finance-Assistant/0.1"
        },
    )

    with urlopen(request, timeout=15) as response:
        xml_data = response.read()

    root = ElementTree.fromstring(xml_data)

    entries = root.findall("./channel/item")

    results = []
    seen_titles = set()

    for item in entries:

        title = (
            item.findtext("title") or ""
        ).strip()

        link = (
            item.findtext("link") or ""
        ).strip()

        source = (
            item.findtext("source") or ""
        ).strip()

        published_raw = item.findtext("pubDate")

        normalized_title = title.casefold()

        if not title or not link:
            continue

        if normalized_title in seen_titles:
            continue

        seen_titles.add(normalized_title)

        results.append({
            "title": title,
            "publisher": source or "Publisher not specified",
            "url": link,
            "published_at": _parse_published_date(
                published_raw
            ),
            "published_raw": published_raw,
        })

        if len(results) >= limit:
            break

    with _cache_lock:
        _cache[cache_key] = (monotonic(), results)

    return [item.copy() for item in results]
