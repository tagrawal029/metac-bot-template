"""Free, keyless recent-news lookup for the research step.

The Gemini free tier refuses search grounding, so without this the bot would
forecast from the model's memory alone. Public news-search RSS feeds need no
key: Google News first, Bing News as a fallback. Any failure returns an empty
list and the bot carries on without headlines.
"""

import asyncio
import logging
import re
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

import requests

logger = logging.getLogger(__name__)

FEEDS = [
    "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en",
    "https://www.bing.com/news/search?q={query}&format=rss",
]
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; forecasting-research-bot)"}
MAX_QUERY_CHARS = 140
MAX_ITEMS = 20


def build_query(question_text: str) -> str:
    text = re.sub(r"[^\w\s$%.\-]", " ", question_text)
    text = re.sub(r"^\s*(will|what|which|who|when|how many|how much|how)\b", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > MAX_QUERY_CHARS:
        text = text[:MAX_QUERY_CHARS].rsplit(" ", 1)[0]
    return text


def parse_feed(xml_text: str) -> list[dict]:
    items = []
    root = ET.fromstring(xml_text)
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        if not title:
            continue
        published = (item.findtext("pubDate") or "").strip()
        try:
            date = parsedate_to_datetime(published)
            day = date.strftime("%Y-%m-%d")
        except (TypeError, ValueError):
            date, day = None, ""
        source = ""
        for child in item:
            if child.tag.split("}")[-1].lower() == "source":
                source = (child.text or "").strip()
        items.append({"title": title, "day": day, "date": date, "source": source})
    items.sort(key=lambda i: i["date"].timestamp() if i["date"] else 0, reverse=True)
    return items[:MAX_ITEMS]


def _fetch(question_text: str) -> list[dict]:
    query = quote_plus(build_query(question_text))
    for feed in FEEDS:
        try:
            response = requests.get(feed.format(query=query), headers=HEADERS, timeout=15)
            response.raise_for_status()
            items = parse_feed(response.text)
            if items:
                return items
        except Exception as error:  # noqa: BLE001 - research must never crash the bot
            logger.warning(f"News feed failed ({feed.split('/')[2]}): {str(error)[:150]}")
    return []


async def recent_headlines(question_text: str) -> str:
    """Newest-first headlines as text for a prompt, or '' when none were found."""
    items = await asyncio.to_thread(_fetch, question_text)
    if not items:
        return ""
    lines = [
        f"- {i['day'] or 'undated'} | {i['source'] or 'unknown source'} | {i['title']}"
        for i in items
    ]
    return "\n".join(lines)
