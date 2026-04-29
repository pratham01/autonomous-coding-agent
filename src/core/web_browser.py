"""
Web Browser - Unified web fetching and scraping interface
Supports: DuckDuckGo (free), SerpAPI, direct HTTP requests
With caching and rate limiting
"""

import requests
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import logging
import re
import time
from html import unescape
from urllib.parse import urlparse, quote_plus
import hashlib

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Search result from web search"""
    title: str
    url: str
    snippet: str
    source: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "source": self.source
        }


@dataclass
class WebPage:
    """Fetched web page content"""
    url: str
    title: str
    content: str
    html: str = ""
    links: List[str] = field(default_factory=list)
    images: List[str] = field(default_factory=list)
    fetch_time: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "url": self.url,
            "title": self.title,
            "content": self.content,
            "links": self.links[:20],  # Limit links
            "images": self.images[:20],
            "fetch_time": self.fetch_time.isoformat()
        }


class WebBrowser:
    """
    Unified web browsing interface with caching.
    Supports DuckDuckGo (free) and direct fetching.
    """

    def __init__(
        self,
        cache_ttl: int = 3600,  # Cache for 1 hour
        timeout: int = 30,
        user_agent: str = None
    ):
        self.cache: Dict[str, tuple[WebPage, datetime]] = {}
        self.cache_ttl = cache_ttl
        self.timeout = timeout

        self.user_agent = user_agent or (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )

        self.headers = {
            "User-Agent": self.user_agent,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
            "Connection": "keep-alive",
        }

        self.rate_limit_delay = 1.0  # Seconds between requests
        self.last_request_time = 0

    def _rate_limit(self):
        """Apply rate limiting"""
        now = time.time()
        elapsed = now - self.last_request_time
        if elapsed < self.rate_limit_delay:
            time.sleep(self.rate_limit_delay - elapsed)
        self.last_request_time = time.time()

    def _get_cache_key(self, url: str) -> str:
        """Generate cache key for URL"""
        return hashlib.md5(url.encode()).hexdigest()

    def _is_cache_valid(self, cached_time: datetime) -> bool:
        """Check if cached content is still valid"""
        return datetime.now() - cached_time < timedelta(seconds=self.cache_ttl)

    def search(self, query: str, num_results: int = 10) -> List[SearchResult]:
        """
        Search the web using DuckDuckGo (free, no API key needed).
        """
        self._rate_limit()

        cache_key = f"search:{query}:{num_results}"
        if cache_key in self.cache:
            cached_page, cached_time = self.cache[cache_key]
            if self._is_cache_valid(cached_time):
                return cached_page.content  # type: ignore

        try:
            # DuckDuckGo HTML search
            url = "https://html.duckduckgo.com/html/"
            data = {"q": query, "b": "", "kl": "us-en"}

            response = requests.post(
                url,
                data=data,
                headers=self.headers,
                timeout=self.timeout
            )

            if response.status_code != 200:
                logger.warning(f"Search failed with status {response.status_code}")
                return []

            # Parse results
            results = self._parse_ddg_html(response.text)

            # Cache results
            self.cache[cache_key] = (WebPage(url=url, title=f"Search: {query}", content=str(results)), datetime.now())

            return [r.to_dict() for r in results[:num_results]]

        except Exception as e:
            logger.error(f"Search error: {e}")
            return []

    def _parse_ddg_html(self, html: str) -> List[SearchResult]:
        """Parse DuckDuckGo HTML search results"""
        results = []

        # Match result blocks
        result_pattern = r'<a rel="nofollow" class="result__a" href="([^"]+)"[^>]*>([^<]+)</a>.*?<a class="result__snippet"[^>]*>([^<]*)'
        snippet_pattern = r'<a class="result__snippet"[^>]*>([^<]*)'

        # Simpler parsing
        for match in re.finditer(r'result__a"[^>]*href="([^"]+)"[^>]*>([^<]+)', html):
            url = match.group(1)
            title = match.group(2)

            # Clean title
            title = unescape(title).strip()

            # Find snippet for this result
            snippet_start = html.find('result__snippet"', match.start())
            snippet_end = html.find('</a>', snippet_start)
            snippet = ""
            if snippet_start > 0 and snippet_end > snippet_start:
                snippet_match = re.search(r'>([^<]+)', html[snippet_start:snippet_end])
                if snippet_match:
                    snippet = unescape(snippet_match.group(1)).strip()

            results.append(SearchResult(
                title=title,
                url=url,
                snippet=snippet[:200] if snippet else "",
                source=urlparse(url).netloc
            ))

        return results

    def fetch(self, url: str, parse_html: bool = True) -> Optional[Dict[str, Any]]:
        """
        Fetch a web page and extract content.
        """
        # Check cache
        cache_key = self._get_cache_key(url)
        if cache_key in self.cache:
            cached_page, cached_time = self.cache[cache_key]
            if self._is_cache_valid(cached_time):
                return cached_page.to_dict()

        self._rate_limit()

        try:
            response = requests.get(url, headers=self.headers, timeout=self.timeout, allow_redirects=True)

            if response.status_code != 200:
                logger.warning(f"Fetch failed: {response.status_code} for {url}")
                return None

            html = response.text

            # Extract title
            title_match = re.search(r'<title>([^<]*)</title>', html, re.IGNORECASE)
            title = unescape(title_match.group(1)) if title_match else url

            # Extract text content
            content = self._extract_text(html)

            # Extract links and images if requested
            links = []
            images = []
            if parse_html:
                links = re.findall(r'href="([^"]+)"', html)
                images = re.findall(r'<img[^>]+src="([^"]+)"', html)

            page = WebPage(
                url=response.url,
                title=title,
                content=content,
                html=html,
                links=links,
                images=images
            )

            # Cache the result
            self.cache[cache_key] = (page, datetime.now())

            return page.to_dict()

        except Exception as e:
            logger.error(f"Fetch error for {url}: {e}")
            return None

    def _extract_text(self, html: str) -> str:
        """Extract readable text from HTML"""
        # Remove script and style elements
        html = re.sub(r'<script[^>]*>.*?</script>', '', html, flags=re.DOTALL | re.IGNORECASE)
        html = re.sub(r'<style[^>]*>.*?</style>', '', html, flags=re.DOTALL | re.IGNORECASE)

        # Remove HTML tags
        text = re.sub(r'<[^>]+>', ' ', html)

        # Decode HTML entities
        text = unescape(text)

        # Clean whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        return text[:10000]  # Limit content length

    def summarize(self, url: str, max_length: int = 500) -> str:
        """
        Fetch and summarize a web page.
        """
        page = self.fetch(url)
        if not page:
            return f"Failed to fetch: {url}"

        content = page.content[:2000]  # Take first 2000 chars for summary

        return f"""# {page.title}

Source: {page.url}

{content[:max_length]}...
"""

    def clear_cache(self):
        """Clear the cache"""
        self.cache.clear()


# Global instance
_browser = None


def get_browser() -> WebBrowser:
    """Get or create the web browser instance"""
    global _browser
    if _browser is None:
        _browser = WebBrowser()
    return _browser