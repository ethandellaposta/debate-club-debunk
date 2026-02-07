from __future__ import annotations
import re
from urllib.parse import urlparse

URL_RE = re.compile(r"(https?://[^\s<>\]]+)", re.IGNORECASE)

DEFAULT_PLATFORM_DOMAINS = {
    "twitter.com","x.com","t.co",
    "youtube.com","youtu.be",
    "reddit.com","old.reddit.com","redd.it",
    "discord.com","discord.gg",
    "tiktok.com","instagram.com","facebook.com",
    "substack.com","medium.com",
    "rumble.com",
}

def extract_urls(text: str | None) -> list[str]:
    if not isinstance(text, str) or not text:
        return []
    return [m.group(1).rstrip(").,;!\"'") for m in URL_RE.finditer(text)]

def domain_from_url(url: str) -> str | None:
    try:
        p = urlparse(url)
        host = (p.netloc or "").lower()
        if host.startswith("www."):
            host = host[4:]
        host = host.split(":")[0]
        return host or None
    except Exception:
        return None

def is_platform_domain(domain: str, platform_domains: set[str]) -> bool:
    return domain in platform_domains
