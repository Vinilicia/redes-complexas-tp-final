import json
import re
from urllib.parse import urlparse

try:
    import orjson

    def json_loads(raw):
        return orjson.loads(raw)
except ImportError:
    def json_loads(raw):
        return json.loads(raw)


URL_PATTERN = re.compile(
    r'https?://[^\s<>\"\)\]]+|www\.[a-zA-Z0-9-]+\.[^\s<>\"\)\]]+'
)
TCO_PATTERN = re.compile(r'^https?://t\.co/[A-Za-z0-9]+$')

# Multi-part public suffixes common in Portuguese and international domains
MULTI_TLDS = {
    'com.br', 'org.br', 'gov.br', 'edu.br', 'net.br', 'leg.br', 'jus.br',
    'mil.br', 'art.br', 'blog.br', 'inf.br', 'psi.br', 'tur.br', 'emp.br',
    'co.uk', 'org.uk', 'gov.uk', 'ac.uk', 'com.au', 'org.au', 'gov.au',
    'co.jp', 'com.ar', 'com.pt', 'co.pt', 'com.mx', 'com.co', 'com.es',
}

# Known domain aliases consolidated to their canonical domain
DOMAIN_ALIASES = {
    'youtu.be': 'youtube.com',
    'x.com': 'twitter.com',
    'instagr.am': 'instagram.com',
    'fb.watch': 'facebook.com',
    'bbc.in': 'bbc.com',
    'interc.pt': 'theintercept.com',
}

# Social/UGC platforms excluded from editorial credibility classification
SOCIAL_PLATFORMS = {
    'twitter.com',
    't.me',
    'telegram.me',
    'telegram.org',
    'youtube.com',
    'instagram.com',
    'facebook.com',
    'whatsapp.com',
    'tiktok.com',
}

# URL shorteners and automated link-tracking wrappers
SHORTENERS = {
    't.co', 'bit.ly', 'glo.bo', 'ow.ly', 'tinyurl.com', 'is.gd', 'abre.ai',
    'migre.me', 'lnkd.in', 'buff.ly', 'rb.gy', 'cutt.ly', 'shorturl.at',
    'dlvr.it', 'ift.tt', 'spfc.vc', 'mla.bs', 'amzn.to', 'goo.gl', 'tiny.cc',
}


def get_root_domain(url):
    """Normalize a URL to its registrable root domain (eTLD+1)."""
    if not url:
        return None
    if not url.startswith(('http://', 'https://')):
        url = 'http://' + url
    try:
        host = urlparse(url).netloc.lower().split(':')[0]
    except Exception:
        return None

    if host.startswith('www.'):
        host = host[4:]
    if not host or '.' not in host:
        return None

    for prefix in ('m.', 'mobile.', 'amp.'):
        if host.startswith(prefix) and host.count('.') >= 2:
            host = host[len(prefix):]

    if host in DOMAIN_ALIASES:
        return DOMAIN_ALIASES[host]

    parts = host.split('.')
    if len(parts) >= 3 and '.'.join(parts[-2:]) in MULTI_TLDS:
        root = '.'.join(parts[-3:])
    else:
        root = '.'.join(parts[-2:])
    return DOMAIN_ALIASES.get(root, root)


def extract_urls(text, media_url=None):
    """Extract cleaned HTTP/www URLs from message text and optional media_url."""
    urls = set()
    if text:
        for match in URL_PATTERN.findall(str(text)):
            cleaned = match.rstrip('.,;:!?\'\"')
            if cleaned:
                urls.add(cleaned)

    if media_url:
        media_str = str(media_url).strip()
        # Ignore local media filenames such as '99.jpg' or '228.MOV'
        if media_str.startswith(('http://', 'https://', 'www.')):
            urls.add(media_str.rstrip('.,;:!?\'\"'))

    return urls


def extract_editorial_domains(text, media_url=None, tco_cache=None):
    """Return (all_urls, editorial_domains, social_domains) for a message."""
    all_urls = extract_urls(text, media_url)
    editorial_domains = set()
    social_domains = set()

    for url in all_urls:
        resolved = tco_cache.get(url, url) if tco_cache else url
        dom = get_root_domain(resolved)
        if not dom or dom in SHORTENERS:
            continue
        if dom in SOCIAL_PLATFORMS:
            social_domains.add(dom)
        else:
            editorial_domains.add(dom)

    return all_urls, editorial_domains, social_domains
