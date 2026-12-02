import csv
import json
import math
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

from domain_utils import (
    SHORTENERS,
    SOCIAL_PLATFORMS,
    TCO_PATTERN,
    extract_urls,
    get_root_domain,
    json_loads,
)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(_NoRedirectHandler)


def _resolve_single_url(url, max_hops=5, timeout=6):
    """Follow HTTP redirect Location headers without downloading page bodies."""
    current = url
    for _ in range(max_hops):
        try:
            req = urllib.request.Request(
                current, method='HEAD', headers={'User-Agent': 'Mozilla/5.0'}
            )
            resp = _OPENER.open(req, timeout=timeout)
            location = resp.headers.get('Location')
        except urllib.error.HTTPError as err:
            location = err.headers.get('Location')
        except Exception:
            location = None

        if not location:
            break
        if location.startswith('/'):
            parsed = urlparse(current)
            location = f'{parsed.scheme}://{parsed.netloc}{location}'
        current = location

        host = urlparse(current).netloc.lower().split(':')[0]
        if host.startswith('www.'):
            host = host[4:]
        if host not in SHORTENERS:
            break
    return url, current


def resolve_tco_urls(tco_counts, cache_path, min_count=3, max_workers=50):
    """Expand frequent t.co links via HTTP HEAD and persist results to JSON cache."""
    cache = {}
    if cache_path.exists():
        with open(cache_path, 'r', encoding='utf-8') as f:
            cache = json.load(f)

    targets = [
        u for u, count in tco_counts.items()
        if count >= min_count and u not in cache
    ]

    if not targets:
        print(f"All {sum(1 for c in tco_counts.values() if c >= min_count)} frequent t.co URLs already cached.")
        return cache

    print(f"Resolving {len(targets)} uncached t.co URLs (min_count={min_count})...")
    start = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_resolve_single_url, u) for u in targets]
        for idx, fut in enumerate(as_completed(futures), 1):
            orig, resolved = fut.result()
            cache[orig] = resolved
            if idx % 1000 == 0:
                print(f"  Resolved {idx}/{len(targets)} ({time.time() - start:.1f}s)")
                with open(cache_path, 'w', encoding='utf-8') as f:
                    json.dump(cache, f)

    with open(cache_path, 'w', encoding='utf-8') as f:
        json.dump(cache, f)
    print(f"Updated {cache_path} ({len(cache)} total cached URLs) in {time.time() - start:.1f}s.")
    return cache


def build_classification(
    twitter_csv=Path('./dataset_twitter/vacina_full_text.csv'),
    telegram_dir=Path('./dataset_telegram'),
    cache_path=Path('./tco_cache.json'),
    output_path=Path('./domain_classification.json'),
    min_tco_count=3,
    min_tw_mentions=50,
    min_tw_users=30,
    min_tw_urls=3,
    min_log2_odds=0.6,
):
    """
    Analyze domain usage in Twitter (vacina_full_text.csv) and correlate with
    Telegram (info-disorder dataset) to classify domains into reliable vs. unreliable.

    A domain is classified as 'reliable' if it satisfies:
      1. High Twitter volume & breadth:
         - tw_mentions >= min_tw_mentions
         - tw_unique_users >= min_tw_users (guards against single-account spam)
         - tw_unique_urls >= min_tw_urls (guards against single viral link artifacts)
      2. Cross-platform mainstream prevalence:
         - log2_odds_tw_vs_tg >= min_log2_odds (Laplace-smoothed relative share on
           general Twitter is at least 2^min_log2_odds times higher than in the
           Telegram information-disorder corpus).
    """
    tg_files = list(telegram_dir.glob('*.jsonl'))
    if len(tg_files) != 1:
        raise FileNotFoundError(
            f"Expected 1 .jsonl file in {telegram_dir}, found {len(tg_files)}."
        )
    telegram_jsonl = tg_files[0]

    # ------------------------------------------------------------------
    # Pass 1: Scan Twitter CSV to count raw URLs and expand t.co links
    # ------------------------------------------------------------------
    print(f"Step 1: Scanning Twitter dataset ({twitter_csv})...")
    tco_counts = Counter()
    twitter_rows_data = []

    total_tweets = 0
    tweets_with_urls = 0
    with open(twitter_csv, 'r', encoding='utf-8', errors='replace') as f:
        for row in csv.DictReader(f):
            total_tweets += 1
            urls = extract_urls(row.get('full_text') or '')
            if not urls:
                continue
            tweets_with_urls += 1
            is_retweet = row.get('retweet') == 'True'
            uid = row.get('user_id') or ''
            for u in urls:
                if TCO_PATTERN.match(u):
                    tco_counts[u] += 1
            twitter_rows_data.append((uid, is_retweet, urls))

    print(f"  Tweets read: {total_tweets:,} | Tweets with URLs: {tweets_with_urls:,}")
    tco_cache = resolve_tco_urls(tco_counts, cache_path, min_count=min_tco_count)

    # Aggregate normalized Twitter domain metrics
    tw_mentions = Counter()
    tw_original_mentions = Counter()
    tw_users = defaultdict(set)
    tw_urls = defaultdict(set)
    social_tw = Counter()

    for uid, is_retweet, urls in twitter_rows_data:
        seen_ed = set()
        seen_soc = set()
        for u in urls:
            resolved = tco_cache.get(u, u)
            dom = get_root_domain(resolved)
            if not dom or dom in SHORTENERS:
                continue
            if dom in SOCIAL_PLATFORMS:
                if dom not in seen_soc:
                    social_tw[dom] += 1
                    seen_soc.add(dom)
                continue

            tw_urls[dom].add(resolved)
            if dom not in seen_ed:
                tw_mentions[dom] += 1
                if not is_retweet:
                    tw_original_mentions[dom] += 1
                seen_ed.add(dom)
            if uid:
                tw_users[dom].add(uid)

    # Free per-row buffer before scanning Telegram
    twitter_rows_data.clear()

    # ------------------------------------------------------------------
    # Pass 2: Scan Telegram JSONL to measure cross-platform prevalence
    # ------------------------------------------------------------------
    print(f"Step 2: Correlating domain prevalence with Telegram ({telegram_jsonl.name})...")
    tg_mentions = Counter()
    social_tg = Counter()
    total_tg_msgs = 0

    with open(telegram_jsonl, 'r', encoding='utf-8') as f:
        for line in f:
            total_tg_msgs += 1
            msg = json_loads(line)
            text = msg.get('text_content') or msg.get('text') or msg.get('message') or ''
            urls = extract_urls(text, msg.get('media_url'))
            if not urls:
                continue

            seen_ed = set()
            seen_soc = set()
            for u in urls:
                resolved = tco_cache.get(u, u)
                dom = get_root_domain(resolved)
                if not dom or dom in SHORTENERS:
                    continue
                if dom in SOCIAL_PLATFORMS:
                    if dom not in seen_soc:
                        social_tg[dom] += 1
                        seen_soc.add(dom)
                elif dom not in seen_ed:
                    tg_mentions[dom] += 1
                    seen_ed.add(dom)

    # ------------------------------------------------------------------
    # Step 3: Compute Log-Odds & Popularity Score and classify domains
    # ------------------------------------------------------------------
    all_domains = set(tw_mentions) | set(tg_mentions)
    n_tw = sum(tw_mentions.values())
    n_tg = sum(tg_mentions.values())
    vocab_size = len(all_domains)
    alpha = 1.0

    reliable_domains = {}
    unreliable_domains = {}

    for dom in all_domains:
        m_tw = tw_mentions[dom]
        m_tw_orig = tw_original_mentions[dom]
        u_tw = len(tw_users[dom])
        a_tw = len(tw_urls[dom])
        m_tg = tg_mentions[dom]

        p_tw = (m_tw + alpha) / (n_tw + alpha * vocab_size)
        p_tg = (m_tg + alpha) / (n_tg + alpha * vocab_size)
        log2_odds = math.log2(p_tw / p_tg)

        popularity_score = (
            math.log10(1 + m_tw)
            * math.log10(1 + u_tw)
            * math.log10(1 + a_tw)
        )

        entry = {
            'tw_mentions': m_tw,
            'tw_original_mentions': m_tw_orig,
            'tw_unique_users': u_tw,
            'tw_unique_urls': a_tw,
            'tg_mentions': m_tg,
            'tw_relative_share': round(p_tw, 8),
            'tg_relative_share': round(p_tg, 8),
            'log2_odds_tw_vs_tg': round(log2_odds, 4),
            'popularity_score': round(popularity_score, 4),
        }

        is_reliable = (
            m_tw >= min_tw_mentions
            and u_tw >= min_tw_users
            and a_tw >= min_tw_urls
            and log2_odds >= min_log2_odds
        )
        if is_reliable:
            reliable_domains[dom] = entry
        else:
            unreliable_domains[dom] = entry

    reliable_sorted = dict(
        sorted(reliable_domains.items(), key=lambda kv: kv[1]['tw_mentions'], reverse=True)
    )
    unreliable_sorted = dict(
        sorted(unreliable_domains.items(), key=lambda kv: kv[1]['tg_mentions'], reverse=True)
    )

    social_summary = {
        dom: {'tw_mentions': social_tw[dom], 'tg_mentions': social_tg[dom]}
        for dom in sorted(SOCIAL_PLATFORMS)
    }

    payload = {
        'metadata': {
            'method': (
                'Cross-platform popularity and relative prevalence (Twitter general '
                'vaccine discourse vs. Telegram vaccine information-disorder corpus)'
            ),
            'parameters': {
                'min_tco_count': min_tco_count,
                'min_tw_mentions': min_tw_mentions,
                'min_tw_users': min_tw_users,
                'min_tw_urls': min_tw_urls,
                'min_log2_odds': min_log2_odds,
                'laplace_alpha': alpha,
            },
            'dataset_summary': {
                'total_tweets': total_tweets,
                'tweets_with_urls': tweets_with_urls,
                'total_telegram_messages': total_tg_msgs,
                'total_editorial_mentions_twitter': n_tw,
                'total_editorial_mentions_telegram': n_tg,
                'unique_editorial_domains': vocab_size,
                'reliable_domains_count': len(reliable_sorted),
                'unreliable_domains_count': len(unreliable_sorted),
                'telegram_mentions_in_reliable': sum(
                    v['tg_mentions'] for v in reliable_sorted.values()
                ),
                'telegram_mentions_in_unreliable': sum(
                    v['tg_mentions'] for v in unreliable_sorted.values()
                ),
            },
        },
        'reliable_domains': reliable_sorted,
        'unreliable_domains': unreliable_sorted,
        'social_platforms': social_summary,
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(
        f"Saved {output_path}: {len(reliable_sorted)} reliable domains, "
        f"{len(unreliable_sorted)} unreliable domains."
    )
    return payload


if __name__ == '__main__':
    build_classification()
