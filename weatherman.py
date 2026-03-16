#!/usr/bin/env python3
"""Weatherman — Twitter/X intelligence digest for Discord."""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from openai import OpenAI

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
SEEN_IDS_PATH = BASE_DIR / "seen_ids.json"
CONFIG_PATH = BASE_DIR / "config.json"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CATEGORIES = {
    "paid_ads": "\U0001f3af Paid Ads & Creative",
    "ai_llms": "\U0001f916 AI & LLMs",
    "affiliate": "\U0001f4b0 Affiliate & Performance",
    "infra_dev": "\U0001f6e0\ufe0f Infra & Dev",
    "other": "\U0001f4cc Other",
}

DISCORD_MAX_LEN = 2000


def load_config():
    """Load configuration from environment variables, falling back to config.json."""
    cfg = {}
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r") as f:
            cfg = json.load(f)

    return {
        "openai_api_key": os.environ.get("OPENAI_API_KEY", cfg.get("openai_api_key", "")),
        "discord_webhook_url": os.environ.get(
            "DISCORD_WEBHOOK_URL", cfg.get("discord_webhook_url", "")
        ),
        "discord_channel_id": os.environ.get(
            "DISCORD_CHANNEL_ID", cfg.get("discord_channel_id", "1483088365950861456")
        ),
        "max_tweets": int(os.environ.get("MAX_TWEETS", cfg.get("max_tweets", 100))),
    }


# ---------------------------------------------------------------------------
# Seen-ID deduplication
# ---------------------------------------------------------------------------


def load_seen_ids():
    if SEEN_IDS_PATH.exists():
        with open(SEEN_IDS_PATH, "r") as f:
            return set(json.load(f))
    return set()


def save_seen_ids(seen):
    # Keep last 5000 IDs to avoid unbounded growth
    trimmed = sorted(seen)[-5000:]
    with open(SEEN_IDS_PATH, "w") as f:
        json.dump(trimmed, f)


# ---------------------------------------------------------------------------
# Twitter fetching via xurl
# ---------------------------------------------------------------------------


def fetch_timeline(max_tweets):
    """Run `xurl timeline -n <max_tweets>` and return parsed JSON."""
    cmd = ["xurl", "timeline", "-n", str(max_tweets)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        print(f"[ERROR] xurl timeline failed: {result.stderr.strip()}", file=sys.stderr)
        sys.exit(1)

    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        print(f"[ERROR] Failed to parse timeline JSON: {exc}", file=sys.stderr)
        sys.exit(1)


def fetch_following():
    """Run `xurl /2/users/me/following --auth oauth1` and return parsed JSON."""
    cmd = ["xurl", "/2/users/me/following", "--auth", "oauth1"]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        print(f"[WARN] xurl following failed: {result.stderr.strip()}", file=sys.stderr)
        return {}

    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        return {}


# ---------------------------------------------------------------------------
# Tweet parsing helpers
# ---------------------------------------------------------------------------


def extract_tweets(timeline_data):
    """Normalize timeline JSON into a flat list of tweet dicts.

    The xurl timeline response nests data under ``data`` (list of tweets) and
    ``includes.users`` (author lookup).  Each tweet contains ``id``, ``text``,
    ``author_id``, and optionally ``entities.urls``.
    """
    tweets_raw = timeline_data.get("data", [])
    if not tweets_raw:
        return []

    users_list = timeline_data.get("includes", {}).get("users", [])
    users_map = {u["id"]: u.get("username", u.get("name", "unknown")) for u in users_list}

    tweets = []
    for t in tweets_raw:
        urls = []
        for u in t.get("entities", {}).get("urls", []):
            expanded = u.get("expanded_url", u.get("url", ""))
            if expanded and not _is_twitter_url(expanded):
                urls.append(expanded)

        tweets.append({
            "id": t["id"],
            "text": t.get("text", ""),
            "author": users_map.get(t.get("author_id", ""), "unknown"),
            "urls": urls,
        })

    return tweets


def _is_twitter_url(url):
    parsed = urlparse(url)
    return parsed.netloc in ("twitter.com", "x.com", "t.co", "pic.twitter.com")


# ---------------------------------------------------------------------------
# Article fetching
# ---------------------------------------------------------------------------

_http_client = None


def _get_http_client():
    global _http_client
    if _http_client is None:
        _http_client = httpx.Client(
            timeout=10.0,
            follow_redirects=True,
            headers={"User-Agent": "Weatherman/1.0 (Intel Digest Bot)"},
        )
    return _http_client


def fetch_article(url, max_chars=2000):
    """Fetch a URL and return plain-text content (up to max_chars)."""
    try:
        resp = _get_http_client().get(url)
        resp.raise_for_status()
    except (httpx.HTTPError, httpx.TimeoutException) as exc:
        print(f"[WARN] Failed to fetch {url}: {exc}", file=sys.stderr)
        return ""

    content_type = resp.headers.get("content-type", "")
    if "text/html" not in content_type:
        return ""

    soup = BeautifulSoup(resp.text, "lxml")

    # Remove noise
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "iframe"]):
        tag.decompose()

    text = soup.get_text(separator=" ", strip=True)
    return text[:max_chars]


# ---------------------------------------------------------------------------
# OpenAI classification & summarization
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a content classifier and summarizer for a Twitter/X intelligence digest.

For each tweet, classify it into EXACTLY ONE category:
- paid_ads: Meta ads, Facebook ads, ad creative, ROAS, CPM, CTR, ad spend, creative testing, media buying
- ai_llms: AI, LLM, GPT, Claude, Gemini, machine learning, neural networks, model training, OpenAI, Anthropic
- affiliate: affiliate marketing, performance marketing, lead gen, traffic sources, offers, CPA, conversion optimization
- infra_dev: infrastructure, devops, Python, Node.js, Docker, API, database, deployment, coding, SaaS tools
- other: anything that doesn't fit the above categories

Return a JSON array of objects with these fields:
- id: the tweet ID (string)
- category: one of paid_ads, ai_llms, affiliate, infra_dev, other
- summary: a concise 1-sentence summary (max 120 chars) of the tweet's key insight

Skip tweets that are purely personal, memes with no insight, or have no meaningful content — return them with category "skip".

IMPORTANT: Return ONLY valid JSON. No markdown, no code fences, no explanation."""


def classify_and_summarize(tweets, config):
    """Send tweets to OpenAI for classification and summarization."""
    if not tweets:
        return []

    client = OpenAI(api_key=config["openai_api_key"])

    # Build the user prompt with tweet data
    tweet_entries = []
    for t in tweets:
        entry = {
            "id": t["id"],
            "author": t["author"],
            "text": t["text"][:500],
            "article_text": t.get("article_text", "")[:500],
        }
        tweet_entries.append(entry)

    # Batch in groups of 20 to stay within token limits
    all_results = []
    for i in range(0, len(tweet_entries), 20):
        batch = tweet_entries[i : i + 20]
        user_content = json.dumps(batch, ensure_ascii=False)

        for attempt in range(3):
            try:
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                    ],
                    temperature=0.2,
                    max_tokens=4000,
                )
                raw = response.choices[0].message.content.strip()
                # Strip code fences if model adds them
                if raw.startswith("```"):
                    raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
                    if raw.endswith("```"):
                        raw = raw[:-3]
                    raw = raw.strip()

                classified = json.loads(raw)
                all_results.extend(classified)
                break
            except json.JSONDecodeError as exc:
                print(f"[WARN] JSON parse error from OpenAI (attempt {attempt + 1}): {exc}", file=sys.stderr)
                if attempt == 2:
                    print(f"[ERROR] Skipping batch after 3 failed attempts", file=sys.stderr)
            except Exception as exc:
                if "rate_limit" in str(exc).lower() or "429" in str(exc):
                    wait = 2 ** (attempt + 1)
                    print(f"[WARN] Rate limited, waiting {wait}s...", file=sys.stderr)
                    time.sleep(wait)
                else:
                    print(f"[ERROR] OpenAI API error: {exc}", file=sys.stderr)
                    break

    # Merge classification results back with original tweet data
    tweets_by_id = {t["id"]: t for t in tweets}
    enriched = []
    for item in all_results:
        tid = item.get("id", "")
        category = item.get("category", "other")
        if category == "skip":
            continue
        if category not in CATEGORIES:
            category = "other"

        tweet = tweets_by_id.get(tid, {})
        enriched.append({
            "category": category,
            "summary": item.get("summary", tweet.get("text", "")[:120]),
            "author": tweet.get("author", "unknown"),
            "tweet_text": tweet.get("text", ""),
            "url": tweet.get("urls", [""])[0] if tweet.get("urls") else "",
        })

    return enriched


# ---------------------------------------------------------------------------
# Discord formatting
# ---------------------------------------------------------------------------


def format_digest(categorized):
    """Format categorized tweets into a Discord-ready digest string."""
    today = datetime.now(timezone.utc).strftime("%a %b %d")
    header = f"\U0001f324\ufe0f **Daily Intel Digest — {today}**\n"

    grouped = {}
    for item in categorized:
        cat = item["category"]
        grouped.setdefault(cat, []).append(item)

    sections = []
    for cat_key in ["paid_ads", "ai_llms", "affiliate", "infra_dev", "other"]:
        items = grouped.get(cat_key, [])
        if not items:
            continue

        cat_label = CATEGORIES[cat_key]
        lines = [f"\n**{cat_label} ({len(items)})**"]
        for item in items:
            link_part = f" [link]({item['url']})" if item["url"] else ""
            line = f"\u2022 @{item['author']}: {item['summary']}{link_part}"
            lines.append(line)

        sections.append("\n".join(lines))

    if not sections:
        return header + "\nNo new intel today."

    return header + "\n".join(sections)


def split_message(text, max_len=DISCORD_MAX_LEN):
    """Split a message into chunks that fit Discord's 2000-char limit."""
    if len(text) <= max_len:
        return [text]

    chunks = []
    lines = text.split("\n")
    current = ""

    for line in lines:
        # If a single line exceeds max_len, force-split it
        if len(line) > max_len:
            if current:
                chunks.append(current)
                current = ""
            while len(line) > max_len:
                chunks.append(line[:max_len])
                line = line[max_len:]
            if line:
                current = line
            continue

        if len(current) + len(line) + 1 > max_len:
            chunks.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line

    if current:
        chunks.append(current)

    return chunks


# ---------------------------------------------------------------------------
# Discord posting
# ---------------------------------------------------------------------------


def post_to_discord(message, config):
    """POST message to Discord webhook. Splits if over 2000 chars."""
    webhook_url = config["discord_webhook_url"]
    if not webhook_url:
        print("[ERROR] DISCORD_WEBHOOK_URL not configured", file=sys.stderr)
        sys.exit(1)

    chunks = split_message(message)
    client = _get_http_client()

    for i, chunk in enumerate(chunks):
        payload = {"content": chunk}

        for attempt in range(3):
            try:
                resp = client.post(webhook_url, json=payload)
                if resp.status_code == 429:
                    retry_after = resp.json().get("retry_after", 2)
                    print(f"[WARN] Discord rate limited, waiting {retry_after}s...", file=sys.stderr)
                    time.sleep(retry_after)
                    continue
                resp.raise_for_status()
                break
            except (httpx.HTTPError, httpx.TimeoutException) as exc:
                print(f"[WARN] Discord post attempt {attempt + 1} failed: {exc}", file=sys.stderr)
                if attempt < 2:
                    time.sleep(2 ** (attempt + 1))
                else:
                    print("[ERROR] Failed to post to Discord after 3 attempts", file=sys.stderr)
                    sys.exit(1)

        # Small delay between chunks to avoid rate limits
        if i < len(chunks) - 1:
            time.sleep(0.5)

    print(f"[OK] Posted digest to Discord ({len(chunks)} message(s))")


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Weatherman — Twitter/X intel digest")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print digest to stdout instead of posting to Discord",
    )
    args = parser.parse_args()

    config = load_config()

    if not config["openai_api_key"]:
        print("[ERROR] OPENAI_API_KEY not configured", file=sys.stderr)
        sys.exit(1)

    # 1. Fetch timeline
    print("[1/6] Fetching timeline...")
    timeline_data = fetch_timeline(config["max_tweets"])

    # 2. Fetch following list (for context, not critical)
    print("[2/6] Fetching following list...")
    fetch_following()

    # 3. Parse and deduplicate tweets
    print("[3/6] Parsing tweets...")
    tweets = extract_tweets(timeline_data)
    seen_ids = load_seen_ids()
    new_tweets = [t for t in tweets if t["id"] not in seen_ids]

    if not new_tweets:
        print("[INFO] No new tweets since last run.")
        return

    print(f"[INFO] {len(new_tweets)} new tweets (of {len(tweets)} total)")

    # 4. Fetch article content for tweets with URLs
    print("[4/6] Fetching linked articles...")
    for t in new_tweets:
        if t["urls"]:
            t["article_text"] = fetch_article(t["urls"][0])
        else:
            t["article_text"] = ""

    # 5. Classify and summarize
    print("[5/6] Classifying and summarizing via OpenAI...")
    categorized = classify_and_summarize(new_tweets, config)

    if not categorized:
        print("[INFO] No meaningful content to digest.")
        return

    # 6. Format and deliver
    print("[6/6] Formatting digest...")
    digest = format_digest(categorized)

    # Mark all tweets as seen
    seen_ids.update(t["id"] for t in new_tweets)
    save_seen_ids(seen_ids)

    if args.dry_run:
        print("\n" + "=" * 60)
        print(digest)
        print("=" * 60)
        print(f"\n[DRY RUN] Would have posted {len(split_message(digest))} message(s) to Discord")
    else:
        post_to_discord(digest, config)


if __name__ == "__main__":
    main()
