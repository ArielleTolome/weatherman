# Weatherman

Twitter/X intelligence digest — fetches your timeline, classifies tweets by topic, and posts a daily summary to Discord.

## Categories

- **Paid Ads & Creative** — Meta ads, ROAS, CPM, creative testing
- **AI & LLMs** — GPT, Claude, ML, model releases
- **Affiliate & Performance** — lead gen, CPA, traffic sources
- **Infra & Dev** — devops, Python, Docker, APIs
- **Other** — everything else

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure

Copy the example config and fill in your keys:

```bash
cp config.example.json config.json
```

Or use environment variables:

```bash
export OPENAI_API_KEY="sk-..."
export DISCORD_WEBHOOK_URL="https://discord.com/api/webhooks/..."
```

### 3. Ensure xurl is configured

Weatherman uses `xurl` to fetch your Twitter/X timeline. Make sure it's installed and authenticated:

```bash
xurl whoami
```

## Usage

### Run once (post to Discord)

```bash
python weatherman.py
```

### Dry run (print to stdout)

```bash
python weatherman.py --dry-run
```

### Cron setup (every day at 8am)

```bash
crontab -e
```

Add:

```
0 8 * * * cd /path/to/weatherman && /usr/bin/python3 weatherman.py >> /var/log/weatherman.log 2>&1
```

## How it works

1. Fetches latest 100 tweets from your home timeline via `xurl`
2. Deduplicates against previously seen tweet IDs (`seen_ids.json`)
3. Extracts URLs from tweets and fetches article content
4. Sends tweets + article text to GPT-4o-mini for classification and summarization
5. Formats a grouped digest with emoji category headers
6. Posts to Discord via webhook (splits into multiple messages if > 2000 chars)

## Files

| File | Purpose |
|------|---------|
| `weatherman.py` | Main script |
| `config.json` | Your configuration (gitignored) |
| `config.example.json` | Config template |
| `seen_ids.json` | Deduplication state (auto-created) |
| `requirements.txt` | Python dependencies |
