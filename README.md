# Integuide AI News

The code behind [Integuide AI News](https://news.integuide.com): "A daily email
digest of the most important AI developments from a short-timeline, ASI-pilled
perspective."

Each morning it gathers items from a curated list of sources (feeds, sites,
Hacker News, LessWrong, X, prediction markets and web-search scouts), scores
them, and has an editor model assemble an edition. The maintainer reviews a
preview by email and can reply in plain English with changes before it goes
out. A small web service runs the signup, the archive, an RSS feed, a podcast
of each edition and a read-only MCP server.

This repository is a one-way copy of the code that runs the live site. It is
updated from a private repository after each production deploy, as one commit
per update.

Made by [Integuide](https://integuide.com).

## Run the tests

You need Python 3.12. The suite runs on SQLite with a stubbed model, so it
needs no database, no API keys and no network.

```bash
cd ai_news
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e ../packages/shared
pytest tests -q
cd ..
```

## Run it for real

The app refuses to start without a Postgres `DATABASE_URL` and an
`ANTHROPIC_API_KEY`. Copy `ai_news/.env.example` to `ai_news/.env` and set
them. Mailgun is optional: without it, emails are logged instead of sent.

```bash
cd ai_news
python dev_server.py                       # the web service
python scripts/run_daily.py --dry-run      # the whole pipeline, no email sent
```

`ai_news/deploy/systemd/` has the timers the live site uses. A full run on
the production model mix costs real money; set `AI_DEFAULT_MODEL` to a cheap
model while you experiment.

## Make it your own

The topic lives in a few places: the editorial lens and every prompt in
`ai_news/ai_news/llm/prompts.py`, the sources in `ai_news/ai_news/sources/seed.py`,
and every setting in `ai_news/ai_news/config.py`. Optional parts (prediction
markets, X, the podcast, reader comments) are switched by settings.

## Contributing

Issues are welcome. Pull requests can't be merged here,
because this copy is overwritten on each update; a fix we take is made in the
private repository and arrives with the next update.

## Licence

MIT (see `LICENSE`). The audio edition is ported from Michael
Noetel's MIT-licensed project (`ai_news/ai_news/audio/LICENSE-integuide-audio`).
The fonts are under the SIL Open Font License (`ai_news/server/static/fonts/licenses/`).
