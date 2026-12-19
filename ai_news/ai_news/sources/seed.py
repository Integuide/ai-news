"""Seed source list — the structured, *polled* form of sources.md.

Every named source gets the cheapest mechanism that actually works for it,
chosen by live verification (see sources.md per-section "Built" notes):

- ``rss``        — a real RSS/Atom feed exists (free, robust). Where the feed
                   lives off the human page (wp.oecd.ai, rss.arxiv.org) — or we
                   simply want ``/sources`` to show the human page rather than
                   the feed (samaltman, powerlaw) — the feed goes in
                   ``config.feed_url`` and ``url`` stays the reader-facing page.
- ``html``       — no feed, but the blog/publications index is server-side
                   rendered, so the `html` adapter reads posts straight out of
                   the page (Anthropic, several labs/orgs/AISIs).
- ``web_search`` — no feed *and* no scrapeable page (JS-only shell, Cloudflare
                   bot-block, or no single "latest" page at all). Each such row
                   is a scoped daily search; a few cover a small group of
                   related low-volume outlets to cap per-run search count.

Feed/index URLs are best-effort; every adapter degrades gracefully to [] on any
that move, 404, or block us. The X / Twitter accounts live in ``x_seed.py``
(opt-in); Slack remains out of scope (invite-gated, not pollable).
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_news.models import Source, SourceCursor, SourceType

# Editorial groupings for the public /sources page (the `category` key below).
# These FIVE display sections are coarser than sources.md's finer topic sections
# (which stay granular for documentation): national AISIs sit under government &
# policy, benchmarks/leaderboards under research/evals/orgs, papers under forums.
# Display-only metadata — ``ensure_sources_seeded`` ignores them.
CATEGORY_LABS = "Frontier labs & compute"
CATEGORY_ORGS = "Research, evals & safety orgs"
CATEGORY_POLICY = "Government & policy"
CATEGORY_FORUMS = "Forums & discussion"
CATEGORY_SUBSTACKS = "Newsletters, Substacks & media"

# The order the categories appear on the public /sources page. ``rss_groups``
# emits groups in THIS order, regardless of where a row sits in SEED_SOURCES — so
# a source's editorial category, not its physical position, decides its section.
# (Government bodies incl. the national AISIs → policy; think tanks, research,
# eval/benchmark and safety orgs → orgs; papers/preprints → forums; media outlets,
# newsletters, podcasts and individual writers → media.)
CATEGORY_ORDER = [
    CATEGORY_LABS, CATEGORY_ORGS, CATEGORY_POLICY, CATEGORY_FORUMS, CATEGORY_SUBSTACKS,
]

# (key, name, type, url, config, category)
SEED_SOURCES: list[dict] = [
    # Frontier labs & compute — the companies building frontier models plus the
    # compute/datacentre providers behind them. Most expose no RSS, so this block
    # mixes adapters: `rss` where a real feed exists, the `html` adapter for
    # Anthropic's server-rendered (feed-less) blogs, and `web_search` for sites we
    # can't read directly (Microsoft AI, the Chinese labs). Anthropic publishes several distinct blogs — news,
    # research, engineering — covering announcements, safety/alignment research,
    # and infra/product engineering respectively, so we poll each. Its Alignment
    # Science blog (alignment.anthropic.com) was assumed to just link out to
    # /research/<slug> papers — it doesn't: since 2025 it hosts its own posts
    # at /<year>/<slug>/ and /research lists none of them (checked 2026-09-04:
    # the tipped reward-seeker post ran only because the maintainer forwarded
    # it). SSR, no feed (probed /feed, /feed.xml, /rss.xml, /atom.xml,
    # /index.xml through `get_with_retry`) → its own html row; the index is
    # undated, so the first poll surfaces the back-catalog (limit-capped) and
    # the scorer's freshness rules do the rest.
    {"key": "anthropic_news", "name": "Anthropic News", "type": SourceType.HTML,
     "url": "https://www.anthropic.com/news", "category": CATEGORY_LABS, "org": "anthropic",
     "config": {"link_pattern": r"^/news/[\w-]+$"}},
    {"key": "anthropic_research", "name": "Anthropic Research", "type": SourceType.HTML,
     "url": "https://www.anthropic.com/research", "category": CATEGORY_LABS, "org": "anthropic",
     "config": {"link_pattern": r"^/research/(?!team(/|$))[\w-]+$"}},
    # Since mid-October 2026 the /engineering index links its posts at
    # /research/<slug> (the 10-14 edition still ran
    # /engineering/redesigning-source-control; that post is now
    # /research/redesigning-source-control), so the old ^/engineering/ pattern
    # matched nothing and the row read 0 posts from a 200 page, with no log
    # line. The index lists ~22 posts /research doesn't (probed through
    # `get_with_retry` + `parse_index` 2026-11-06: 24 posts, 2 shared). Both
    # prefixes are accepted, so the row survives a move back. Retro 2026-11-06.
    {"key": "anthropic_engineering", "name": "Anthropic Engineering", "type": SourceType.HTML,
     "url": "https://www.anthropic.com/engineering", "category": CATEGORY_LABS, "org": "anthropic",
     "config": {"link_pattern": r"^/(?:engineering|research)/(?!team(/|$))[\w-]+$"}},
    # Post links are relative ("2026/reward-seeker/", a few older ones end in
    # "index.html"); the pattern is tested against the resolved path. Retro
    # 2026-09-04 (tipped 2026-09-01).
    {"key": "anthropic_alignment", "name": "Anthropic Alignment Science", "type": SourceType.HTML,
     "url": "https://alignment.anthropic.com/", "category": CATEGORY_LABS, "org": "anthropic",
     "config": {"link_pattern": r"^/20\d\d/[\w-]+/?(?:index\.html)?$", "limit": 15}},
    # The same site's Reports section (alignment.anthropic.com/reports/),
    # opened when the blog was relaunched as the Alignment Blog in December
    # 2026: disclosures of misaligned behaviour found in Anthropic's own
    # models, the counterpart of OpenAI's misalignment reports. The blog's
    # index links only the section, never a report, so the row above reads
    # none of them, and the first one ("Active concealment of information",
    # 15 December) ran on 12-17 only because the maintainer added it by
    # reply. No feed (/feed.xml and /rss.xml 404 through `get_with_retry`);
    # SSR with relative links ("active-concealment-of-information/") and an
    # <h3> title in each card, which `parse_index` reads (1 report, probed
    # 2026-12-18). The index is undated to the adapter (the date is a plain
    # div), so a first poll brings in whatever it lists. Retro 2026-12-18.
    {"key": "anthropic_alignment_reports", "name": "Anthropic Alignment Reports",
     "type": SourceType.HTML,
     "url": "https://alignment.anthropic.com/reports/", "category": CATEGORY_LABS,
     "org": "anthropic",
     "config": {"link_pattern": r"^/reports/[\w-]+/?(?:index\.html)?$", "limit": 10}},
    # The Safeguards team's own blog (safeguards.anthropic.com): a fifth
    # Anthropic surface, laid out like the Alignment Science blog
    # (/<year>/<slug>/) and listed by none of /news, /research or
    # alignment.anthropic.com (checked 2026-11-13). Tipped 2026-11-12: the
    # automated red-teaming post led the 11-14 edition only because its
    # author's thread was forwarded, and the October post never reached us.
    # No feed (/feed, /rss, /feed.xml, /atom.xml, /index.xml and /rss.xml all
    # 404 through `get_with_retry`); SSR, and `parse_index` reads both posts.
    # The index is undated (the month heading is a plain div), so the first
    # poll surfaces the October post as a candidate with `published: unknown`;
    # the scorer never sees a date, and the assembly prompt's Step 2 rule on
    # old or undated back-catalog items is what judges it. Retro 2026-11-13.
    {"key": "anthropic_safeguards", "name": "Anthropic Safeguards", "type": SourceType.HTML,
     "url": "https://safeguards.anthropic.com/", "category": CATEGORY_LABS, "org": "anthropic",
     "config": {"link_pattern": r"^/20\d\d/[\w-]+/?(?:index\.html)?$", "limit": 10}},
    # The interpretability team's own site (transformer-circuits.pub): a seventh
    # Anthropic surface. Its papers and the monthly "Circuits Updates" are
    # listed by none of the rows above; the team's 3 December 2026 priorities
    # update reached us only as a tip. /feed.xml is a real Atom feed, dated,
    # 58 entries through `get_with_retry` and `rss.parse_feed` on 2026-12-04,
    # the tipped post first (/feed, /rss, /atom.xml and /index.xml answer
    # 403). About one entry a month, so a first poll's three-day lookback
    # brings in at most the newest. An occasional entry is a cross-post that
    # links alignment.anthropic.com: the URL dedup keeps one item, and the
    # second row counts as a corroborating source. Retro 2026-12-04.
    {"key": "transformer_circuits", "name": "Anthropic Interpretability (Transformer Circuits)",
     "type": SourceType.RSS, "url": "https://transformer-circuits.pub/",
     "category": CATEGORY_LABS, "org": "anthropic",
     "config": {"feed_url": "https://transformer-circuits.pub/feed.xml"}},
    # The Anthropic Institute's own pages (anthropic.com/institute/<slug> —
    # the economic-scenarios model, the recursive-self-improvement essay): a
    # fourth publication surface none of the three blogs above list. Tipped
    # 2026-09-10 (ran 09-11 only because it was forwarded). No feed (probed
    # /institute/feed, /institute/rss.xml → 404); SSR, and `parse_index` reads
    # the cards' titles + descriptions off the hub page (checked 2026-09-11).
    # Retro 2026-09-11.
    {"key": "anthropic_institute", "name": "Anthropic Institute", "type": SourceType.HTML,
     "url": "https://www.anthropic.com/institute", "category": CATEGORY_LABS, "org": "anthropic",
     "config": {"link_pattern": r"^/institute/[\w-]+$"}},
    {"key": "openai", "name": "OpenAI", "type": SourceType.RSS,
     "url": "https://openai.com/news/rss.xml", "category": CATEGORY_LABS, "org": "openai"},
    # OpenAI's Alignment Research blog (alignment.openai.com) is a separate
    # site the openai.com feed never carries, and so are its misalignment
    # reports — the incident disclosures behind the 2026-09-27 top story (the
    # DNS escape), and the report the 10-04 review reply had to supply. The
    # blog has a real feed at /rss.xml (/feed, /rss, /feed.xml, /atom.xml,
    # /index.xml all 404); the reports index has none, but it is SSR with
    # titled anchors (12 reports, undated to the adapter — the scorer's
    # freshness rules handle the first poll's back-catalog). Probed through
    # `get_with_retry` 2026-10-09. Retro 2026-10-09.
    {"key": "openai_alignment", "name": "OpenAI Alignment Research Blog", "type": SourceType.RSS,
     "url": "https://alignment.openai.com/rss.xml", "category": CATEGORY_LABS, "org": "openai"},
    # Since some time between 12 November and 8 December 2026 both pages
    # redirect to openai.com/safety-alignment/. The blog's posts now arrive
    # in the `openai` news feed (the 12-10 story did), and the old feed
    # above has had no entry since 11-12. The reports do not: the news feed
    # carries none, and the old row's pattern matched nothing on the new
    # index (0 items from a 200 page, no log line), so the 9 December report
    # never reached us and the 15 December one ran on 12-17 only because the
    # maintainer added it by reply. The new index cannot be polled as `html`
    # either (probed through `get_with_retry` + `parse_index`, 2026-12-18):
    # its server-rendered list had 20 of the 28 reports and not the newest,
    # which sat only in a script's data, and each card's <time> is the date
    # of the incident, not of the report (a report posted on 9 December is
    # dated 16 June), so the cursor would drop every new one. Hence a scout,
    # under the same key and name, so the existing row is re-routed and
    # /sources lists it as before. The scout's results pass the same date
    # filter, so the query asks for the posting date or none (an undated
    # result is kept). Not run live when it was written. Retro 2026-12-18.
    {"key": "openai_misalignment_reports", "name": "OpenAI Misalignment Reports",
     "type": SourceType.WEB_SEARCH,
     "url": "https://openai.com/safety-alignment/misalignment-reports/",
     "category": CATEGORY_LABS, "org": "openai",
     "config": {"query": (
         "new misalignment reports published by OpenAI this week on "
         "openai.com/safety-alignment/misalignment-reports/ (its disclosures "
         "of misaligned behaviour by its own models in training, evaluation "
         "or internal deployment): return each new report's own page on "
         "openai.com, not coverage of it. Date a report by the day OpenAI "
         "posted it, never by the date of the incident it describes (the "
         "index shows the incident's date); leave the date out when the "
         "posting date is not stated"
     )}},
    {"key": "deepmind", "name": "Google DeepMind", "type": SourceType.RSS,
     "url": "https://deepmind.google/blog/rss.xml", "category": CATEGORY_LABS, "org": "google"},
    # DeepMind Institute — DeepMind's AGI-implications essay hub (Legg /
    # Manyika / Hassabis), launched 2026-09-16; the deepmind.google blog feed
    # does not carry its essays. Explicit maintainer ask in the 2026-09-17
    # review reply ("could we add it as a source going forward?"). No feed
    # (probed /feed, /rss, /feed.xml, /atom.xml, /index.xml, /rss.xml,
    # /essays/feed — all 404; /essays itself 404s, the index is the root);
    # SSR with minified UNQUOTED href attributes (the html adapter reads those
    # since this row landed) and <h2 class=title> card headings. Undated
    # index, so the first poll surfaces the launch back-catalog (~11 essays).
    # Retro 2026-09-18.
    {"key": "deepmind_institute", "name": "DeepMind Institute", "type": SourceType.HTML,
     "url": "https://institute.deepmind.com/", "category": CATEGORY_LABS, "org": "google",
     "config": {"link_pattern": r"^/essays/[\w-]+/?$", "limit": 15}},
    {"key": "googleresearch", "name": "Google Research", "type": SourceType.RSS,
     "url": "https://research.google/blog/rss/", "category": CATEGORY_LABS, "org": "google"},
    {"key": "googleai", "name": "Google — The Keyword (AI)", "type": SourceType.RSS,
     "url": "https://blog.google/technology/ai/rss/", "category": CATEGORY_LABS, "org": "google"},
    {"key": "msresearch", "name": "Microsoft Research", "type": SourceType.RSS,
     "url": "https://www.microsoft.com/en-us/research/feed/", "category": CATEGORY_LABS, "org": "microsoft"},
    {"key": "huggingface", "name": "Hugging Face (blog)", "type": SourceType.RSS,
     "url": "https://huggingface.co/blog/feed.xml", "category": CATEGORY_LABS},
    {"key": "nvidia_blog", "name": "NVIDIA Blog", "type": SourceType.RSS,
     "url": "https://blogs.nvidia.com/feed/", "category": CATEGORY_LABS, "org": "nvidia"},
    {"key": "nvidia_developer", "name": "NVIDIA Developer Blog", "type": SourceType.RSS,
     "url": "https://developer.nvidia.com/blog/feed/", "category": CATEGORY_LABS, "org": "nvidia"},
    # Cerebras — frontier-inference hardware (the NVIDIA precedent). No feed
    # (probed /feed, /rss.xml, /blog/feed, /feed.xml 2026-08-21) but the blog
    # index is SSR → html row. High marketing volume; the scorer filters.
    # Tipped 2026-08-19 (CS-4 ran as a 2026-08-20 story).
    {"key": "cerebras", "name": "Cerebras", "type": SourceType.HTML,
     "url": "https://www.cerebras.ai/blog", "category": CATEGORY_LABS,
     "config": {"link_pattern": r"^/blog/[\w.-]+$"}},
    # Generalist — frontier embodied-AI (robotics) lab; announcements are
    # blog-first (the tipped GEN-1.5 X post pointed at /blog/gen-1.5, which ran
    # as the 2026-08-21 top story). No feed (probed 2026-08-21); SSR index →
    # html row. Pattern excludes the section tabs; slugs can carry dots.
    {"key": "generalist", "name": "Generalist AI", "type": SourceType.HTML,
     "url": "https://generalistai.com/blog", "category": CATEGORY_LABS,
     "config": {"link_pattern": r"^/blog/(?!(?:research|ideas|stories|company)"
                                r"(?:/|$))[\w.-]+$"}},
    # Periodic Labs — AI-for-science lab (Liam Fedus / Ekin Dogus Cubuk) running
    # autonomous physical labs; its lab-trained Neon model led the 2026-09-17
    # draft off a tipped X post (the maintainer kept it, reframed around
    # "automated experiments and learning from them"). No feed (probed /feed,
    # /rss.xml 2026-09-18); the Framer news index is SSR with relative
    # ./news/<slug> links and data-framer-name="Title" cards (the html adapter
    # reads that attribute since this row landed). Rare poster — an idle html
    # row costs nothing. Retro 2026-09-18.
    {"key": "periodic", "name": "Periodic Labs", "type": SourceType.HTML,
     "url": "https://periodic.com/news", "category": CATEGORY_LABS,
     "config": {"link_pattern": r"^/news/[\w-]+$"}},
    # Thinking Machines Lab: its own news page, where it announces its
    # open-weights Inkling models and the Tinker fine-tuning service. No row
    # or scout read it: the Inkling 2 Mini Base release (a base model opened
    # for alignment and character research) ran as a story on 2026-12-13 only
    # because the maintainer tipped the launch post. No feed (/feed, /rss.xml,
    # /feed.xml, /atom.xml, /index.xml and /news/rss.xml all 404 through
    # `get_with_retry`); the index is SSR, each card an anchor to
    # /news/<slug>/ holding an <h2 class="post-title"> and a <time datetime>,
    # so `parse_index` reads 20 dated posts, newest first (probed 2026-12-18:
    # four in December, about two to four a month). Dated, so a first poll
    # brings in only what is newer than the lookback. Retro 2026-12-18.
    {"key": "thinkingmachines", "name": "Thinking Machines Lab", "type": SourceType.HTML,
     "url": "https://thinkingmachines.ai/news/", "category": CATEGORY_LABS,
     "config": {"link_pattern": r"^/news/[\w-]+/?$"}},
    {"key": "mistral", "name": "Mistral AI", "type": SourceType.RSS,
     "url": "https://mistral.ai/rss.xml", "category": CATEGORY_LABS},
    # Frontier-lab leaders' personal essays — strategy/safety/policy statements
    # that reveal lab direction and shape policy (the lens treats them as
    # weightier than ordinary opinion). Dario's site is SSR Webflow with posts
    # at /essay/<slug> and /post/<slug> (the www host 301s to the bare domain);
    # Sam Altman's blog exposes a real Atom feed.
    {"key": "darioamodei", "name": "Dario Amodei (essays)", "type": SourceType.HTML,
     "url": "https://darioamodei.com", "category": CATEGORY_LABS,
     "config": {"link_pattern": r"^/(essay|post)/[\w-]+$"}},
    {"key": "samaltman", "name": "Sam Altman (blog)", "type": SourceType.RSS,
     "url": "https://blog.samaltman.com", "category": CATEGORY_LABS,
     "config": {"feed_url": "https://blog.samaltman.com/posts.atom"}},
    # microsoft.ai 403s our httpx client site-wide (curl passes — TLS
    # fingerprinting, the raw-Substack pattern; its /news/ index also 301'd to
    # /blog/), so the old `html` scrape can never fetch it — scoped search.
    {"key": "microsoft_ai", "name": "Microsoft AI", "type": SourceType.WEB_SEARCH,
     "url": "https://microsoft.ai/blog/", "category": CATEGORY_LABS, "org": "microsoft",
     "config": {"query": "Microsoft AI news this week: MAI model releases, Copilot "
                         "announcements, and other microsoft.ai blog posts"}},
    {"key": "amazon_nova", "name": "Amazon (AWS / Nova)", "type": SourceType.RSS,
     "url": "https://aws.amazon.com/blogs/aws/feed/", "category": CATEGORY_LABS},
    {"key": "cohere", "name": "Cohere", "type": SourceType.HTML,
     "url": "https://cohere.com/blog", "category": CATEGORY_LABS,
     "config": {"link_pattern": r"^/blog/[\w-]+$"}},
    # 403s httpx on its TLS handshake since 2026-10-09; the browser-TLS retry
    # in get_with_retry reads it (probed from the prod droplet 2026-10-12).
    {"key": "ai21", "name": "AI21 Labs", "type": SourceType.HTML,
     "url": "https://www.ai21.com/blog/", "category": CATEGORY_LABS,
     "config": {"link_pattern": r"^/blog/[\w-]+/?$"}},
    {"key": "reka", "name": "Reka AI", "type": SourceType.HTML,
     "url": "https://reka.ai/news", "category": CATEGORY_LABS,
     "config": {"link_pattern": r"^/news/[\w-]+$"}},
    # ai.meta.com/blog is a JS-only shell (zero post links in the served HTML),
    # and the Chinese labs publish across HF/GitHub/SPA blogs with no readable
    # index (DeepSeek's docs sidebar carries junk anchor text; Qwen's old
    # GH-pages blog is deprecated; Z.ai is a Vite SPA; ByteDance Seed embeds
    # JSON without per-post URLs; Moonshot's platform blog is SEO content) — so
    # one scoped search covers the rest. Meta and DeepSeek each had a scoped
    # scout of their own until 2026-12-05 (RETIRED_SOURCE_KEYS below).
    # One scout polls all of these in a single search (cost cap — splitting into a
    # web_search row per lab would multiply per-run searches), but the public
    # /sources page lists each lab on its own line via ``display_rows`` — the
    # inverse of the org-collapse above. display_rows is display-only metadata: the
    # one Source still does one grouped search.
    # Xiaomi MiMo joined 2026-09-25: the maintainer had to paste MiMo-V2.6's
    # launch into the 09-22 reply; mimo.xiaomi.com is a JS shell.
    # Tencent Hunyuan joined 2026-10-16: tipped 10-16 (its statement on the
    # Tencent Cloud agent fleet, carded in the 10-17 draft); a major Chinese
    # model maker the query never named. hunyuan.tencent.com is a JS shell,
    # and X is billed per post, so the grouped search covers it.
    {"key": "china_labs", "name": "Chinese AI labs (Qwen · Kimi · Z.ai · Seed)",
     "type": SourceType.WEB_SEARCH,
     "url": "https://qwen.ai", "category": CATEGORY_LABS,
     "display_rows": [
         ("Alibaba Qwen", "https://qwen.ai"),
         ("Moonshot AI (Kimi)", "https://www.moonshot.ai/"),
         ("Zhipu AI (Z.ai)", "https://z.ai/"),
         ("ByteDance Seed", "https://seed.bytedance.com/en/"),
         ("MiniMax", "https://www.minimax.io/"),
         ("Xiaomi MiMo", "https://mimo.xiaomi.com/"),
         ("Tencent Hunyuan", "https://hunyuan.tencent.com/"),
     ],
     "config": {"query": "new open-weight model releases or research from Chinese AI "
                         "labs this week: Alibaba Qwen, Moonshot Kimi, Zhipu Z.ai GLM, "
                         "ByteDance Seed/Doubao, MiniMax, Xiaomi MiMo, Tencent "
                         "Hunyuan, Baichuan, 01.AI",
                # covers ~9 labs in one scout — gets a bigger budget than the
                # single-org rows (see the scoped-search default below the list);
                # kept at 24 when Hunyuan made it 9 (retro 2026-10-16): it sizes
                # only the Claude fallback scout, and one grouped search finds
                # several labs' releases, so it was never one search per lab
                "max_uses": 24}},
    # Research, evals & safety orgs — quantitative-trends, model-evaluation, and
    # technical AI-safety organisations. RSS where a feed exists; the `html`
    # adapter for SSR blogs with no feed (Andon, Harmony); scoped `web_search` for
    # the few with neither a feed nor a scrapeable post index (Gradient, FAR.AI,
    # Arcadia).
    # AI Digest's /rss is gone and Epoch's site has no feed (its raw Substack
    # mirror needs the browser-TLS retry; the site doesn't) — both sites are
    # SSR, so the html adapter reads them directly. AI Digest's
    # articles live at root-level slugs next to its nav pages (same trick as
    # Transluce below); Epoch's Gradient Updates page is its newsletter index.
    {"key": "theaidigest", "name": "AI Digest (AI Village)", "type": SourceType.HTML,
     "url": "https://theaidigest.org", "category": CATEGORY_ORGS,
     "config": {"link_pattern": r"^/(?!(?:about|hiring|contact|village|timeline|"
                                r"subscribe|donate|newsletter|privacy|terms)(?:/|$))"
                                r"[a-z0-9][\w-]*$"}},
    {"key": "epoch", "name": "Epoch AI (Gradient Updates)", "type": SourceType.HTML,
     "url": "https://epoch.ai/gradient-updates", "category": CATEGORY_ORGS,
     "org": "epoch",
     "config": {"link_pattern": r"^/gradient-updates/[\w-]+$"}},
    # Epoch's reports, papers and data insights live outside Gradient Updates
    # (/publications, /data-insights, /latest) — both of the week's Epoch
    # tips were there (the plunging-price-of-thought report, 09-22; the
    # Huawei roadmap report, tipped 09-24; retro 2026-09-25). /latest lists
    # all three kinds; no feed anywhere (probed). Astro index: the anchors
    # carry no text, so titles are slug-derived like the row above.
    {"key": "epoch_latest", "name": "Epoch AI (reports & data insights)",
     "type": SourceType.HTML,
     "url": "https://epoch.ai/latest", "category": CATEGORY_ORGS, "org": "epoch",
     "config": {"link_pattern": r"^/(?:publications|data-insights|latest)/[\w-]+$",
                "limit": 12}},
    {"key": "metr", "name": "METR", "type": SourceType.RSS,
     "url": "https://metr.org/feed.xml", "category": CATEGORY_ORGS},
    # The newsletter's custom-domain Substack feed: the WordPress site
    # (www.semianalysis.com/feed) has served a JS bot challenge to every
    # client since 2026-10-06 (probed through get_with_retry 2026-10-08).
    {"key": "semianalysis", "name": "SemiAnalysis", "type": SourceType.RSS,
     "url": "https://newsletter.semianalysis.com/feed", "category": CATEGORY_ORGS},
    {"key": "lyptus", "name": "Lyptus Research", "type": SourceType.RSS,
     "url": "https://lyptusresearch.org/feed", "category": CATEGORY_ORGS},
    # law-ai.org 403s every non-browser client site-wide (feed and pages alike,
    # any UA), so the RSS row can never fetch — scoped search instead.
    # 2026-12-04: https://law-ai.org/feed/ read from a GitHub runner (200, 10
    # entries, through get_with_retry and through curl) while curl from the
    # prod droplet still got 403, so the wall is now keyed on the droplet's
    # address. Probe from the box as `ainews` before making this an rss row.
    # 2026-12-11 and 2026-12-18: the same from a runner (200, 10 entries); the
    # box not probed.
    {"key": "lawai", "name": "Institute for Law & AI", "type": SourceType.WEB_SEARCH,
     "url": "https://law-ai.org", "category": CATEGORY_ORGS,
     "config": {"query": "Institute for Law & AI (law-ai.org) new research, reports, "
                         "or commentary on AI law, policy, and governance"}},
    {"key": "andonlabs", "name": "Andon Labs", "type": SourceType.HTML,
     "url": "https://andonlabs.com/blog", "category": CATEGORY_ORGS,
     "config": {"link_pattern": r"^/blog/[\w-]+$"}},
    # swarmcha.se — volunteer investigations of rogue agent fleets in the wild
    # (four posts 09-22 → 10-14). Its Tencent-fleet report was the 10-15 top
    # story only because the review reply supplied it, as the related
    # swarmtraces.org investigation was 09-26's. No feed (/feed, /rss,
    # /feed.xml, /atom.xml, /index.xml, /rss.xml all 404); the root index is
    # SSR with titled /posts/<slug> anchors, undated to the adapter. Probed
    # through `get_with_retry` 2026-10-16. Retro 2026-10-16.
    {"key": "swarmchase", "name": "swarmcha.se", "type": SourceType.HTML,
     "url": "https://swarmcha.se/", "category": CATEGORY_ORGS,
     "config": {"link_pattern": r"^/posts/[\w-]+/?$", "limit": 10}},
    # The /blog index links its posts at the ROOT (/taking-down-next-js-servers),
    # never under /blog/ — the old pattern read zero posts off it (check-logs
    # 2026-09-25; a June 2026 copy of the page was JS-rendered with no post
    # links at all, so no /blog/<slug> rows were ever stored to re-host). Posts
    # are 3+-word slugs; the one 3-word nav link is excluded by name. The
    # index is undated and none of its posts was ever stored, so URL dedup
    # catches nothing on the first poll after the pattern change — the limit
    # bounds it to the newest few, not the whole back-catalog (the fri /
    # eleuther precedent; #717 review).
    {"key": "harmony", "name": "Harmony Intelligence", "type": SourceType.HTML,
     "url": "https://harmonyintelligence.com/blog", "category": CATEGORY_ORGS,
     "config": {"link_pattern": r"^/(?!book-a-demo$)\w+(?:-\w+){2,}$", "limit": 5}},
    {"key": "gradientinstitute", "name": "Gradient Institute", "type": SourceType.WEB_SEARCH,
     "url": "https://gradientinstitute.org/research", "category": CATEGORY_ORGS,
     "config": {"query": "Gradient Institute new research, publications, or news on "
                         "AI safety and responsible AI"}},
    {"key": "farai", "name": "FAR.AI", "type": SourceType.WEB_SEARCH,
     "url": "https://far.ai/news", "category": CATEGORY_ORGS,
     "config": {"query": "FAR.AI new research, blog posts, or alignment-workshop "
                         "output on AI safety and red-teaming"}},
    {"key": "arcadiaimpact", "name": "Arcadia Impact", "type": SourceType.WEB_SEARCH,
     "url": "https://www.arcadiaimpact.org", "category": CATEGORY_ORGS,
     "config": {"query": "Arcadia Impact (UK AI safety nonprofit) and its LASR Labs "
                         "new AI-safety evaluations, research, or programmes"}},
    # Guidelight — frontier-lab AI-control assessments (graded the labs'
    # safeguards in its August 2026 debut, which ran as a 2026-08-20 story;
    # tipped 2026-08-19). Brand-new org with one post so far — added on the
    # strength of the remit fit (its entire output is lens-central) and the
    # near-zero cost of a quiet html poll. No feed (probed 2026-08-21); SSR
    # blog index → html row.
    {"key": "guidelight", "name": "Guidelight", "type": SourceType.HTML,
     "url": "https://guidelight.ai/blog", "category": CATEGORY_ORGS,
     "config": {"link_pattern": r"^/blog/[\w.-]+$"}},
    # Safety, evals & interpretability labs (sources.md § same name).
    {"key": "apollo", "name": "Apollo Research", "type": SourceType.HTML,
     "url": "https://www.apolloresearch.ai/blog", "category": CATEGORY_ORGS,
     "config": {"link_pattern": r"^/blog/[\w-]+/?$"}},
    {"key": "redwood", "name": "Redwood Research", "type": SourceType.RSS,
     "url": "https://blog.redwoodresearch.org/feed", "category": CATEGORY_ORGS},
    # New human-AI-complementarity alignment org (announced Aug 2026 on
    # LessWrong). Explicit maintainer ask in the 2026-08-26 review reply ("We
    # should add them to sources if we can anyway!") after dropping the
    # announcement story for crowding. Jekyll site, real Atom feed at
    # /feed.xml (probed 2026-08-29); low volume until they publish results.
    {"key": "sampura", "name": "Sampura Research", "type": SourceType.RSS,
     "url": "https://sampura.org", "category": CATEGORY_ORGS,
     "config": {"feed_url": "https://sampura.org/feed.xml"}},
    # The blog's Hugo redesign dropped its RSS: /index.xml 404s from the
    # 2026-09-24 run on (no other feed path; check-logs 2026-09-25), but the
    # index is SSR. Same host and the same /<slug>/ post URLs the feed linked
    # (checked against a May 2026 copy of it), so ingest's URL dedup holds and
    # the switch re-ingests nothing. The index is undated (a plain <p> date,
    # no <time>) and its newest cards title only via "Read post →" buttons.
    # Hugo's own list pages share the /<slug>/ shape — excluded by name. Rare
    # poster — the limit bounds a first poll to the newest few (retro 2026-09-25).
    {"key": "eleuther", "name": "EleutherAI", "type": SourceType.HTML,
     "url": "https://blog.eleuther.ai/", "category": CATEGORY_ORGS,
     "config": {"link_pattern": r"^/(?!(?:tags|categories|series|authors|about|"
                                r"posts|search|page|archives?)/$)[\w-]+/$",
                "limit": 6}},
    # Goodfire moved to goodfire.com (goodfire.ai 301s there). The /blog index
    # is company news; the RESEARCH posts live under /research and have a real
    # RSS feed the blog scrape never saw — the reward-hacking activation-monitor
    # paper had to be added by the 2026-09-18 review reply ("Followed the link
    # from another item"). Retro 2026-09-18: the blog row keeps its key (the
    # seeder reconciles the URL) and the research feed is its own row; both
    # carry ``org`` so /sources lists Goodfire once.
    # A HOST MOVE IS NOT FREE: nothing downstream knows two hosts are one
    # site — ingest dedups on the exact stored URL, ``coverage_key`` keeps the
    # host, and ``filter_since`` keeps every undated item (this index carries
    # no <time>), so the whole /blog index would come back as NEW under the
    # new host, sent posts included. Migration 0031 rewrites the stored
    # goodfire.ai URLs to goodfire.com at deploy; do the same for any future
    # re-host (a data migration, in the retro PR that moves the row).
    {"key": "goodfire", "name": "Goodfire", "type": SourceType.HTML,
     "url": "https://www.goodfire.com/blog", "category": CATEGORY_ORGS, "org": "goodfire",
     "config": {"link_pattern": r"^/blog/[\w-]+$"}},
    # Retro 2026-10-23: /research/rss.xml 404s from the 10-23 edition's run (every
    # usual feed path does too). The /research index is SSR with titled
    # `/research/<slug>` anchors, newest first and undated: a post the feed
    # already brought in dedups on its URL where the feed linked the same path,
    # and `limit` bounds the first poll's back-catalog either way.
    {"key": "goodfire_research", "name": "Goodfire Research", "type": SourceType.HTML,
     "url": "https://www.goodfire.com/research", "category": CATEGORY_ORGS, "org": "goodfire",
     "config": {"link_pattern": r"^/research/[\w-]+$", "limit": 10}},
    {"key": "timaeus", "name": "Timaeus", "type": SourceType.HTML,
     "url": "https://timaeus.co/research", "category": CATEGORY_ORGS,
     "config": {"link_pattern": r"^/research/[\w-]+$"}},
    # Sequent — Geoffrey Irving's alignment institute (launched 10 Jun 2026 out
    # of the UK AISI Alignment Team + Timaeus). No blog or feed yet (checked
    # 2026-06-11: /blog, /news, /rss.xml, /sitemap.xml all 404) — the site is a
    # bare SSR Astro landing page whose content links live at root-level slugs
    # (/launch), so poll the homepage Transluce-style (pattern excludes the known
    # nav slugs) until a real blog index appears; revisit the url then.
    {"key": "sequent", "name": "Sequent", "type": SourceType.HTML,
     "url": "https://www.sequent.org/", "category": CATEGORY_ORGS,
     "config": {"link_pattern": r"^/(?!(?:blog|news|research|publications|"
                                r"people|join|index|home|careers|about|team|"
                                r"contact|jobs|privacy|terms|press|donate)"
                                r"(?:/|$))[a-z0-9][\w-]*$"}},
    {"key": "palisade", "name": "Palisade Research", "type": SourceType.RSS,
     "url": "https://palisaderesearch.org/feed.xml", "category": CATEGORY_ORGS},
    # intelligence.org's Cloudflare 403s curl but passes our httpx client
    # (verified 2026-07-31) — the WordPress feed works through the RSS adapter.
    {"key": "miri", "name": "MIRI (Machine Intelligence Research Institute)",
     "type": SourceType.RSS, "url": "https://intelligence.org/blog/",
     "category": CATEGORY_ORGS,
     "config": {"feed_url": "https://intelligence.org/feed/"}},
    # Transluce's posts live at root-level slugs alongside its nav pages (its
    # investigation notes at /investigations/blog/<slug>), so the pattern
    # excludes the known non-post slugs; a stray nav page costs one
    # low-scored item once (URL-deduped forever after). The post index has
    # moved twice: /research 404'd after the ~2026-07-30 redesign and /news
    # took over; by 2026-12-04 /news is a press page (other outlets' coverage,
    # where this pattern matched only nav pages) and /research lists the posts
    # again, newest first, with the investigations notes at
    # /investigations/blog/<slug>. The row read 0 posts for a window in which
    # Transluce published five, with no log line (selection audit 2026-12-04,
    # probed through `get_with_retry` + `parse_index`: 32 posts). The index is
    # undated, so the limit keeps the first poll to the newest few (the fri /
    # eleuther precedent), and the nav slugs are excluded so they don't use it up.
    {"key": "transluce", "name": "Transluce", "type": SourceType.HTML,
     "url": "https://transluce.org/research", "category": CATEGORY_ORGS,
     "config": {"link_pattern": r"^/(?:investigations/blog/)?"
                                r"(?!(?:about|team|careers|contact|join|donate|"
                                r"privacy|terms|research|docent|news|blog|index|"
                                r"home|tools|mission|values|press|jobs|api|"
                                r"pricing|investigations|governance|"
                                r"independence-and-transparency-policy|"
                                r"responsible-disclosure-policy)(?:/|$))"
                                r"[a-z0-9][\w-]*$",
                "limit": 6}},
    # National AI safety/security institutes — government bodies, so they display
    # under "Government & policy" on /sources (category=CATEGORY_POLICY). Mostly
    # feedless: `html` scrape of the SSR publications page where one exists, RSS
    # where the institute (or its gov host) exposes one, scoped `web_search` for
    # the bodies with no standalone/scrapeable site.
    # UK AISI publishes across two sections: /research (papers) and /blog
    # (evaluation write-ups like the frontier-model-cheating post the
    # maintainer had to hand-add on 2026-07-22 — 2026-07-24 retro). Both are
    # SSR; one row each, collapsed to one /sources entry via the org tag.
    {"key": "aisi_uk", "name": "UK AI Security Institute", "type": SourceType.HTML,
     "url": "https://www.aisi.gov.uk/research", "category": CATEGORY_POLICY,
     "org": "aisi_uk",
     "config": {"link_pattern": r"^/research/[\w-]+$"}},
    {"key": "aisi_uk_blog", "name": "UK AI Security Institute (blog)",
     "type": SourceType.HTML,
     "url": "https://www.aisi.gov.uk/blog", "category": CATEGORY_POLICY,
     "org": "aisi_uk",
     # limit 5: a fresh SourceCursor means the FIRST ingest has since=None and
     # would sweep the whole back-catalogue in as fetched-today candidates.
     # Five per run is ample for a blog's actual publishing cadence.
     "config": {"link_pattern": r"^/blog/[\w-]+$", "limit": 5}},
    # NIST renamed CAISI to CAISSI (Center for Advancing Innovation and Standards
    # for Super Intelligence) and moved the blog to /blogs/caissi-research-blog;
    # the old page redirects, but the old rss.xml 404s (every run since
    # 2026-09-30 — check-logs 2026-10-02). The key stays: it's the row's identity.
    {"key": "aisi_us_caisi", "name": "US CAISSI (NIST)", "type": SourceType.RSS,
     "url": "https://www.nist.gov/blogs/caissi-research-blog/rss.xml", "category": CATEGORY_POLICY},
    {"key": "aisi_japan", "name": "Japan AISI", "type": SourceType.HTML,
     "url": "https://aisi.go.jp/output/output_information/", "category": CATEGORY_POLICY,
     "config": {"link_pattern": r"^/output/output_information/[\w-]+/?$"}},
    {"key": "aisi_singapore", "name": "Singapore AISI", "type": SourceType.HTML,
     "url": "https://sgaisi.sg/resources/", "category": CATEGORY_POLICY,
     "config": {"link_pattern": r"^/resources/[\w-]+/?$"}},
    # The EU AI Office has no office-filtered feed, but its host site's RSS is
    # real — feed in config, the AI Office page stays the reader-facing url.
    # From the 10-22 edition's run to 10-26 CloudFront 403'd the whole
    # digital-strategy.ec.europa.eu site to datacenter egress (droplet and
    # GitHub runners, browser-TLS retry included), and retro 2026-10-23 made
    # this row a scoped web_search scout. It reads again (check-logs
    # 2026-10-30: 200 + 10 parsed items through get_with_retry from a GitHub
    # runner), so the cheaper, fuller feed is back. If it walls again, the
    # scout spec was {"query": "news, guidelines, or decisions from the
    # European Commission's EU AI Office (AI Act general-purpose AI rules,
    # codes of practice, enforcement)"}.
    {"key": "aisi_eu", "name": "EU AI Office", "type": SourceType.RSS,
     "url": "https://digital-strategy.ec.europa.eu/en/policies/ai-office",
     "category": CATEGORY_POLICY,
     "config": {"feed_url": "https://digital-strategy.ec.europa.eu/en/rss.xml"}},
    # Canada has only a static department page, Korea's institute sits inside ETRI
    # (its own site is unreachable from non-KR egress), and France's INESIA has no
    # standalone site — none has a readable feed/page, so each is its OWN scoped
    # web_search scout (polled independently, one line each on /sources) rather
    # than the old single grouped search. ``url`` is the reader-facing reference.
    {"key": "aisi_canada", "name": "Canadian AI Safety Institute (CAISI)",
     "type": SourceType.WEB_SEARCH,
     "url": "https://ised-isde.canada.ca/site/ised/en/canadian-artificial-intelligence-safety-institute",
     "category": CATEGORY_POLICY,
     "config": {"query": "news, research, or announcements from the Canadian AI "
                         "Safety Institute (CAISI)"}},
    {"key": "aisi_korea", "name": "Korea AI Safety Institute (K-AISI)",
     "type": SourceType.WEB_SEARCH,
     "url": "https://www.etri.re.kr/eng/main/main.etri",
     "category": CATEGORY_POLICY,
     "config": {"query": "news, research, or announcements from South Korea's AI "
                         "Safety Institute (K-AISI), the AI-safety body housed within ETRI"}},
    {"key": "aisi_france", "name": "France INESIA",
     "type": SourceType.WEB_SEARCH,
     "url": "https://www.economie.gouv.fr/actualites/la-france-se-dote-dun-institut-national-pour-levaluation-et-la-securite-de-lintelligence",
     "category": CATEGORY_POLICY,
     "config": {"query": "news, research, or announcements from France's INESIA "
                         "(Institut national pour l'évaluation et la sécurité de "
                         "l'intelligence artificielle)"}},
    # Government, policy & governance sources. Only official government / inter-
    # governmental bodies stay in "Government & policy" (category=CATEGORY_POLICY);
    # the think tanks & research institutes here (CSET, CNAS, CAIS, GovAI, IAPS,
    # FLI, Concordia, DigiChina, MERICS, RAND) display under "Research, evals &
    # safety orgs", and the media outlets (Lawfare, Tech Policy Press, AI Policy
    # Bulletin, ChinaTalk, The Information/Axios) under "Newsletters, Substacks &
    # media" — each set per-row below. Gov feeds verified live: the Federal Register
    # and gov.uk expose real query feeds; NIST's AI-topic listing and the White
    # House/BIS/CNAS/CAIS/GovAI pages are SSR-scrapeable.
    {"key": "ostp", "name": "White House OSTP", "type": SourceType.HTML,
     "url": "https://www.whitehouse.gov/ostp/news/", "category": CATEGORY_POLICY,
     "config": {"link_pattern": r"^/(releases|presidential-actions)/\d{4}/\d{2}/[\w-]+/?$"}},
    {"key": "nist_ai", "name": "NIST (AI news)", "type": SourceType.HTML,
     "url": "https://www.nist.gov/news-events/news-updates/topic/2753736",
     "category": CATEGORY_POLICY,
     "config": {"link_pattern": r"^/news-events/news/\d{4}/\d{2}/[\w-]+$"}},
    {"key": "fedreg_ai", "name": "US Federal Register (AI)", "type": SourceType.RSS,
     "url": "https://www.federalregister.gov/api/v1/documents.rss?conditions%5Bterm%5D=artificial+intelligence",
     "category": CATEGORY_POLICY},
    {"key": "bis", "name": "US Commerce / BIS (export controls)", "type": SourceType.HTML,
     "url": "https://www.bis.gov/", "category": CATEGORY_POLICY,
     "config": {"link_pattern": r"^/press-release/[\w-]+$"}},
    {"key": "cset", "name": "CSET (Georgetown)", "type": SourceType.RSS,
     "url": "https://cset.georgetown.edu/publications/feed/", "category": CATEGORY_ORGS},
    {"key": "cnas", "name": "CNAS", "type": SourceType.HTML,
     "url": "https://www.cnas.org/publications", "category": CATEGORY_ORGS,
     "config": {"link_pattern": r"^/publications/(reports|commentary)/[\w-]+$"}},
    {"key": "cais", "name": "Center for AI Safety (CAIS)", "type": SourceType.HTML,
     "url": "https://www.safe.ai/blog", "category": CATEGORY_ORGS,
     "config": {"link_pattern": r"^/blog/[\w-]+$"}},
    {"key": "govai", "name": "GovAI", "type": SourceType.HTML,
     "url": "https://www.governance.ai/updates", "category": CATEGORY_ORGS,
     "config": {"link_pattern": r"^/post/[\w-]+$"}},
    {"key": "iaps", "name": "IAPS", "type": SourceType.RSS,
     "url": "https://www.iaps.ai/research?format=rss", "category": CATEGORY_ORGS},
    {"key": "fli", "name": "Future of Life Institute", "type": SourceType.RSS,
     "url": "https://futureoflife.org/feed/", "category": CATEGORY_ORGS},
    # Lawfare sits behind a WAF. Its feed carries only the newest article, and
    # since 2026-10-09 the homepage 403s the prod droplet's IP under any client.
    # From 2026-10-12 the row read the Cybersecurity & Tech topic page (newest
    # first, where its AI pieces run) over the browser-TLS retry, but that
    # page walled too: 403 to both clients on 10 of the 14 runs 10-24..11-06,
    # including 6 in a row from 10-30 to 11-04. From a GitHub runner on
    # 2026-11-06, every URL on the host (homepage, both topic pages,
    # /feeds/lawfare) also 403'd through get_with_retry. That is datacenter
    # egress, as with aisi_eu, so check-logs 2026-11-06 made the row a
    # scoped web_search scout. If the host reopens, the html spec was
    # {"index_url": "https://www.lawfaremedia.org/topics/cybersecurity-tech",
    #  "link_pattern": r"^/article/[\w-]+$"} (type html, same url). The bare
    # /topics/artificial-intelligence page isn't date-ordered, so not that.
    # Re-probed from a runner 2026-12-04 and 2026-12-11: the homepage, the
    # topic page and /feeds/lawfare still 403 through get_with_retry, on both
    # clients. 2026-12-18: the topic page and /feeds/lawfare, the same.
    {"key": "lawfare", "name": "Lawfare", "type": SourceType.WEB_SEARCH,
     "url": "https://www.lawfaremedia.org/", "category": CATEGORY_SUBSTACKS,
     "config": {"query": "Lawfare (lawfaremedia.org) new articles, analysis, or "
                         "podcast episodes on artificial intelligence: AI law, policy, "
                         "and governance, including AI in cybersecurity and national "
                         "security"}},
    {"key": "techpolicypress", "name": "Tech Policy Press", "type": SourceType.RSS,
     # The guessable /feed paths serve HTML; this is the real feed (autodiscovery).
     "url": "https://www.techpolicy.press/rss/feed.xml", "category": CATEGORY_SUBSTACKS},
    {"key": "aipolicybulletin", "name": "AI Policy Bulletin", "type": SourceType.RSS,
     "url": "https://newsletter.aipolicybulletin.org/feed", "category": CATEGORY_SUBSTACKS},
    # Good Ancestors (Australian AI-policy nonprofit) publishes a monthly "AI
    # Policy and Governance Newsletter" on its own Next.js site — no RSS, but the
    # /newsletter index is server-rendered with one link per monthly issue
    # (/newsletter/YYYY-MM, occasionally a combined /YYYY-MM-MM), so the html
    # adapter reads them straight out of the page. Australia-focused but global in
    # scope — squarely on the lens (AU AISI, national AI Act debate, etc.).
    # ``roundup``: every issue is a multi-story roundup — the explosion stage
    # (pipeline/roundups.py) unpacks each into individual candidates.
    {"key": "good_ancestors", "name": "Good Ancestors (AI Policy & Governance Newsletter)",
     "type": SourceType.HTML, "url": "https://www.goodancestors.org.au/newsletter",
     "category": CATEGORY_SUBSTACKS,
     "config": {"link_pattern": r"^/newsletter/\d{4}-\d{2}(?:-\d{2})?$",
                "roundup": True}},
    # Concordia's own site is a one-page brochure; its newsletter is a raw
    # *.substack.com feed, a web_search scout until the browser-TLS retry in
    # get_with_retry read it (2026-10-12).
    {"key": "concordia", "name": "Concordia AI (State of AI Safety in China)",
     "type": SourceType.RSS,
     "url": "https://concordia-ai.com", "category": CATEGORY_ORGS,
     "config": {"feed_url": "https://aisafetychina.substack.com/feed"}},
    {"key": "digichina", "name": "DigiChina (Stanford)", "type": SourceType.RSS,
     # The Stanford site's own feed (the Substack mirror is bot-blocked). Site
     # publishes via a "work" post type, so the main /feed is empty — poll the
     # post-type feed.
     "url": "https://digichina.stanford.edu/work/feed/", "category": CATEGORY_ORGS},
    {"key": "chinatalk", "name": "ChinaTalk", "type": SourceType.RSS,
     "url": "https://www.chinatalk.media/feed", "category": CATEGORY_SUBSTACKS},
    {"key": "merics", "name": "MERICS", "type": SourceType.RSS,
     "url": "https://merics.org/en/rss", "category": CATEGORY_ORGS},
    {"key": "govuk_ai", "name": "UK Government (gov.uk AI)", "type": SourceType.RSS,
     "url": "https://www.gov.uk/search/all.atom?keywords=artificial%20intelligence",
     "category": CATEGORY_POLICY},
    # RAND's site 403s bots and its AI-topic feed is empty; DISR rate-limits;
    # the UN/summit-series bodies have no single pollable page — scoped searches.
    {"key": "rand", "name": "RAND (incl. Forecasting Initiative)", "type": SourceType.WEB_SEARCH,
     "url": "https://www.rand.org/topics/artificial-intelligence.html",
     "category": CATEGORY_ORGS,
     "config": {"query": "new RAND research or RAND Forecasting Initiative output on "
                         "artificial intelligence, AI policy, or AI risk"}},
    # Parliament and ministers too (selection audit 2026-11-07, #898): the
    # agency-only query missed the parliamentary AI committee's early advice to
    # the PM on frontier oversight (scored 90) and a minister's "frontier
    # developers must show their safety systems work" speech (78). Both reached
    # us only through the Good Ancestors roundup.
    {"key": "australia_ai", "name": "Australia (government · parliament · AISI)",
     "type": SourceType.WEB_SEARCH,
     "url": "https://www.industry.gov.au/science-technology-and-innovation/technology/artificial-intelligence",
     "category": CATEGORY_POLICY,
     "config": {"query": "Australian government and parliament AI policy news: "
                         "ministers' AI statements and speeches, parliamentary "
                         "committee inquiries and reports on AI, DISR, the National "
                         "AI Centre, the National AI Plan, or the Australian AI "
                         "Safety Institute"}},
    # The policy scout (the maintainer's brief, 2026-12-05, on the 12-04
    # selection audit #1173): only policy that may matter for ASI, meaning
    # international treaties, US and California rules that would majorly
    # affect the frontier labs, and strong proposals from the labs, each
    # covered at its most detailed stage while readers could still take part
    # (the query below says it in full). The audit found
    # six such stories in a month that reached us only through weekly
    # roundups (Trump–Xi on military AI, the overseas data-centre licence
    # rule, ...). The timing rule is in the editor's step 2(d) too. It
    # replaces the `multilateral` scout, whose UN and summit beat it covers
    # (no story from that row in 56 days). No category, so /sources doesn't
    # list it: like the general `web_search` scout it searches many sites and
    # has no one page to link.
    {"key": "frontier_policy", "name": "Frontier AI policy (treaties, US and California rules, lab proposals)",
     "type": SourceType.WEB_SEARCH, "url": None,
     "config": {"query": (
         "AI policy that may matter for superintelligence, and only that: "
         "international treaties and agreements on AI (US–China, the UN, "
         "summit commitments), US federal and California laws, bills, "
         "executive actions and agency rules that would majorly affect the "
         "frontier labs (Anthropic, OpenAI, Google DeepMind), and detailed "
         "policy proposals published by those labs. Report each measure at "
         "its most detailed stage that still comes before the decision, "
         "while people could still take part and try to influence it: "
         "published bill or rule text, a draft open for comment, the version "
         "going to a vote, treaty text under negotiation, a lab's formal "
         "proposal. Final votes, signatures and rulings on such measures "
         "count too. Skip announcements of intent with no text, routine "
         "hearings, state bills outside California, and policy with no "
         "bearing on frontier AI"
     )}},
    # One scout covers both paywalled AI desks (their feeds are subscriber-only),
    # but /sources lists each outlet on its own line via ``display_rows``.
    {"key": "media_paywalled", "name": "The Information & Axios (AI desks)",
     "type": SourceType.WEB_SEARCH,
     "url": "https://www.theinformation.com/newsletters/ai-agenda",
     "category": CATEGORY_SUBSTACKS,
     "display_rows": [
         ("The Information (AI Agenda)", "https://www.theinformation.com/newsletters/ai-agenda"),
         ("Axios (AI+)", "https://www.axios.com/technology/artificial-intelligence"),
     ],
     "config": {"query": "notable AI exclusives or scoops reported this week by "
                         "The Information or Axios AI+"}},
    # Benchmarks, leaderboards & forecasting — these display under "Research, evals
    # & safety orgs" (category=CATEGORY_ORGS), except OECD.AI which is inter-
    # governmental and sits under "Government & policy". Manifold has its own
    # monitor (component 11); Metaculus' API went auth-only, so swings there
    # surface via the general search instead of a dedicated row.
    # Forecasting Research Institute — LEAP expert panel, AI-progress forecast
    # accuracy, AIRO. The maintainer had to hand over its 09-24 report by
    # reply (retro 2026-09-25). WordPress with the feed switched off (/feed
    # redirects home) and its Substack TLS-blocked to our client (probed), but
    # /research is SSR — its card anchors are empty and name the post only in
    # aria-label, which the html adapter reads. The cards carry no <time>, so
    # every item is undated and the first poll would take the whole archive
    # as fresh candidates — the limit bounds it to the newest few (the aisi
    # precedent: five per run is ample for a rare poster).
    {"key": "fri", "name": "Forecasting Research Institute", "type": SourceType.HTML,
     "url": "https://forecastingresearch.org/research", "category": CATEGORY_ORGS,
     "config": {"link_pattern": r"^/research/[\w-]+$", "limit": 5}},
    # The Ghost blog's feed is gone: lmarena.ai/blog/rss/ (and every other
    # feed path, on lmarena.ai, news.lmarena.ai and arena.ai) answers 200 with
    # the blog's HTML page, so the rss row parsed 0 entries with no log line
    # and read nothing for 56 days (selection audit 2026-12-04). The blog
    # index at arena.ai/blog is server-rendered with titled /blog/<slug>
    # cards (probed through `get_with_retry` + `parse_index`: 12 posts);
    # /blog/category/<name> are its section tabs. Undated, so the limit keeps
    # the first poll to the newest few.
    {"key": "arena", "name": "Arena (LMArena)", "type": SourceType.HTML,
     "url": "https://arena.ai/blog", "category": CATEGORY_ORGS,
     "config": {"link_pattern": r"^/blog/(?!category(?:/|$))[\w-]+$", "limit": 5}},
    {"key": "stanfordhai", "name": "Stanford HAI", "type": SourceType.HTML,
     "url": "https://hai.stanford.edu/news", "category": CATEGORY_ORGS,
     "config": {"link_pattern": r"^/news/[\w-]+$"}},
    {"key": "oecdai", "name": "OECD.AI (incl. G7 HAIP & GPAI)", "type": SourceType.RSS,
     "url": "https://oecd.ai/en/wonk", "category": CATEGORY_POLICY,
     "config": {"feed_url": "https://wp.oecd.ai/feed/"}},
    {"key": "artificialanalysis", "name": "Artificial Analysis", "type": SourceType.WEB_SEARCH,
     "url": "https://artificialanalysis.ai", "category": CATEGORY_ORGS,
     "config": {"query": "Artificial Analysis benchmark results: notable model "
                         "leaderboard changes in intelligence, speed, or price"}},
    # Research papers & preprints — display under "Forums & discussion"
    # (category=CATEGORY_FORUMS). arXiv's combined feed (capped per run) plus
    # Hugging Face's curated daily list (SSR; no public RSS).
    {"key": "arxiv", "name": "arXiv (cs.AI · cs.CL · cs.LG)", "type": SourceType.RSS,
     "url": "https://arxiv.org/list/cs.AI/recent", "category": CATEGORY_FORUMS,
     "config": {"feed_url": "https://rss.arxiv.org/rss/cs.AI+cs.CL+cs.LG"}},
    # Capped at the day's 10 most-upvoted papers (the index lists them in
    # upvote order; 32 on 2026-11-06, 101 upvotes down to 1). Uncapped it fed
    # ~20 above-threshold papers a day into the editor's pool, about 10% of it,
    # and none ran in 56 days (selection audit 2026-11-07, #898). The cap
    # ASSUMES that order: if the page grows a featured or trending block ahead
    # of the list, these become the wrong 10, so re-probe if yield shifts.
    {"key": "hf_papers", "name": "Hugging Face Daily Papers", "type": SourceType.HTML,
     "url": "https://huggingface.co/papers", "category": CATEGORY_FORUMS,
     "config": {"link_pattern": r"^/papers/\d{4}\.\d{4,5}$", "limit": 10}},
    # Forums & discussion (the papers/preprints above also display here).
    {"key": "lesswrong", "name": "LessWrong", "type": SourceType.RSS,
     "url": "https://www.lesswrong.com/feed.xml", "category": CATEGORY_FORUMS},
    # The feed above holds the 10 newest posts and nothing else (no paging:
    # ?limit= and ?count= are ignored), which on 2026-11-20 was 12 hours of
    # LessWrong. The pipeline polls once a day, so a post published in the
    # other half of the day never reaches us. Five LessWrong posts that ran
    # in the four weeks to 11-20 were rows a tip or a review reply created,
    # among them a 300-karma essay (11-18) and a 700-karma memoir.
    # This row reads the same site's karma-threshold feed: each post the
    # moment it passes 75 karma, dated by that moment (one post carries a
    # later date in the 125 and 200 feeds), so the `since` cursor reads it
    # as new on the day it crosses, and the editor sees that date as
    # "published". `community-rss` is the wider view (10 posts in 15 hours
    # against 19 for `frontpage-rss`). At 75 its 10 entries spanned 67
    # hours when probed, against 28 at a threshold of 30 and 39 at 45: the
    # margin a daily poll needs. A post the feed above already brought in
    # dedups on its URL, and `same_publication_as` keeps that dedup hit out
    # of the corroboration ledger (ingest._publication_key): the two rows are
    # one site, and without it every post past 75 karma would reach the
    # scorer as "independently surfaced by 1 other source(s)". No `category`:
    # /sources lists LessWrong once, from the row above. Retro 2026-11-20.
    {"key": "lesswrong_top", "name": "LessWrong (posts past 75 karma)",
     "type": SourceType.RSS, "url": "https://www.lesswrong.com/",
     "config": {"feed_url": "https://www.lesswrong.com/feed.xml"
                            "?view=community-rss&karmaThreshold=75",
                "same_publication_as": "lesswrong"}},
    # LessWrong "Quick Takes" (shortform comments — the two feeds above carry
    # only full posts). Every fresh top-level take goes to the scorer, whose
    # quick_take flag routes the substantive ones to the Quick Takes pool;
    # already-scored takes that get upvoted overnight are reconsidered by the
    # daily comment-karma refresh (enrich.refresh_recent_karma).
    {"key": "lesswrong_quicktakes", "name": "LessWrong Quick Takes",
     "type": SourceType.LESSWRONG_SHORTFORM,
     "url": "https://www.lesswrong.com/quicktakes", "category": CATEGORY_FORUMS},
    {"key": "alignmentforum", "name": "Alignment Forum", "type": SourceType.RSS,
     "url": "https://www.alignmentforum.org/feed.xml", "category": CATEGORY_FORUMS},
    # Hacker News: high-volume, mostly non-AI, so the adapter only considers
    # stories past a points floor and caps the per-run count (config knobs /
    # per-row config overrides); the relevance scorer judges the surviving headlines.
    # Read-only Algolia search API — no feed/key, so url is the reader-facing site.
    {"key": "hackernews", "name": "Hacker News", "type": SourceType.HACKERNEWS,
     "url": "https://news.ycombinator.com/", "category": CATEGORY_FORUMS},
    # Newsletters, Substacks & media — news outlets and individual writers.
    # Transformer publishes single-story articles AND a Friday "Transformer
    # Weekly" roundup; only the weekly gets unpacked into individual
    # candidates (``roundup_title_pattern`` gates the explosion stage — the
    # articles are already one story each). The gate tries the title AND the
    # stored summary: by 2026-09-25 the Weekly is titled with its lead
    # headline and says "Transformer Weekly: …" only in its subtitle (the
    # feed's <description>), so a title-only gate unpacked none of them
    # (selection audit 2026-11-07). Some Weeklies carry neither (10-16).
    {"key": "transformer", "name": "Transformer News", "type": SourceType.RSS,
     "url": "https://www.transformernews.ai/feed", "category": CATEGORY_SUBSTACKS,
     "config": {"roundup": True,
                "roundup_title_pattern": r"(?i)^transformer\s+weekly"}},
    # Every Import AI issue is a multi-story roundup (papers + analysis).
    # jack-clark.net is WordPress.com-hosted, and since 2026-10-06 its bot wall
    # 403s httpx on the TLS handshake — from the droplet keyed on IP as well
    # (re-probed 2026-10-09: Python's TLS refused everywhere, curl passing the
    # homepage and public-api.wordpress.com). The browser-TLS retry in
    # get_with_retry reads the feed, from the prod droplet too (probed
    # 2026-10-12). Probe a regression from the box, not from a dev machine.
    {"key": "importai", "name": "Import AI (Jack Clark)", "type": SourceType.RSS,
     "url": "https://jack-clark.net/feed/", "category": CATEGORY_SUBSTACKS,
     "config": {"roundup": True}},
    # Sentinel's weekly "Global Risks Weekly Roundup" — every issue is a
    # multi-story roundup (AI + geopolitics + bio; the scorer bins the non-AI
    # children). Custom-domain Substack, so the feed passes our client
    # (probed 2026-08-25, maintainer request).
    {"key": "sentinel", "name": "Sentinel Global Risks Watch", "type": SourceType.RSS,
     "url": "https://blog.sentinel-team.org/feed", "category": CATEGORY_SUBSTACKS,
     "config": {"roundup": True}},
    {"key": "thezvi", "name": "Don't Worry About the Vase (Zvi)", "type": SourceType.RSS,
     # Zvi's LessWrong author feed (he cross-posts everything there). Raw
     # *.substack.com feeds 403 our requests (Cloudflare), and the WordPress
     # mirror this row used to read has served a JS bot challenge to every
     # client since 2026-10-06 (probed through get_with_retry 2026-10-08).
     # The general `lesswrong` feed carries his frontpaged posts too; the
     # URL dedup keeps one copy. `url` stays his own site for /sources.
     "url": "https://thezvi.substack.com", "category": CATEGORY_SUBSTACKS,
     "config": {"feed_url": "https://www.lesswrong.com/feed.xml?userId=N9zj5qpTfqmbn9dro"}},
    {"key": "acx", "name": "Astral Codex Ten", "type": SourceType.RSS,
     "url": "https://www.astralcodexten.com/feed", "category": CATEGORY_SUBSTACKS},
    {"key": "aifutures", "name": "AI Futures Project", "type": SourceType.RSS,
     "url": "https://blog.ai-futures.org/feed", "category": CATEGORY_SUBSTACKS},
    {"key": "dwarkesh", "name": "Dwarkesh Podcast", "type": SourceType.RSS,
     "url": "https://www.dwarkeshpatel.com/feed", "category": CATEGORY_SUBSTACKS},
    # 80k's podcast is hosted on Transistor, but its own episode pages (SSR, with
    # full transcripts/write-ups) are the richer primary source — scrape the
    # episodes index for them rather than the audio feed.
    {"key": "eighty_k_podcast", "name": "80,000 Hours Podcast", "type": SourceType.HTML,
     "url": "https://80000hours.org/podcast/episodes/", "category": CATEGORY_SUBSTACKS,
     "config": {"link_pattern": r"^/podcast/episodes/[\w-]+/?$"}},
    {"key": "interconnects", "name": "Interconnects AI (Nathan Lambert)", "type": SourceType.RSS,
     "url": "https://www.interconnects.ai/feed", "category": CATEGORY_SUBSTACKS},
    {"key": "hyperdimensional", "name": "Hyperdimensional (Dean Ball)", "type": SourceType.RSS,
     "url": "https://www.hyperdimensional.co/feed", "category": CATEGORY_SUBSTACKS},
    {"key": "oneusefulthing", "name": "One Useful Thing (Ethan Mollick)", "type": SourceType.RSS,
     "url": "https://www.oneusefulthing.org/feed", "category": CATEGORY_SUBSTACKS},
    # Damon Binder + Andrew Snyder-Beattie's group blog on catastrophic-risk
    # defense: biosecurity and the AI industrial takeoff / offense-defense
    # balance. Real RSS at /feed, passes our client (probed 2026-08-14; tipped
    # by the maintainer the same day).
    {"key": "defenses_in_depth", "name": "Defenses in Depth", "type": SourceType.RSS,
     "url": "https://defensesindepth.bio/feed", "category": CATEGORY_SUBSTACKS},
    # Custom-domain Substack (feed verified 2026-06-21) — a multi-author newsletter
    # on China's AI compute, the semiconductor supply chain, and export controls
    # (sits thematically near ChinaTalk / DigiChina; kept in the media block).
    {"key": "the_substrate", "name": "The Substrate", "type": SourceType.RSS,
     "url": "https://www.the-substrate.net/feed", "category": CATEGORY_SUBSTACKS},
    # Custom-domain Substack (feed verified 2026-06-13); he's also an X seed
    # (@peterwildeford) — the blog carries the long-form analysis.
    {"key": "powerlaw", "name": "The Power Law (Peter Wildeford)", "type": SourceType.RSS,
     "url": "https://blog.peterwildeford.com", "category": CATEGORY_SUBSTACKS,
     "config": {"feed_url": "https://blog.peterwildeford.com/feed"}},
    # Ajeya Cotra's blog on transformative-AI preparedness. Custom-domain
    # Substack, real RSS at /feed, passes our client (probed 2026-08-29;
    # tipped by the maintainer 2026-08-28, and its posts keep running as
    # stories — she's also an X seed, @ajeya_cotra).
    {"key": "planned_obsolescence", "name": "Planned Obsolescence", "type": SourceType.RSS,
     "url": "https://www.planned-obsolescence.org", "category": CATEGORY_SUBSTACKS,
     "config": {"feed_url": "https://www.planned-obsolescence.org/feed"}},
    # Raw *.substack.com feeds 403 httpx on its TLS handshake (Cloudflare — no
    # UA or HTTP/2 setting helps), so these three ran as one grouped web_search
    # scout until 2026-10-12; the browser-TLS retry in get_with_retry reads the
    # real feeds now (probed from the prod droplet 2026-10-12). Custom-domain
    # Substacks (acx, dwarkesh) never needed it.
    {"key": "rising_tide", "name": "Rising Tide (Helen Toner)", "type": SourceType.RSS,
     "url": "https://helentoner.substack.com", "category": CATEGORY_SUBSTACKS,
     "config": {"feed_url": "https://helentoner.substack.com/feed"}},
    {"key": "simply_thought", "name": "Simply Thought (Hunter Jay)", "type": SourceType.RSS,
     "url": "https://simplythought.substack.com", "category": CATEGORY_SUBSTACKS,
     "config": {"feed_url": "https://simplythought.substack.com/feed"}},
    # The AI Village agent-experiment blog (Sage) — tipped twice in Aug 2026
    # and both posts ran as stories. Distinct from the `theaidigest` html row
    # (same org's AI Digest site).
    {"key": "aivillage_blog", "name": "AI Village blog (Sage)", "type": SourceType.RSS,
     "url": "https://aivillageblog.substack.com", "category": CATEGORY_SUBSTACKS,
     "config": {"feed_url": "https://aivillageblog.substack.com/feed"}},
    # Benjamin Todd's essays on AI progress and forecasting, about one a
    # month. A Substack on its own domain, so /feed answers the adapter
    # directly (probed 2026-12-11 through get_with_retry and parse_feed: 200,
    # 20 dated entries back to April 2025).
    {"key": "benjamintodd", "name": "Benjamin Todd", "type": SourceType.RSS,
     "url": "https://benjamintodd.org", "category": CATEGORY_SUBSTACKS,
     "config": {"feed_url": "https://benjamintodd.org/feed"}},
    # General web search agent (no feed url). The recency window is supplied by
    # the pipeline at run time, so the query is a focus statement, not a date — it
    # steers the scout toward stories the curated feeds above tend to miss.
    {"key": "web_search", "name": "General web search", "type": SourceType.WEB_SEARCH,
     "url": None,
     "config": {"query": (
         "significant AI developments — frontier model and capability releases "
         "(including new or updated flagship models across the major families: "
         "OpenAI GPT, Anthropic Claude, Google Gemini, Meta Llama, xAI Grok, "
         "DeepSeek, and Alibaba Qwen), "
         "benchmark and evaluation results (including third-party evaluations "
         "of newly released models), dangerous-capability and safety research, "
         "AI governance/policy/regulation moves, major AI-lab announcements, "
         "significant essays or position statements from AI-lab leaders and "
         "senior AI-safety figures, and newly founded AI research or AI-safety "
         "organisations / major personnel moves between labs, governments, and "
         "safety institutes — prioritising substantive stories not yet covered "
         "by specialist AI-safety newsletters"
     )}},
]

# Public /sources display only: companies whose blogs we poll across several rows
# collapse to ONE listed entry. We check Anthropic's news, research, and
# engineering blogs (and Google's, Microsoft's, NVIDIA's across two/three feeds,
# Goodfire's blog + research feed), but a reader only needs the company listed
# once. A seed row opts in by carrying
# ``"org": <key>``; ``server.sources_routes.rss_groups`` then replaces every row
# sharing a key with the single (label, link) below, placed at the first member's
# position. Display-only metadata, like ``category`` — ``ensure_sources_seeded``
# and the ingest pipeline ignore it, so every tagged blog is still polled
# individually.
SOURCE_ORG_LABELS: dict[str, tuple[str, str]] = {
    "anthropic": ("Anthropic", "https://www.anthropic.com/"),
    "openai": ("OpenAI", "https://openai.com/"),
    "google": ("Google DeepMind", "https://deepmind.google/"),
    "microsoft": ("Microsoft", "https://www.microsoft.com/"),
    "nvidia": ("NVIDIA", "https://blogs.nvidia.com/"),
    "aisi_uk": ("UK AI Security Institute", "https://www.aisi.gov.uk/"),
    "goodfire": ("Goodfire", "https://www.goodfire.com/"),
    "epoch": ("Epoch AI", "https://epoch.ai/"),
}


# Scoped (single-topic) web_search rows get a smaller budget than the general
# scout's full WEB_SEARCH_MAX_USES — a narrow "did org X publish anything?"
# scout needs fewer angles. But not a tiny one (raised 2→8 on 2026-08-11,
# 8→16 on 2026-08-21): the 20260209 search tool runs its dynamic
# result-filtering via code execution, which spends from the SAME max_uses
# budget — with the old cap of 2 the filtering machinery exhausted it before
# the scout ran a single useful search ("server tool use limit exceeded",
# 2026-08-02/05/06/10), and 8 was still marginal: on 4 of the 7 days to
# 2026-08-21, scoped scouts (xai, deepseek, artificialanalysis, australia_ai,
# theinformation — 8 failures total) burned all 8 uses on filtering code-exec
# (9-16 invocations observed per turn) and zeroed out the same way, while the
# general scout's 20 never failed. Cost, honestly: searches are ~$10/1k, so
# per scout the headroom is cents/day — but fleet-wide the worst-case CEILING
# is real and accepted deliberately: ~20 scoped rows at 16 + china_labs 24 +
# the general 20 ≈ 348 distinct searches/day ≈ $3.50/day if every scout fully
# spent its cap (was ~$1.84 at 8/12/20). Counted again on 2026-12-18 (five
# scoped rows were retired on 2026-12-05 and `openai_misalignment_reports`
# became one in that retro): 15 scoped rows at 16 + 24 + 20 = 284 searches,
# ≈ $2.84/day. Budgets are caps, not spend, and if
# the filtering code-exec that eats the budget isn't billed as a
# web_search_request the extra headroom is largely free — check
# /admin/api/costs' scout bucket a week after a raise to see what it actually
# cost. Applied here once instead of repeated on every row; a row can still
# override inline (china_labs does).
# Since 2026-09-23 these budgets size the CLAUDE scout only — the fallback when
# a GPT-6 Luna call fails, or the whole scout without OPENROUTER_API_KEY. The
# Luna scout gives every row SCOUT_OPENROUTER_MAX_TOOL_CALLS (30, searches +
# page reads together; OpenRouter's native search has no code-exec overhead to
# size around); a row's max_uses=0 still skips it on both paths. So what one
# more scoped row costs is a Luna scout a day: about $0.09 at its full budget
# (docs/editorial.md, "GPT-6 Luna"), about $2.70 a month, and the figures
# above only on a morning Luna fails.
for _spec in SEED_SOURCES:
    if str(_spec["type"]) == str(SourceType.WEB_SEARCH) and _spec["key"] != "web_search":
        _spec["config"].setdefault("max_uses", 16)
del _spec


# Seed keys that used to exist and were removed/re-routed. On an already-
# provisioned DB the row lingers (seeding is keyed inserts), so retire it
# explicitly — otherwise it keeps polling a dead mechanism forever.
# risingtide: raw-Substack feed is TLS-fingerprint-blocked; replaced by the
# `substack_blocked` grouped web_search row — itself retired 2026-10-12 for the
# `rising_tide` / `simply_thought` / `aivillage_blog` RSS rows once the
# browser-TLS retry read those feeds (new keys: seeding never re-enables a
# retired row).
# aisi_other: the grouped Canada/Korea/France AISI scout, split into the
# independent `aisi_canada` / `aisi_korea` / `aisi_france` rows.
# spacex, xai, meta_ai, deepseek, multilateral: scoped scouts with no story in
# 56 days (selection audit 2026-12-04, #1173: 56, 45, 43, 29 and 36 items in
# its window), dropped at the maintainer's yes on 2026-12-05, about $0.09 a
# day each. The general `web_search` scout still names Grok, Llama and
# DeepSeek among the families it watches, so a launch day is still covered,
# and `frontier_policy` covers the UN and summit beat.
RETIRED_SOURCE_KEYS: set[str] = {
    "risingtide", "aisi_other", "substack_blocked",
    "spacex", "xai", "meta_ai", "deepseek", "multilateral",
}


async def ensure_sources_seeded(session: AsyncSession) -> int:
    """Insert missing seed sources and reconcile drifted ones (idempotent, by key).

    Inserts any seed key not yet in the DB, and for keys that exist updates
    ``name``/``type``/``url``/``config`` to match the spec — so a re-routed
    source (e.g. a feed that died and became an ``html`` scrape) actually takes
    effect on an already-provisioned DB, not just on fresh ones. ``enabled`` is
    deliberately left alone (an operator's kill-switch must survive deploys);
    the exception is ``RETIRED_SOURCE_KEYS``, which are force-disabled. Seed
    rows' ``config`` is fully owned by the spec (nothing writes to it at
    runtime — the X sources, which cache ``user_id``, are seeded separately).
    Returns # inserted.
    """
    existing = {
        s.key: s for s in (await session.execute(select(Source))).scalars().all()
    }
    inserted = 0
    for spec in SEED_SOURCES:
        src = existing.get(spec["key"])
        if src is not None:
            src.name = spec["name"]
            src.type = str(spec["type"])
            src.url = spec.get("url")
            src.config = spec.get("config", {})
            continue
        src = Source(
            key=spec["key"],
            name=spec["name"],
            type=str(spec["type"]),
            url=spec.get("url"),
            enabled=spec.get("enabled", True),
            config=spec.get("config", {}),
        )
        session.add(src)
        await session.flush()
        session.add(SourceCursor(source_id=src.id))
        inserted += 1
    for key in RETIRED_SOURCE_KEYS:
        src = existing.get(key)
        if src is not None and src.enabled:
            src.enabled = False
    return inserted
