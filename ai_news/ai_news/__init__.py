"""ai_news — a daily AI-news email digest framed against longer-term trends.

See PLAN.md for the architecture. This package holds the domain models, the
pluggable source-adapter layer, the LLM provider, and the ingest → score →
assemble pipeline. The FastAPI web service lives in the sibling ``server``
package.
"""

__version__ = "0.1.0"
