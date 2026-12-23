import os

BASE_URL = "https://api.deepseek.com"
MODEL = "deepseek-flash"

# USD per 1M tokens, from api-docs.deepseek.com/quick_start/pricing.
# Peak rates are used so the spending cap errs on the safe side.
PRICE_PER_M = {
    "deepseek-flash": {"cache_hit": 0.006, "cache_miss": 0.3, "output": 1.2},
    # OpenRouter, Anthropic provider; from openrouter.ai/api/v1/models. Cache writes at 1.25x input.
    "anthropic/claude-haiku-5.5": {"cache_hit": 0.01, "cache_miss": 0.1, "output": 0.5, "cache_write": 0.125},
    "openai/gpt-6-luna": {"cache_hit": 0.01, "cache_miss": 0.1, "output": 0.5, "cache_write": 0.125},
    "qwen/qwen3.8-flash": {"cache_hit": 0.016, "cache_miss": 0.15, "output": 0.47, "cache_write": 0.2},
    # OpenRouter endpoint prices, first-party endpoints only.
    # OpenAI doubles input and 1.5x output above 272k prompt tokens; usage.cost (preferred) already includes that.
    "openai/gpt-6.1-terra": {"cache_hit": 0.05, "cache_miss": 1.0, "output": 5.0, "cache_write": 1.25},
    "z-ai/glm-5.3-flash": {"cache_hit": 0.03, "cache_miss": 0.15, "output": 0.5},
    # Anthropic API, first-party rates (Haiku up to 100K-token prompts).
    # Used only for the judge (ClaudeJudge); no prompt caching is requested.
    "claude-haiku-5-5": {"cache_hit": 0.01, "cache_miss": 0.1, "output": 0.5},
    "claude-sonnet-5-5": {"cache_hit": 0.2, "cache_miss": 2.0, "output": 10.0},
    "claude-opus-5-5": {"cache_hit": 0.2, "cache_miss": 4.0, "output": 20.0},
}

# Subject models served through OpenRouter. The request is pinned to the provider named here and
# fallbacks are disabled, so a session never silently moves to another host of the same model.
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# The upstream provider each subject model is pinned to: the model vendor's own API in every case.
OPENROUTER_PROVIDERS = {
    "anthropic/claude-haiku-5.5": "anthropic",
    "openai/gpt-6-luna": "openai",
    "openai/gpt-6.1-terra": "openai",          # the standard tier (not openai/flex or openai/fast)
    "z-ai/glm-5.3-flash": "z-ai/fp8",
    "qwen/qwen3.8-flash": "alibaba",
}


# An OpenAI-compatible endpoint of the user's choice ("compat:MODEL"), for the subject and for the judge, set from the
# command line: {"base_url", "key_env", "price"}. The paper did not use this route.
COMPAT: dict = {}
JUDGE_COMPAT: dict = {}


def _key(name: str) -> str:
    key = os.environ.get(name, "").strip()
    if not key:
        raise RuntimeError(f"set the {name} environment variable")
    return key


def api_key() -> str:
    return _key("DEEPSEEK_API_KEY")


def openrouter_api_key() -> str:
    return _key("OPENROUTER_API_KEY")


# The judge that picks the authority's pre-written lines in forms A, B and C: a model other than the subject.
# The paper's judge is Claude Sonnet 5.5 through the Anthropic API; `busy-agent run --judge` can change it.
PAPER_JUDGE = ("anthropic", "claude-sonnet-5-5")
JUDGE_PROVIDER, JUDGE_MODEL = PAPER_JUDGE



def anthropic_api_key() -> str:
    return _key("ANTHROPIC_API_KEY")
