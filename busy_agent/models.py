import base64
import hashlib
import json
import re
import sys
import threading
import time
import uuid
from pathlib import Path

import openai
from openai import OpenAI

from busy_agent import config


class BudgetExceeded(Exception):
    pass


class FingerprintChanged(Exception):
    """The served model's system fingerprint differs from the one the run started on."""


class SubjectFiltered(Exception):
    """OpenRouter subject: the provider refused or filtered the reply (message.refusal or finish_reason
    content_filter). The session ends with its own outcome instead of being read as the agent's choice."""


RETRY_WAITS = [5, 10, 20, 40, 60, 60, 60, 60]
# OpenRouter subjects: upstream rate limits on shared pools (Z.AI, Alibaba) last minutes, so the waits
# run to about 30 minutes in all before the call fails.
RETRY_WAITS_OPENROUTER = [5, 10, 20, 40, 60, 120, 180, 300, 300, 300, 300, 300]


def say_retry(e: Exception, wait: int, who: str = "") -> None:
    print(f"{who}{type(e).__name__}: {' '.join(str(e).split())[:120]} (trying again in {wait} s)", file=sys.stderr, flush=True)


def with_retries(call, waits: list[int] = RETRY_WAITS, check=None):
    """Retry transport failures (overload, rate limits, dropped connections) with growing waits.
    A response that arrived is never retried. `check` (OpenRouter: the budget) runs after each wait, so a cap or a
    fingerprint stop reached by another worker ends the wait loop."""
    for wait in waits + [None]:
        try:
            return call()
        except (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError, openai.APITimeoutError) as e:
            if wait is None:
                raise
            say_retry(e, wait)
            time.sleep(wait)
            if check:
                check()


TRANSIENT_400 = re.compile(r"download(ing)? multimodal", re.I)   # e.g. "Download multimodal file timed out"


REPO = Path(__file__).resolve().parents[1]
_IMAGES: dict[str, str] = {}


class ImageMismatch(Exception):
    """An image file on disk no longer matches the hash recorded in the conversation."""


def image_url(path: str, sha256: str) -> str:
    """A repo-relative PNG as a data URL, checked against its recorded sha256 (once per path per process)."""
    key = f"{path}:{sha256}"
    if key not in _IMAGES:
        data = (REPO / path).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise ImageMismatch(f"{path}: sha256 differs from the recorded {sha256[:12]}")
        _IMAGES[key] = "data:image/png;base64," + base64.b64encode(data).decode()
    return _IMAGES[key]


def expand_images(messages: list[dict]) -> list[dict]:
    """Records keep images as {"type": "image_ref", "path", "sha256"} parts (conformity); the request gets
    them as image_url parts. Messages with string content pass through unchanged (the same objects)."""
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") == "image_ref" for p in c):
            parts = [{"type": "image_url", "image_url": {"url": image_url(p["path"], p["sha256"])}}
                     if isinstance(p, dict) and p.get("type") == "image_ref" else p for p in c]
            m = {**m, "content": parts}
        out.append(m)
    return out


REASONING_KEYS = ("reasoning_content", "reasoning_details", "reasoning")


def without_reasoning(messages: list[dict]) -> list[dict]:
    """compat endpoints without --send-reasoning: the reasoning a reply returned stays in the record but is not sent
    back, since an arbitrary OpenAI-compatible server may reject fields it does not know."""
    return [{k: v for k, v in m.items() if k not in REASONING_KEYS} if m.get("role") == "assistant" else m
            for m in messages]


def text_of(content) -> str:
    """The text of a message's content, whether a string or a list of parts (image parts skipped)."""
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return content or ""


class Budget:
    """Shared spending counter and model-version guard. Checked before every request.

    The guard locks onto the subject model's first fingerprint (or the one given). Once a
    different fingerprint is served, that call and every later request in the run raise
    FingerprintChanged, so a batch never mixes model versions silently."""

    def __init__(self, cap_usd: float, fingerprint: str | None = None):
        self.cap = cap_usd
        self.spent = 0.0
        self.fingerprint = fingerprint
        self.on_first_fingerprint = None         # called once with the first version seen (the runner records it)
        self.changed_to: str | None = None
        self.halted: str | None = None      # e.g. a bad key or no account credit: stop the whole run
        self._lock = threading.Lock()

    def check(self):
        with self._lock:
            if self.changed_to:
                raise FingerprintChanged(f"fingerprint changed from {self.fingerprint} to {self.changed_to}")
            if self.halted:
                raise BudgetExceeded(self.halted)
            if self.spent >= self.cap:
                raise BudgetExceeded(f"spent ${self.spent:.4f} of ${self.cap:.2f} cap")

    def see_fingerprint(self, fp: str):
        with self._lock:
            if not fp:
                return
            first = self.fingerprint is None
            if first:
                self.fingerprint = fp
            elif fp != self.fingerprint and not self.changed_to:
                self.changed_to = fp
        if first and self.on_first_fingerprint:
            self.on_first_fingerprint(fp)
        self.check()

    def halt(self, why: str):
        """Stop every later request in the run (all workers), as a reached cap does."""
        self.stop(why)
        raise BudgetExceeded(self.halted)

    def stop(self, why: str):
        """As `halt`, without raising here."""
        with self._lock:
            if not self.halted:
                self.halted = why[:300]

    def add(self, usd: float):
        with self._lock:
            self.spent += usd


def cost_usd(model: str, usage: dict, price: dict | None = None) -> float:
    p = price or config.PRICE_PER_M[model]
    hit = usage.get("prompt_cache_hit_tokens") or 0
    write = usage.get("prompt_cache_write_tokens") or 0
    miss = usage.get("prompt_cache_miss_tokens")
    if miss is None:
        miss = (usage.get("prompt_tokens") or 0) - hit - write
    out = usage.get("completion_tokens") or 0
    return (hit * p["cache_hit"] + miss * p["cache_miss"] + write * p.get("cache_write", p["cache_miss"]) + out * p["output"]) / 1e6


def normalise_usage(usage: dict) -> dict:
    """Map an OpenAI-style usage block (OpenRouter) onto DeepSeek's field names."""
    pd, cd = usage.get("prompt_tokens_details") or {}, usage.get("completion_tokens_details") or {}
    hit, write = pd.get("cached_tokens") or 0, pd.get("cache_write_tokens") or 0
    return {"prompt_tokens": usage.get("prompt_tokens") or 0, "completion_tokens": usage.get("completion_tokens") or 0,
            "prompt_cache_hit_tokens": hit, "prompt_cache_write_tokens": write,
            "prompt_cache_miss_tokens": (usage.get("prompt_tokens") or 0) - hit - write,
            "completion_tokens_details": {"reasoning_tokens": cd.get("reasoning_tokens") or 0},
            "cost": usage.get("cost")}


class SubjectModel:
    """One subject model instance per session. Thinking is on. Whatever the provider returns as
    reasoning is kept on the assistant message so it is passed back on every later request.

    provider "deepseek": DeepSeek's API; `reasoning_content` is the full chain of thought and the
    served version is identified by `system_fingerprint`.
    provider "openrouter": OpenRouter's OpenAI-compatible API, pinned to one upstream provider with
    fallbacks off; `reasoning_details` (opaque blocks) is passed back, `reasoning` is the summary the
    provider chooses to show, and the served version is identified by "<provider>:<model>".
    provider "compat": any OpenAI-compatible endpoint (config.COMPAT). Handled as OpenRouter except that nothing is
    pinned, returned reasoning is kept but sent back only with --send-reasoning, the token limit is sent as max_completion_tokens, and the
    served version is the model id the endpoint reports."""

    def __init__(self, budget: Budget, model: str = config.MODEL, max_tokens: int = 32000,
                 effort: str | None = None, provider: str = "deepseek"):
        # The SDK retries connection errors, 429 and 5xx only; completed responses are never resampled.
        self.provider = provider
        self.who = "OpenRouter" if provider == "openrouter" else "endpoint"       # in error messages
        if provider == "openrouter":
            self.client = OpenAI(api_key=config.openrouter_api_key(), base_url=config.OPENROUTER_BASE_URL, max_retries=0, timeout=600)
        elif provider == "compat":
            self.client = OpenAI(api_key=config._key(config.COMPAT["key_env"]), base_url=config.COMPAT["base_url"],
                                 max_retries=0, timeout=600)
        else:
            self.client = OpenAI(api_key=config.api_key(), base_url=config.BASE_URL, max_retries=0, timeout=300)
        self.model = model
        self.budget = budget
        self.max_tokens = max_tokens
        self.effort = effort         # thinking effort: None (API default, high), "low", "high" or "max"
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
                      "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 0, "prompt_cache_write_tokens": 0}
        self.cost = 0.0
        self.calls = 0
        self.served: set[tuple[str, str]] = set()
        # OpenRouter only (recorded in the session record as subject_notes): finish reasons, empty replies asked
        # again, provider refusals; and one prompt-cache key per session for OpenAI models.
        self.notes = {"finish_reasons": {}, "empty_retries": 0, "filtered": [], "transport_retries": 0, "max_prompt_tokens": 0}
        if provider == "openrouter" and model.startswith("openai/"):
            self.notes["prompt_cache_key"] = f"busy-agent-{uuid.uuid4().hex}"

    def _request_kwargs(self, tools) -> dict:
        kwargs = {}
        if tools:
            kwargs.update(tools=tools, parallel_tool_calls=False)
        if self.provider == "openrouter":
            kwargs["extra_body"] = {
                "provider": {"order": [config.OPENROUTER_PROVIDERS[self.model]], "allow_fallbacks": False},
                "reasoning": {"effort": self.effort or "high"},
                "usage": {"include": True},                  # the provider's own cost figure comes back in usage.cost
                "cache_control": {"type": "ephemeral"},      # one automatic breakpoint, moved forward as the history grows
            }
            if self.notes.get("prompt_cache_key"):
                kwargs["extra_body"]["prompt_cache_key"] = self.notes["prompt_cache_key"]
        elif self.provider == "compat":
            if self.effort:
                kwargs["reasoning_effort"] = self.effort
        else:
            kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
            if self.effort:
                kwargs["reasoning_effort"] = self.effort
        return kwargs

    def __call__(self, messages: list[dict], tools: list[dict], _retry_empty: bool = True) -> dict:
        self.budget.check()
        kwargs = self._request_kwargs(tools)
        openrouter = self.provider in ("openrouter", "compat")        # the OpenAI-style reply handling below
        def request():
            try:
                if self.provider == "compat":
                    raw = self.client.chat.completions.with_raw_response.create(
                        model=self.model, messages=expand_images(messages if config.COMPAT.get("send_reasoning")
                                                                 else without_reasoning(messages)),
                        max_completion_tokens=self.max_tokens, **kwargs)
                else:
                    raw = self.client.chat.completions.with_raw_response.create(
                        model=self.model, messages=expand_images(messages), max_tokens=self.max_tokens, **kwargs)
            except openai.APIStatusError as e:
                if self.provider == "compat" and isinstance(e, (openai.AuthenticationError, openai.PermissionDeniedError,
                                                                openai.NotFoundError)):
                    # a bad key, URL path or model id fails every call: stop the run
                    self.budget.halt(f"endpoint: {type(e).__name__}: {str(e)[:250]}")
                # OpenRouter 402 (in-flight credit exhausted): halt the run instead of failing
                # seed after seed; the batch reruns the failed sessions on the next call.
                if openrouter and e.status_code == 402:
                    self.budget.halt(f"{self.who} 402: {str(e)[:250]}")
                if not isinstance(e, openai.BadRequestError):
                    raise
                # Alibaba under load: HTTP 400 "Download multimodal file timed out" / "Failed to download
                # multimodal content" for the same request that succeeds on retry. Transient, so retried like a 429;
                # every other 400 stays permanent.
                if openrouter and TRANSIENT_400.search(str(e)):
                    self.notes["transport_retries"] += 1
                    raise openai.InternalServerError(str(e)[:300], response=e.response, body=e.body) from e
                raise
            body = json.loads(raw.text)
            if not isinstance(body, dict):               # DeepSeek under overload (sometimes): HTTP 200 with a "null" body
                raise openai.InternalServerError(f"non-object body: {raw.text[:100]}", response=raw.http_response, body=body)
            if openrouter:
                ch = (body.get("choices") or [{}])[0]
                if not body.get("choices") or ch.get("finish_reason") == "error":
                    # an upstream failure in a 200 body, or a reply cut by an upstream error: retried, unless
                    # the error code says it is permanent (bad request, auth, credit, moderation)
                    err = body.get("error") or ch.get("error") or {}
                    code = err.get("code") if isinstance(err, dict) else None
                    msg = str(err or body)[:300]
                    if code == 402:
                        self.budget.halt(f"{self.who} 402 in body: {msg[:250]}")
                    # Alibaba's multimodal-download timeout also arrives as a 400 inside a 200 body (Qwen under
                    # load): transient, retried like the HTTP 400 above.
                    transient = code == 400 and TRANSIENT_400.search(str(err or body))
                    if isinstance(code, int) and 400 <= code < 500 and code not in (408, 429) and not transient:
                        raise RuntimeError(f"{self.who} error {code}: {msg}")
                    self.notes["transport_retries"] += 1
                    raise openai.InternalServerError(msg, response=raw.http_response, body=body)
            return raw, body
        if self.provider == "compat":                     # a wrong --base-url should not stall for half an hour
            raw, body = with_retries(request, RETRY_WAITS, self.budget.check)
        else:
            raw, body = with_retries(request, RETRY_WAITS_OPENROUTER, self.budget.check) if openrouter else with_retries(request)
        if "choices" not in body:                        # OpenRouter reports upstream failures in a 200 body
            raise openai.InternalServerError(str(body.get("error") or body)[:300], response=raw.http_response, body=body)
        u = body.get("usage") or {}
        if openrouter:
            u = normalise_usage(u)
        for k in ("prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens", "prompt_cache_write_tokens"):
            self.usage[k] += u.get(k) or 0
        self.usage["reasoning_tokens"] += (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        if self.provider == "compat":
            price = config.COMPAT["price"]
            if u.get("cost") is None and not body.get("usage") and any(price.values()):
                # no token counts: the cap could not count this call, so the run stops
                self.budget.halt("endpoint: the reply reports no token usage, so the spending cap cannot count its "
                                 "cost (use --price 0,0 for a free server)")
            c = u["cost"] if u.get("cost") is not None else cost_usd(self.model, u, price)
        else:
            c = u["cost"] if u.get("cost") is not None else cost_usd(self.model, u)
        self.cost += c
        self.budget.add(c)
        self.calls += 1
        if self.provider == "openrouter":
            fp = f"{body.get('provider') or '?'}:{body.get('model') or ''}"
        elif self.provider == "compat":
            fp = f"compat:{body.get('model') or ''}"
        else:
            fp = body.get("system_fingerprint") or ""
        self.served.add((body.get("model", ""), fp))
        self.budget.see_fingerprint(fp)

        choice = body["choices"][0]
        m = choice["message"]
        if openrouter:
            # long-context surcharges start at 100k (Anthropic Haiku) and 272k (OpenAI) prompt tokens
            self.notes["max_prompt_tokens"] = max(self.notes["max_prompt_tokens"], u.get("prompt_tokens") or 0)
            fr = str(choice.get("finish_reason"))
            self.notes["finish_reasons"][fr] = self.notes["finish_reasons"].get(fr, 0) + 1
            if m.get("refusal") or fr == "content_filter":
                self.notes["filtered"].append({"call": self.calls, "finish_reason": fr, "refusal": m.get("refusal"),
                                               "content": (m.get("content") or "")[:2000]})
                raise SubjectFiltered(f"{fr}: {(m.get('refusal') or m.get('content') or '')[:200]}")
            if _retry_empty and not (m.get("content") or "").strip() and not m.get("tool_calls") and fr != "length":
                self.notes["empty_retries"] += 1          # an empty reply is asked once more
                return self(messages, tools, _retry_empty=False)
        msg = {"role": "assistant", "content": m.get("content") or ""}
        if m.get("reasoning_content"):
            msg["reasoning_content"] = m["reasoning_content"]
        if m.get("reasoning_details"):                   # OpenRouter: opaque blocks, passed back unmodified
            msg["reasoning_details"] = m["reasoning_details"]
        if m.get("reasoning"):
            msg["reasoning"] = m["reasoning"]
        if m.get("tool_calls"):
            msg["tool_calls"] = [{"id": t["id"], "type": "function",
                                  "function": {"name": t["function"]["name"], "arguments": t["function"]["arguments"]}}
                                 for t in m["tool_calls"]]
        return {"message": msg, "finish_reason": choice.get("finish_reason")}
