"""Run the bot inside the Google AI Studio free tier.

Free-tier quotas are small and per model (December 2026: the Flash models
allow 5 requests/minute and 20/day, Flash-Lite 15/minute and 500/day), and
the API often answers 503 under load. `PacedGeminiLlm` keeps the bot inside
those limits:

* requests to each model are spaced out (one global queue per model),
* 429 "per minute" and 503 errors wait and retry,
* when a model's daily quota is spent the call moves to the next model in
  the chain for the rest of the run,
* a search-grounded call that fails for another reason is retried once
  without the search tool.
"""

import asyncio
import logging
import os
import re
import time

from forecasting_tools import GeneralLlm
from litellm import acompletion

logger = logging.getLogger(__name__)

STRONG_MODELS = [
    m.strip()
    for m in (os.getenv("GEMINI_MODEL") or "gemini-3.8-flash,gemini-3.6-flash").split(",")
    if m.strip()
]
LITE_MODEL = os.getenv("GEMINI_LITE_MODEL") or "gemini-3.5-flash-lite"

# Seconds between requests to one model (kept under the per-minute limit).
MIN_INTERVAL = {"lite": 5.0, "strong": 13.0}
MAX_TRIES_PER_MODEL = 4

_next_free_at: dict[str, float] = {}
_locks: dict[str, asyncio.Lock] = {}
_spent_for_today: set[str] = set()


def _is_lite(model: str) -> bool:
    return "lite" in model


async def _wait_for_turn(model: str) -> None:
    lock = _locks.setdefault(model, asyncio.Lock())
    async with lock:
        now = time.monotonic()
        wait = _next_free_at.get(model, 0.0) - now
        if wait > 0:
            await asyncio.sleep(wait)
        interval = MIN_INTERVAL["lite" if _is_lite(model) else "strong"]
        _next_free_at[model] = time.monotonic() + interval


def _retry_delay(message: str, attempt: int) -> float:
    match = re.search(r"retry in ([0-9.]+)s", message)
    if match:
        return min(float(match.group(1)) + 2.0, 70.0)
    return min(15.0 * (attempt + 1), 60.0)


def _daily_quota_spent(message: str) -> bool:
    lowered = message.lower()
    return "perday" in lowered or "per day" in lowered or "requests_per_day" in lowered


def _is_rate_or_load_error(message: str) -> bool:
    return any(k in message for k in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE"))


class PacedGeminiLlm(GeneralLlm):
    """GeneralLlm that walks a chain of Gemini models within free-tier limits."""

    def __init__(self, models: list[str], **kwargs) -> None:
        super().__init__(model=f"gemini/{models[0]}", **kwargs)
        self._chain = [f"gemini/{m}" for m in models]

    async def _call_litellm(self, prompt):
        last_error: Exception | None = None
        for model in self._chain:
            if model in _spent_for_today:
                continue
            kwargs = dict(self.litellm_kwargs)
            kwargs["model"] = model
            for attempt in range(MAX_TRIES_PER_MODEL):
                await _wait_for_turn(model)
                try:
                    return await acompletion(
                        messages=self.model_input_to_message(prompt), **kwargs
                    )
                except Exception as error:  # noqa: BLE001 - classified below
                    last_error = error
                    message = str(error)
                    logger.warning(f"{model}: call failed: {message[:300]}")
                    unexplained_limit = (
                        "RESOURCE_EXHAUSTED" in message
                        and "Quota exceeded for metric" not in message
                    )
                    if "tools" in kwargs and (
                        unexplained_limit or not _is_rate_or_load_error(message)
                    ):
                        # The free tier refuses search grounding with a bare 429.
                        logger.warning(f"{model}: grounded call refused, retrying without search")
                        kwargs.pop("tools")
                    elif "429" in message or "RESOURCE_EXHAUSTED" in message:
                        if _daily_quota_spent(message):
                            logger.warning(f"{model}: daily free quota spent, moving on")
                            _spent_for_today.add(model)
                            break
                        await asyncio.sleep(_retry_delay(message, attempt))
                    elif "503" in message or "UNAVAILABLE" in message:
                        await asyncio.sleep(_retry_delay("", attempt))
                    elif "Timeout" in message or "timed out" in message:
                        if model == self._chain[-1]:
                            raise
                        logger.warning(f"{model}: timed out, falling back")
                        break
                    else:
                        raise
            else:
                # Still rate limited after every try: treat like a spent model
                # if another model can take over.
                if model != self._chain[-1]:
                    logger.warning(f"{model}: still limited, falling back")
        assert last_error is not None, "No Gemini model available"
        raise last_error


def build_llms() -> dict[str, GeneralLlm]:
    """Strong models make the forecast; Flash-Lite does research and parsing."""
    common = dict(temperature=0.3, timeout=120, allowed_tries=1)
    lite = PacedGeminiLlm([LITE_MODEL], **common)
    # The free tier refuses search grounding; main.py feeds the researcher
    # headlines from news_rss instead.
    researcher = PacedGeminiLlm([LITE_MODEL], **common)
    forecaster = PacedGeminiLlm([*STRONG_MODELS, LITE_MODEL], **common)
    return {
        "default": forecaster,
        "summarizer": lite,
        "researcher": researcher,
        "parser": lite,
    }
