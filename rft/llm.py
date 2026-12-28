"""Gemini client with a simple rate limiter and retries (free-tier friendly)."""

from __future__ import annotations

import time

from rft.config import gemini_key, settings


def _daily_quota(exc) -> str | None:
    """'<quota id> limit N' if the error is a used-up per-DAY quota (retrying won't help)."""
    if getattr(exc, "code", None) != 429 or not isinstance(exc.details, dict):
        return None
    for item in exc.details.get("error", {}).get("details", []):
        for v in item.get("violations", []) if "QuotaFailure" in item.get("@type", "") else []:
            if "PerDay" in v.get("quotaId", ""):
                return f"{v['quotaId']}, limit {v.get('quotaValue')}"
    return None


class Gemini:
    def __init__(self, model: str | None = None) -> None:
        from google import genai

        cfg = settings().get("gemini", {})
        self.client = genai.Client(api_key=gemini_key())
        self.model = model or cfg.get("model", "gemini-3.5-flash")
        self.interval = 60.0 / max(int(cfg.get("requests_per_minute", 10)), 1)
        # Gemini 3 "thinking" level. "minimal" (as in Agent Nexus) cuts each call from ~50 s
        # to a few seconds; writing and grading short texts doesn't need long reasoning.
        self.thinking = cfg.get("thinking_level", "minimal")
        self._last = 0.0
        self.calls = 0

    def _call(self, prompt: str, config, retries: int = 6):
        from google.genai import errors

        for attempt in range(retries):
            wait = self._last + self.interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                self.calls += 1
                return self.client.models.generate_content(model=self.model, contents=prompt,
                                                           config=config)
            except errors.APIError as exc:
                quota = _daily_quota(exc)
                if quota:
                    raise SystemExit(f"Daily quota used up for {self.model} ({quota}). "
                                     "Progress is saved; re-run after the reset "
                                     "(midnight Pacific time) or use another model.") from exc
                if attempt == retries - 1:
                    raise
                delay = min(90, 10 * 2**attempt)
                print(f"  retry in {delay}s: {str(exc)[:160]}")
                time.sleep(delay)
        raise RuntimeError("unreachable")

    def _thinking(self):
        from google.genai import types

        return types.ThinkingConfig(thinking_level=self.thinking) if self.thinking else None

    def json(self, prompt: str, schema, temperature: float = 0.0):
        """Structured output: returns an instance of `schema` (a pydantic model or list of one)."""
        from google.genai import types

        config = types.GenerateContentConfig(temperature=temperature,
                                             response_mime_type="application/json",
                                             response_schema=schema,
                                             thinking_config=self._thinking())
        for attempt in range(3):
            resp = self._call(prompt, config)
            if resp.parsed is not None:
                return resp.parsed
            print(f"  unparsed reply, retrying: {(resp.text or '')[:120]}")
        raise ValueError("model did not return valid JSON")

    def text(self, prompt: str, temperature: float = 0.0) -> str:
        from google.genai import types

        resp = self._call(prompt, types.GenerateContentConfig(temperature=temperature,
                                                              thinking_config=self._thinking()))
        return (resp.text or "").strip()
