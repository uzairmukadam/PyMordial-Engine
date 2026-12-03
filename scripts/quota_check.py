"""OpenRouter API quota checker for PyMordial LLM usage monitoring.

Reads the OpenRouter API key from the ``OPENROUTER_API_KEY`` environment
variable and queries the OpenRouter key endpoint to report remaining quota.

Usage::

    OPENROUTER_API_KEY=sk-or-... python scripts/quota_check.py
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

OPENROUTER_KEY_URL = "https://openrouter.ai/api/v1/key"


def fetch_quota(api_key: str) -> dict:
    """Fetch quota information from the OpenRouter API key endpoint."""
    req = urllib.request.Request(
        OPENROUTER_KEY_URL,
        headers={"Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data


def main() -> int:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("ERROR: OPENROUTER_API_KEY environment variable is not set.", file=sys.stderr)
        print("Set it to your OpenRouter API key and re-run.", file=sys.stderr)
        return 2

    try:
        data = fetch_quota(api_key)
    except urllib.error.HTTPError as exc:
        print(f"ERROR: OpenRouter API returned HTTP {exc.code}: {exc.read().decode()}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - report network errors cleanly
        print(f"ERROR: Failed to query OpenRouter quota: {exc}", file=sys.stderr)
        return 1

    # OpenRouter key response shape (may vary by API version):
    # {
    #   "data": {
    #     "limit": 20.0,
    #     "usage": 3.14,
    #     "is_free_tier": true,
    #     ...
    #   }
    # }
    key_data = data.get("data", data) if isinstance(data, dict) else {}
    limit = key_data.get("limit")
    usage = key_data.get("usage")
    is_free_tier = key_data.get("is_free_tier")

    if limit is not None and usage is not None:
        remaining = max(0.0, float(limit) - float(usage))
        pct = (remaining / float(limit) * 100.0) if float(limit) > 0 else 0.0
        print("OpenRouter Quota:")
        print(f"  Limit:   {float(limit):.2f}")
        print(f"  Usage:   {float(usage):.2f}")
        print(f"  Remaining: {remaining:.2f} ({pct:.1f}%)")
        if is_free_tier is not None:
            print(f"  Free tier: {is_free_tier}")
    else:
        print(json.dumps(data, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
