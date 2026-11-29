"""Diagnose OpenRouter 401s without ever printing the API key.

Prints only describe_key() flags, environment presence flags, and the
status/message returned by the `/api/v1/key` preflight endpoint.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

from rag_agent_app.diagnostics import describe_env, describe_key, preflight_openrouter


def main() -> int:
    load_dotenv()
    import os

    raw = os.getenv("OPENROUTER_API_KEY")
    print("environment:", describe_env())
    print("key_flags:", describe_key(raw))

    code, message = preflight_openrouter(raw or "")
    print("preflight:", {"status_code": code, "message": message})
    if code == 200:
        print("diagnosis: key accepted by OpenRouter")
    elif code == 401:
        print(
            "diagnosis: OpenRouter rejected the key. Confirm it starts with 'sk-or-', "
            "has no quotes/bearer prefix/internal whitespace, and was copied from "
            "https://openrouter.ai/keys (not a different provider)."
        )
    elif code == 402:
        print("diagnosis: key is valid but the account or model requires credits.")
    elif code == 404:
        print("diagnosis: endpoint unavailable; check the base URL and model id.")
    elif code == 429:
        print("diagnosis: rate limited; wait and retry.")
    else:
        print("diagnosis: see preflight message above.")
    return 0 if code == 200 else 1


if __name__ == "__main__":
    raise SystemExit(main())
