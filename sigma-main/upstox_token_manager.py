"""
upstox_token_manager.py — Daily Upstox OAuth token refresh

Upstox uses standard OAuth 2.0 Authorization Code flow.
A fresh access_token must be obtained each day (tokens expire at 3:30 AM IST).

Usage:
  python main.py --upstox-login      # interactive login (recommended)
  python upstox_token_manager.py     # standalone

Flow:
  1. Opens Upstox authorization URL in your browser
  2. You log in → Upstox redirects to UPSTOX_REDIRECT_URL?code=<auth_code>
  3. Paste the full redirect URL (or just the 'code' value)
  4. Bot exchanges code for access_token via Upstox token endpoint
  5. Token saved to upstox_token.json and loaded into config + env

The saved token is auto-loaded at next startup if still valid (same calendar day).
"""

import hashlib
import json
import logging
import os
import webbrowser
from datetime import datetime, date
from pathlib import Path
from typing import Optional

import requests

import config

logger = logging.getLogger(__name__)

TOKEN_FILE = "upstox_token.json"
_TOKEN_URL = "https://api.upstox.com/v2/login/authorization/token"
_AUTH_URL  = "https://api.upstox.com/v2/login/authorization/dialog"


# ─────────────────────────────────────────────────────────────
# Token Persistence
# ─────────────────────────────────────────────────────────────

def save_token(access_token: str) -> None:
    data = {
        "access_token": access_token,
        "saved_at":     datetime.now().isoformat(),
        "valid_date":   date.today().isoformat(),
    }
    with open(TOKEN_FILE, "w") as f:
        json.dump(data, f, indent=2)
    os.environ["UPSTOX_ACCESS_TOKEN"] = access_token
    config.UPSTOX_ACCESS_TOKEN = access_token
    logger.info(f"Upstox token saved to {TOKEN_FILE}")


def load_token() -> Optional[str]:
    """
    Load a saved Upstox token if it was obtained today.
    Returns the token string, or None if absent / stale.
    """
    p = Path(TOKEN_FILE)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text())
        if data.get("valid_date") != date.today().isoformat():
            logger.debug("Upstox token is from a previous day — need fresh login")
            return None
        token = data.get("access_token", "")
        if token:
            os.environ["UPSTOX_ACCESS_TOKEN"] = token
            config.UPSTOX_ACCESS_TOKEN = token
            logger.info("Upstox token loaded from file (still valid today)")
        return token or None
    except Exception as e:
        logger.warning(f"Could not load Upstox token file: {e}")
        return None


# ─────────────────────────────────────────────────────────────
# OAuth Exchange
# ─────────────────────────────────────────────────────────────

def _exchange_code(auth_code: str) -> Optional[str]:
    """Exchange authorization code for access token via Upstox token endpoint."""
    try:
        resp = requests.post(
            _TOKEN_URL,
            headers={"Content-Type": "application/x-www-form-urlencoded",
                     "Accept": "application/json"},
            data={
                "code":          auth_code.strip(),
                "client_id":     config.UPSTOX_API_KEY,
                "client_secret": config.UPSTOX_API_SECRET,
                "redirect_uri":  config.UPSTOX_REDIRECT_URL,
                "grant_type":    "authorization_code",
            },
            timeout=15,
        )
        resp.raise_for_status()
        j = resp.json()
        token = j.get("access_token")
        if not token:
            logger.error(f"Upstox token response missing access_token: {j}")
            return None
        return token
    except requests.HTTPError as e:
        logger.error(f"Upstox token exchange failed: {e} — {e.response.text}")
        return None
    except Exception as e:
        logger.error(f"Upstox token exchange error: {e}")
        return None


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────

def ensure_upstox_token() -> bool:
    """
    Ensure a valid Upstox access token is set in config and env.

    1. Try loading today's saved token from upstox_token.json.
    2. If absent/stale, check UPSTOX_ACCESS_TOKEN env var (set externally).
    3. If still missing, return False — caller should trigger --upstox-login.

    Returns True if token is available, False otherwise.
    """
    # Already set in config (e.g. passed via env var at startup)
    if config.UPSTOX_ACCESS_TOKEN and config.UPSTOX_ACCESS_TOKEN not in (
        "", "your_upstox_access_token_here"
    ):
        return True

    # Try loading from disk
    if load_token():
        return True

    # Not available
    return False


def interactive_login() -> bool:
    """
    Interactive OAuth flow for Upstox.
    Opens browser → user logs in → paste redirect URL → token saved.
    Returns True on success.
    """
    if config.UPSTOX_API_KEY in ("", "your_upstox_api_key_here"):
        print("❌ UPSTOX_API_KEY not set in config.py / environment.")
        print("   Get your key at: https://account.upstox.com/developer/apps")
        return False

    auth_url = (
        f"{_AUTH_URL}"
        f"?response_type=code"
        f"&client_id={config.UPSTOX_API_KEY}"
        f"&redirect_uri={config.UPSTOX_REDIRECT_URL}"
    )

    print("\n" + "─" * 60)
    print("  UPSTOX LOGIN — Daily Token Refresh")
    print("─" * 60)
    print(f"\n🔑 Opening Upstox authorization URL:\n   {auth_url}\n")
    webbrowser.open(auth_url)

    print("After you log in, Upstox redirects to:")
    print(f"   {config.UPSTOX_REDIRECT_URL}?code=<auth_code>\n")
    print("Copy either:")
    print("  (a) The full redirect URL, OR")
    print("  (b) Just the 'code' value from the URL\n")

    raw = input("Paste here: ").strip()
    if not raw:
        print("Nothing entered. Aborting.")
        return False

    # Accept full URL or bare code
    if "code=" in raw:
        auth_code = raw.split("code=")[-1].split("&")[0].strip()
    else:
        auth_code = raw

    if not auth_code:
        print("❌ Could not extract authorization code.")
        return False

    print(f"\n⏳ Exchanging authorization code for access token…")
    token = _exchange_code(auth_code)

    if not token:
        print("❌ Token exchange failed. Check logs for details.")
        return False

    save_token(token)
    print(f"\n✅ Upstox login successful!")
    print(f"   Token saved to: {TOKEN_FILE}")
    print(f"   Valid for: today ({date.today().isoformat()})\n")
    print("   You can also set it as an env var for CI/CD:")
    print(f"   export UPSTOX_ACCESS_TOKEN={token}\n")
    return True


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ok = interactive_login()
    if not ok:
        raise SystemExit(1)
