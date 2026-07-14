"""
token_manager.py — Autonomous daily Kite token refresh

The Problem:
  Zerodha requires a fresh access_token every day via a browser login.
  This normally requires manual intervention each morning.

The Solution (two options):

OPTION A — Selenium auto-login (fully autonomous, requires Chrome):
  Automatically opens Kite login, fills credentials, grabs token.
  Requires: pip install selenium  +  chromedriver installed

OPTION B — Email/SMS request token (semi-autonomous):
  Bot emails you a login link each morning. You click it, token is saved.
  No browser automation needed.

OPTION C — Systemd/cron reminder (simplest):
  Cron job reminds you at 8:50 AM to run `python main.py --login`.
  Not autonomous but reliable.

Usage:
  python token_manager.py --auto     # Option A: Selenium auto-login
  python token_manager.py --status   # Check if current token is valid
  python token_manager.py --cron     # Print cron job setup instructions
"""

import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

try:
    from alerts import alert_login_failed, alert_health_check
except ImportError:
    def alert_login_failed(*a, **k): pass
    def alert_health_check(*a, **k): pass

TOKEN_FILE = "kite_token.json"


# ─────────────────────────────────────────────────────────────
# Token Persistence
# ─────────────────────────────────────────────────────────────

def save_token(access_token: str):
    data = {
        "access_token": access_token,
        "saved_at":     datetime.now().isoformat(),
        "valid_for":    "today",
    }
    with open(TOKEN_FILE, "w") as f:
        json.dump(data, f, indent=2)
    # Also set env var for current process
    os.environ["KITE_ACCESS_TOKEN"] = access_token
    logger.info(f"Token saved to {TOKEN_FILE}")


def load_token() -> str | None:
    """Load token if it was saved today."""
    if not Path(TOKEN_FILE).exists():
        return None
    try:
        with open(TOKEN_FILE) as f:
            data = json.load(f)
        saved_at = datetime.fromisoformat(data["saved_at"])
        # Token is valid only for the calendar day it was issued
        if saved_at.date() == datetime.now().date():
            return data.get("access_token")
        logger.info("Saved token is from a previous day — needs refresh")
        return None
    except Exception as e:
        logger.warning(f"Could not load token: {e}")
        return None


def is_token_valid() -> bool:
    """Check if current token works by calling a lightweight Kite endpoint."""
    token = load_token() or os.getenv("KITE_ACCESS_TOKEN", "")
    if not token:
        return False
    try:
        import config
        from kiteconnect import KiteConnect
        kite = KiteConnect(api_key=config.KITE_API_KEY)
        kite.set_access_token(token)
        kite.profile()   # lightweight call
        os.environ["KITE_ACCESS_TOKEN"] = token
        return True
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────
# Option A — Selenium Auto-Login
# ─────────────────────────────────────────────────────────────

def auto_login_selenium() -> str | None:
    """
    Fully autonomous login using Selenium.
    Requires: pip install selenium
    And chromedriver matching your Chrome version.
    Credentials read from env: KITE_USER_ID, KITE_PASSWORD, KITE_TOTP_SECRET
    """
    try:
        from selenium import webdriver
        from selenium.webdriver.common.by import By
        from selenium.webdriver.support.ui import WebDriverWait
        from selenium.webdriver.support import expected_conditions as EC
        from selenium.webdriver.chrome.options import Options
        import pyotp
    except ImportError:
        print("❌ Selenium not installed. Run: pip install selenium pyotp")
        return None

    user_id  = os.getenv("KITE_USER_ID", "")
    password = os.getenv("KITE_PASSWORD", "")
    totp_key = os.getenv("KITE_TOTP_SECRET", "")   # base32 TOTP secret from Zerodha 2FA setup

    if not all([user_id, password, totp_key]):
        print("❌ Set env vars: KITE_USER_ID, KITE_PASSWORD, KITE_TOTP_SECRET")
        return None

    import config
    from kiteconnect import KiteConnect

    options = Options()
    options.add_argument("--headless")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")

    driver = webdriver.Chrome(options=options)
    wait   = WebDriverWait(driver, 20)

    try:
        kite      = KiteConnect(api_key=config.KITE_API_KEY)
        login_url = kite.login_url()

        print(f"🤖 Opening Kite login (headless)...")
        driver.get(login_url)

        # Fill user ID
        wait.until(EC.presence_of_element_located((By.ID, "userid"))).send_keys(user_id)
        driver.find_element(By.ID, "password").send_keys(password)
        driver.find_element(By.XPATH, "//button[@type='submit']").click()

        # TOTP 2FA
        time.sleep(2)
        totp = pyotp.TOTP(totp_key).now()
        wait.until(EC.presence_of_element_located((By.ID, "totp"))).send_keys(totp)
        driver.find_element(By.XPATH, "//button[@type='submit']").click()

        # Wait for redirect and grab request_token from URL
        time.sleep(3)
        current_url = driver.current_url
        if "request_token=" not in current_url:
            print(f"❌ Login redirect not found. URL: {current_url}")
            return None

        request_token = current_url.split("request_token=")[1].split("&")[0]
        print(f"✅ Got request token: {request_token[:8]}...")

        # Exchange for access token
        data = kite.generate_session(request_token, api_secret=config.KITE_API_SECRET)
        access_token = data["access_token"]
        save_token(access_token)
        print(f"✅ Access token saved.")
        return access_token

    except Exception as e:
        print(f"❌ Auto-login failed: {e}")
        alert_login_failed("Selenium")
        return None
    finally:
        driver.quit()


# ─────────────────────────────────────────────────────────────
# Ensure token before running — call this from main.py
# ─────────────────────────────────────────────────────────────

def ensure_token(auto: bool = False) -> bool:
    """
    Returns True if a valid token is available.
    If auto=True and token is missing/expired, tries Selenium auto-login.
    Call this at the start of main.py before any Kite API calls.
    """
    # Check env var first
    if os.getenv("KITE_ACCESS_TOKEN"):
        if is_token_valid():
            print("✅ Kite token valid (from env)")
            alert_health_check("OK", "Kite token valid (env)")
            return True

    # Try loading from file
    token = load_token()
    if token:
        os.environ["KITE_ACCESS_TOKEN"] = token
        if is_token_valid():
            print("✅ Kite token valid (from file)")
            return True

    print("⚠️  No valid Kite token found.")

    if auto:
        print("🤖 Attempting Selenium auto-login...")
        token = auto_login_selenium()
        if token:
            return True
        print("❌ Auto-login failed.")

    alert_login_failed("manual")
    print("\nRun:  python main.py --login\nOr set up Selenium auto-login (see token_manager.py)\n")
    return False


# ─────────────────────────────────────────────────────────────
# Cron Setup Instructions
# ─────────────────────────────────────────────────────────────

def print_cron_instructions():
    script_path = Path(__file__).parent.absolute() / "main.py"
    print("""
─────────────────────────────────────────────
CRON / AUTOMATION OPTIONS
─────────────────────────────────────────────

OPTION 1: Selenium auto-login (zero daily manual steps)
  Install: pip install selenium pyotp
  Set env:
    export KITE_USER_ID="your_zerodha_id"
    export KITE_PASSWORD="your_password"
    export KITE_TOTP_SECRET="your_base32_totp_key"  # from Zerodha TOTP setup
  Run:
    python token_manager.py --auto
  Add to crontab (runs at 8:50 AM every weekday):
    50 8 * * 1-5 cd /path/to/nifty_edge && python token_manager.py --auto

OPTION 2: Cron reminder email (semi-manual)
  Add to crontab:
    50 8 * * 1-5 echo "Run: python main.py --login" | mail -s "Kite Login Needed" you@email.com

OPTION 3: Systemd service (keeps bot running, restarts after login)
  See: https://developers.kite.trade/docs/connect#session

─────────────────────────────────────────────
FULL AUTO CRON (with Selenium):
─────────────────────────────────────────────
""")
    print(f"  50 8  * * 1-5  cd {script_path.parent} && python token_manager.py --auto >> logs/token.log 2>&1")
    print(f"  15 9  * * 1-5  cd {script_path.parent} && python main.py --watch >> logs/bot.log 2>&1 &")
    print(f"  35 15 * * 1-5  pkill -f 'main.py --watch'   # kill after market close\n")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description="Kite Token Manager")
    parser.add_argument("--auto",   action="store_true", help="Selenium auto-login")
    parser.add_argument("--status", action="store_true", help="Check token validity")
    parser.add_argument("--cron",   action="store_true", help="Show cron setup instructions")
    args = parser.parse_args()

    if args.status:
        valid = is_token_valid()
        print(f"Token status: {'✅ VALID' if valid else '❌ INVALID / MISSING'}")
    elif args.auto:
        success = auto_login_selenium()
        sys.exit(0 if success else 1)
    elif args.cron:
        print_cron_instructions()
    else:
        parser.print_help()
