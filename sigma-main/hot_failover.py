"""
hot_failover.py — Hot Failover & High-Availability for Nifty Edge AI

Provides active-node locking and heartbeat monitoring to ensure only one
bot instance is trading at any time, with automatic failover when the
active node stops responding.

Architecture:
  ┌─────────────┐     heartbeat file     ┌─────────────┐
  │  Node A     │ ──────────────────────▶│  /tmp/      │
  │ (ACTIVE)    │   writes ts every 30s  │  nifty_edge │
  └─────────────┘                        │  .heartbeat │
                                         └─────────────┘
  ┌─────────────┐                               ▲
  │  Node B     │ ─── watchdog polls ───────────┘
  │ (STANDBY)   │   if stale > 90s → take over
  └─────────────┘

Components:
  1. Active-Node Lock    — fcntl exclusive lock on nifty_edge_active.lock
                           Only one process can hold this at a time.
  2. Heartbeat Broadcast — active node writes timestamp every HEARTBEAT_INTERVAL_SEC.
  3. Watchdog Loop       — standby node polls heartbeat; takes over if stale.
  4. Cron Resurrection   — systemd/cron can restart this process; lock prevents
                           two live instances from trading simultaneously.

Setup Guide:
  1. Install on both primary and backup servers.
  2. Mount a shared filesystem (NFS / EFS / SMB) at FAILOVER_SHARED_DIR,
     OR use a single machine with two processes (for testing).
  3. Start both nodes with `python main.py --watch`.
     Only the first to acquire the lock will trade; the second stands by.
  4. If primary crashes, standby detects stale heartbeat within 90s and
     acquires the lock automatically, resuming the watch loop.
  5. (Optional) Add a cron entry to restart the process on reboot:
       @reboot cd /path/to/nifty_edge && python main.py --watch >> logs/bot.log 2>&1

Config (config.py):
  FAILOVER_ENABLED          = True
  FAILOVER_SHARED_DIR       = "/tmp"        # replace with shared mount in prod
  HEARTBEAT_INTERVAL_SEC    = 30            # how often active node writes heartbeat
  HEARTBEAT_STALE_SEC       = 90            # stale threshold — standby takes over after this
  WATCHDOG_POLL_SEC         = 15            # how often standby checks heartbeat

Usage:
  from hot_failover import start_heartbeat, stop_heartbeat, release_active_lock

  # In main() watch loop startup:
  if not acquire_active_lock():
      print("Another node is active — entering standby watchdog mode")
      run_watchdog()       # blocks until takeover
  start_heartbeat()        # begin broadcasting as active node

  # On graceful shutdown (KeyboardInterrupt):
  stop_heartbeat()
  release_active_lock()
"""

import fcntl
import logging
import os
import threading
import time
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Configuration defaults (overridden by config.py)
# ─────────────────────────────────────────────────────────────

def _cfg(key: str, default):
    try:
        import config
        return getattr(config, key, default)
    except ImportError:
        return default


def _shared_dir() -> str:
    d = _cfg("FAILOVER_SHARED_DIR", "/tmp")
    os.makedirs(d, exist_ok=True)
    return d


_LOCK_FILENAME      = "nifty_edge_active.lock"
_HEARTBEAT_FILENAME = "nifty_edge.heartbeat"

# ─────────────────────────────────────────────────────────────
# Module-level state
# ─────────────────────────────────────────────────────────────

_lock_fh:           Optional[object]  = None   # open file handle for active-node lock
_lock_acquired:     bool              = False
_heartbeat_thread:  Optional[threading.Thread] = None
_watchdog_thread:   Optional[threading.Thread] = None
_hb_stop_event:     threading.Event  = threading.Event()
_wd_stop_event:     threading.Event  = threading.Event()


# ─────────────────────────────────────────────────────────────
# Active-Node Lock
# ─────────────────────────────────────────────────────────────

def acquire_active_lock() -> bool:
    """
    Try to acquire the exclusive active-node lock.
    Returns True if this process is now the active node.
    Returns False if another process holds the lock (we are standby).

    The lock is non-blocking — if another node has it, we return immediately.
    """
    global _lock_fh, _lock_acquired

    if _lock_acquired:
        return True

    lock_path = os.path.join(_shared_dir(), _LOCK_FILENAME)
    try:
        fh = open(lock_path, "w")
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fh.write(f"pid={os.getpid()} host={_hostname()} ts={_now()}\n")
        fh.flush()
        _lock_fh       = fh
        _lock_acquired = True
        logger.info(f"✅ Active-node lock acquired (pid={os.getpid()})")
        return True
    except (IOError, OSError):
        _lock_acquired = False
        logger.info("🟡 Active-node lock held by another process — entering standby mode")
        return False


def release_active_lock():
    """
    Release the active-node lock. Call on graceful shutdown.
    This allows a standby node to pick up immediately.
    """
    global _lock_fh, _lock_acquired
    if _lock_fh:
        try:
            fcntl.flock(_lock_fh, fcntl.LOCK_UN)
            _lock_fh.close()
            lock_path = os.path.join(_shared_dir(), _LOCK_FILENAME)
            if os.path.exists(lock_path):
                os.remove(lock_path)
            logger.info("🔓 Active-node lock released")
        except Exception as e:
            logger.warning(f"Lock release error: {e}")
        finally:
            _lock_fh       = None
            _lock_acquired = False


# ─────────────────────────────────────────────────────────────
# Heartbeat Broadcast
# ─────────────────────────────────────────────────────────────

def _write_heartbeat():
    """Write current timestamp to shared heartbeat file."""
    hb_path = os.path.join(_shared_dir(), _HEARTBEAT_FILENAME)
    try:
        with open(hb_path, "w") as f:
            f.write(f"{time.time():.3f}\n")
    except Exception as e:
        logger.warning(f"Heartbeat write error: {e}")


def _heartbeat_loop(stop_event: threading.Event):
    interval = _cfg("HEARTBEAT_INTERVAL_SEC", 30)
    logger.info(f"💓 Heartbeat broadcaster started (interval={interval}s)")
    while not stop_event.is_set():
        _write_heartbeat()
        stop_event.wait(timeout=interval)
    logger.info("💓 Heartbeat broadcaster stopped")


def start_heartbeat():
    """
    Start the background thread that broadcasts heartbeats.
    Call this once the active-node lock has been acquired.
    """
    global _heartbeat_thread
    if _heartbeat_thread and _heartbeat_thread.is_alive():
        return

    _hb_stop_event.clear()
    _write_heartbeat()   # immediate first write
    _heartbeat_thread = threading.Thread(
        target=_heartbeat_loop,
        args=(_hb_stop_event,),
        name="FailoverHeartbeat",
        daemon=True,
    )
    _heartbeat_thread.start()


def stop_heartbeat():
    """Signal the heartbeat thread to stop. Call before release_active_lock()."""
    _hb_stop_event.set()
    if _heartbeat_thread:
        _heartbeat_thread.join(timeout=5)
    logger.info("💓 Heartbeat stopped")


# ─────────────────────────────────────────────────────────────
# Watchdog (Standby Node)
# ─────────────────────────────────────────────────────────────

def _read_heartbeat_age() -> Optional[float]:
    """
    Return how many seconds ago the active node last wrote a heartbeat.
    Returns None if the heartbeat file does not exist.
    """
    hb_path = os.path.join(_shared_dir(), _HEARTBEAT_FILENAME)
    try:
        with open(hb_path) as f:
            ts = float(f.read().strip())
        return time.time() - ts
    except Exception:
        return None


def _watchdog_loop(stop_event: threading.Event, on_takeover=None):
    """
    Poll the heartbeat file. If stale beyond HEARTBEAT_STALE_SEC, attempt
    to acquire the active-node lock and trigger on_takeover() callback.
    """
    poll_sec  = _cfg("WATCHDOG_POLL_SEC",    15)
    stale_sec = _cfg("HEARTBEAT_STALE_SEC",  90)

    logger.info(
        f"👀 Watchdog started (poll={poll_sec}s, stale_threshold={stale_sec}s)"
    )

    while not stop_event.is_set():
        age = _read_heartbeat_age()

        if age is None:
            logger.debug("Watchdog: no heartbeat file yet — active node not started?")
        elif age > stale_sec:
            logger.warning(
                f"🚨 Heartbeat STALE ({age:.0f}s > {stale_sec}s) — "
                f"attempting active-node takeover"
            )
            if acquire_active_lock():
                logger.info("🟢 Takeover successful — this node is now ACTIVE")
                start_heartbeat()
                if on_takeover:
                    try:
                        on_takeover()
                    except Exception as e:
                        logger.error(f"Takeover callback error: {e}")
                stop_event.set()   # exit watchdog; we are now active
                return
            else:
                logger.info("Takeover failed — another standby beat us to it")
        else:
            logger.debug(f"Watchdog: heartbeat fresh ({age:.0f}s ago)")

        stop_event.wait(timeout=poll_sec)

    logger.info("👀 Watchdog stopped")


def run_watchdog(on_takeover=None, blocking: bool = True) -> Optional[threading.Thread]:
    """
    Start the standby watchdog.

    Args:
        on_takeover : callable() — invoked when this node becomes active.
                      Typically this should restart the main watch loop.
        blocking    : if True, blocks until takeover or stop. If False,
                      runs in a daemon thread and returns the Thread.

    Returns Thread if blocking=False, else None.
    """
    global _watchdog_thread
    _wd_stop_event.clear()

    if blocking:
        _watchdog_loop(_wd_stop_event, on_takeover)
        return None
    else:
        _watchdog_thread = threading.Thread(
            target=_watchdog_loop,
            args=(_wd_stop_event, on_takeover),
            name="FailoverWatchdog",
            daemon=True,
        )
        _watchdog_thread.start()
        return _watchdog_thread


def stop_watchdog():
    """Signal the watchdog thread to stop."""
    _wd_stop_event.set()
    if _watchdog_thread:
        _watchdog_thread.join(timeout=5)


# ─────────────────────────────────────────────────────────────
# Status
# ─────────────────────────────────────────────────────────────

def failover_status() -> dict:
    """Return a status snapshot for health checks and logging."""
    age = _read_heartbeat_age()
    return {
        "is_active":       _lock_acquired,
        "pid":             os.getpid(),
        "hostname":        _hostname(),
        "heartbeat_age_s": round(age, 1) if age is not None else None,
        "hb_broadcasting": _heartbeat_thread is not None and _heartbeat_thread.is_alive(),
        "watchdog_running": _watchdog_thread is not None and _watchdog_thread.is_alive(),
        "shared_dir":      _shared_dir(),
    }


# ─────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────

def _hostname() -> str:
    try:
        import socket
        return socket.gethostname()
    except Exception:
        return "unknown"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")
