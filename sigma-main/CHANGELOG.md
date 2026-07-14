# NIFTY EDGE — Changelog

## v36 (July 2026)

### 🐛 Bug Fixes

**BUG-5 [CRITICAL] — execution_engine.py: Three functions accidentally dropped in v35 refactor**
- `eod_position_sweep()`, `smart_route()`, and `print_fill_quality_report()` were removed during v35 consolidation.
- `main.py` imports all three at line 90 — system crashed with `ImportError` on every startup in v35.
- **Fix:** Restored all three functions at end of `execution_engine.py`. Logic preserved exactly from v33.

**BUG-6 [HIGH] — twap_engine.py: Missing `run_twap()` adapter**
- `smart_route()` calls `from twap_engine import run_twap`, but `twap_engine` only defined `execute_twap()` returning a `TWAPResult` dataclass.
- Import failed; even if patched, return type was incompatible (`smart_route` expects a `dict`).
- **Fix:** Added `run_twap()` adapter to `twap_engine.py`. Wraps `execute_twap()` and converts `TWAPResult` → `dict` with keys: `ok`, `fill_price`, `filled_qty`, `order_id`, `method`.

**BUG-7 [HIGH] — data_engine.py: Missing `get_adv()` function**
- `smart_route()` imports `get_adv()` from `data_engine` to decide whether order size warrants TWAP routing.
- Function did not exist — `ImportError` on first call to `smart_route()` with a large order.
- **Fix:** Added `get_adv(symbol, lookback_days=20)` to `data_engine.py`. Fetches historical OHLCV from `get_historical()`, averages volume over `lookback_days`. Falls back to live quote volume field. 1-hour in-memory cache (keyed by symbol) avoids repeated API calls.

**BUG-8 [MEDIUM] — locks/, models/, sebi_reports/: Missing runtime directories in git**
- All three directories are required at runtime but absent from the git repository (git does not track empty directories).
- Effects:
  - `locks/`: code auto-creates it at import time (`os.makedirs(..., exist_ok=True)`) but developers cloning the repo don't know it exists or what it's for.
  - `models/`: `ml_model.py` calls `MODEL_DIR.mkdir(exist_ok=True)` — same issue. Developers assume models are stored elsewhere, leading to path misconfiguration.
  - `sebi_reports/`: silently created but untracked; report files appear as untracked changes in git.
- **Fix:** Added `.gitkeep` placeholder files to all three directories with detailed inline documentation (purpose, runtime contents, why it must exist). Updated `.gitignore` with negation patterns (`locks/*`, `!locks/.gitkeep`) to track placeholders while still ignoring runtime artifacts (`.lock` files, trained model binaries, report CSVs).

### 📄 Documentation
- LLD updated to v36: Bug fix table expanded with BUG-5 through BUG-8. File layout section updated to show `.gitkeep` files. Added Section 13 (ELI5 — How It Works Explained to a Child) and Section 14 (Pros & Cons vs Best-in-Class Systems).

### ✅ Verified Fixes Inherited from v35
- BUG-1: `TrailingStop` Pydantic v2 field ordering — confirmed correct in v36
- BUG-2: `run_scan_pipeline()` module-level wrapper — confirmed present in v36
- BUG-4: `_load_nse_holidays()` implementation — confirmed present in v36

---

## v35 (July 2026)
- Merged v33 architectural guardrails + v34 charge fixes
- Fixed BUG-1: TrailingStop Pydantic v2 field ordering
- Fixed BUG-2: Added `run_scan_pipeline()` wrapper
- Documented BUG-3: MWPL gap (static ban list only)

## v34 (July 2026)
- Corrected NSE charge model: CNC vs MIS STT split (0.1% vs 0.025%), revised exchange charge (0.00297%), stamp duty split by product type
- `calculate_charges()` in `portfolio.py` made CNC-only; raises `ValueError` for MIS

## v33 (July 2026)
- Added v33 guardrails: no end-to-end policy learning, no impact feedback, no microstructure alpha
- Feature injection guard in `ml_features.extract_features()`
- LOB-derived signals restricted to execution context only
