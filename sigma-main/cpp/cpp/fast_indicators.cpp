/*
 * fast_indicators.cpp — NIFTY EDGE v30: C++ Indicator Kernels
 *
 * Implements the hot-path indicator computations that dominate
 * extract_features() latency when called 500× per scan cycle.
 *
 * Kernels:
 *   adx_di     — Wilder's ADX + DI+/DI- (O(N) with RMA)
 *   rsi        — Wilder's RSI via EWM (O(N))
 *   obv_slope  — On-Balance Volume + linear slope (O(N))
 *   ema        — Exponential Moving Average (O(N))
 *   vwap_curve — Volume fraction weights with d1 + d2 derivatives
 *   nnls_2col  — 2-column Non-Negative Least Squares for impact calibration
 *
 * Build:
 *   cd cpp && python3 setup.py build_ext --inplace
 *   # produces: fast_indicators.cpython-312-x86_64-linux-gnu.so
 *
 * Python usage:
 *   import fast_indicators as fi
 *   adx, dip, dim = fi.adx_di(high, low, close, period=14)
 *   rsi_val      = fi.rsi(close, period=14)
 *   obv_sl       = fi.obv_slope(close, volume, n=10)
 *   ema_val      = fi.ema(close, span=20)
 *   fractions    = fi.vwap_curve(curve, start_idx, n_slices, interval_min,
 *                                d1_weight, d2_weight, min_slice_pct)
 *   c_t, c_p     = fi.nnls_2col(model_temp, model_perm, realized)
 *
 * All arrays are passed as Python lists or numpy arrays (double).
 * Returns Python floats / lists of floats.
 * All error paths return safe defaults — never raises on bad input.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cmath>
#include <vector>
#include <numeric>
#include <algorithm>
#include <cassert>
#include <stdexcept>

// ─── Helper: extract C vector from Python sequence ────────────────────────

static std::vector<double> seq_to_vec(PyObject* obj, const char* name) {
    std::vector<double> v;
    PyObject* seq = PySequence_Fast(obj, name);
    if (!seq) { PyErr_Clear(); return v; }
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    v.reserve(n);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PySequence_Fast_GET_ITEM(seq, i);
        double val = PyFloat_AsDouble(item);
        if (val == -1.0 && PyErr_Occurred()) { PyErr_Clear(); val = 0.0; }
        v.push_back(val);
    }
    Py_DECREF(seq);
    return v;
}

// ─── Wilder's Running Moving Average (RMA) ────────────────────────────────
// RMA[i] = RMA[i-1] × (1 - 1/period) + x[i] × (1/period)
// Seed: sum of first `period` values.

static std::vector<double> rma(const std::vector<double>& x, int period) {
    int n = (int)x.size();
    std::vector<double> out(n, 0.0);
    if (n < period || period <= 0) return out;

    double seed = 0.0;
    for (int i = 1; i <= period && i < n; ++i) seed += x[i];
    out[period] = seed;

    double alpha = 1.0 / (double)period;
    for (int i = period + 1; i < n; ++i)
        out[i] = out[i-1] * (1.0 - alpha) + x[i] * alpha;
    return out;
}

// ─────────────────────────────────────────────────────────────────────────────
// fi.adx_di(high, low, close, period=14)
// Returns (adx/100, di+/100, di-/100) — all in [0, 1]
// ─────────────────────────────────────────────────────────────────────────────

static PyObject* py_adx_di(PyObject* self, PyObject* args, PyObject* kwargs) {
    PyObject *ph, *pl, *pc;
    int period = 14;
    static const char* kwlist[] = {"high", "low", "close", "period", nullptr};

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOO|i",
            const_cast<char**>(kwlist), &ph, &pl, &pc, &period))
        return nullptr;

    auto h = seq_to_vec(ph, "high");
    auto l = seq_to_vec(pl, "low");
    auto c = seq_to_vec(pc, "close");
    int n = (int)std::min({h.size(), l.size(), c.size()});

    // Minimum bars: period * 2 + 1 (matches Python fix in v11)
    if (n < period * 2 + 1 || period <= 0) {
        return Py_BuildValue("(ddd)", 0.2, 0.2, 0.2);
    }

    std::vector<double> tr(n, 0.0), dp(n, 0.0), dm(n, 0.0);
    for (int i = 1; i < n; ++i) {
        double hl   = h[i] - l[i];
        double hc   = std::fabs(h[i] - c[i-1]);
        double lc   = std::fabs(l[i] - c[i-1]);
        tr[i] = std::max({hl, hc, lc});

        double up = h[i] - h[i-1];
        double dn = l[i-1] - l[i];
        dp[i] = (up > dn && up > 0.0) ? up : 0.0;
        dm[i] = (dn > up && dn > 0.0) ? dn : 0.0;
    }

    auto tr_s = rma(tr, period);
    auto dp_s = rma(dp, period);
    auto dm_s = rma(dm, period);

    // DX series
    std::vector<double> dx(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double t = tr_s[i];
        if (t <= 0.0) continue;
        double dip_i = 100.0 * dp_s[i] / t;
        double dim_i = 100.0 * dm_s[i] / t;
        double s = dip_i + dim_i;
        dx[i] = (s > 0.0) ? 100.0 * std::fabs(dip_i - dim_i) / s : 0.0;
    }

    auto adx_s = rma(dx, period);

    double adx_val = std::min(adx_s[n-1] / 100.0, 1.0);
    double dip_val = 0.0, dim_val = 0.0;
    if (tr_s[n-1] > 0.0) {
        dip_val = std::min(100.0 * dp_s[n-1] / tr_s[n-1] / 100.0, 1.0);
        dim_val = std::min(100.0 * dm_s[n-1] / tr_s[n-1] / 100.0, 1.0);
    }

    return Py_BuildValue("(ddd)", adx_val, dip_val, dim_val);
}

// ─────────────────────────────────────────────────────────────────────────────
// fi.rsi(close, period=14)
// Returns RSI / 100  (∈ [0, 1])
// ─────────────────────────────────────────────────────────────────────────────

static PyObject* py_rsi(PyObject* self, PyObject* args, PyObject* kwargs) {
    PyObject* pc;
    int period = 14;
    static const char* kwlist[] = {"close", "period", nullptr};

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|i",
            const_cast<char**>(kwlist), &pc, &period))
        return nullptr;

    auto c = seq_to_vec(pc, "close");
    int n = (int)c.size();

    if (n < period + 1 || period <= 0)
        return PyFloat_FromDouble(0.5);

    // Compute deltas
    std::vector<double> gain(n, 0.0), loss(n, 0.0);
    for (int i = 1; i < n; ++i) {
        double d = c[i] - c[i-1];
        gain[i] = (d > 0.0) ?  d : 0.0;
        loss[i] = (d < 0.0) ? -d : 0.0;
    }

    // Wilder EWM: com = period - 1  →  alpha = 1 / period
    double alpha = 1.0 / (double)period;

    // Seed with first `period` average
    double avg_gain = 0.0, avg_loss = 0.0;
    for (int i = 1; i <= period && i < n; ++i) {
        avg_gain += gain[i];
        avg_loss += loss[i];
    }
    avg_gain /= period;
    avg_loss /= period;

    for (int i = period + 1; i < n; ++i) {
        avg_gain = avg_gain * (1.0 - alpha) + gain[i] * alpha;
        avg_loss = avg_loss * (1.0 - alpha) + loss[i] * alpha;
    }

    if (avg_loss < 1e-12)
        return PyFloat_FromDouble(1.0);  // RSI = 100

    double rs  = avg_gain / avg_loss;
    double rsi = (100.0 - 100.0 / (1.0 + rs)) / 100.0;
    rsi = std::max(0.0, std::min(1.0, rsi));
    return PyFloat_FromDouble(rsi);
}

// ─────────────────────────────────────────────────────────────────────────────
// fi.ema(close, span)
// Returns last EMA value (float)
// ─────────────────────────────────────────────────────────────────────────────

static PyObject* py_ema(PyObject* self, PyObject* args, PyObject* kwargs) {
    PyObject* pc;
    int span;
    static const char* kwlist[] = {"close", "span", nullptr};

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "Oi",
            const_cast<char**>(kwlist), &pc, &span))
        return nullptr;

    auto c = seq_to_vec(pc, "close");
    int n = (int)c.size();
    if (n == 0 || span <= 0) return PyFloat_FromDouble(0.0);

    double alpha = 2.0 / (double)(span + 1);
    double ema   = c[0];
    for (int i = 1; i < n; ++i)
        ema = ema * (1.0 - alpha) + c[i] * alpha;

    return PyFloat_FromDouble(ema);
}

// ─────────────────────────────────────────────────────────────────────────────
// fi.obv_slope(close, volume, n=10)
// Returns tanh-normalised OBV linear slope  (∈ ~[-1, +1])
// ─────────────────────────────────────────────────────────────────────────────

static PyObject* py_obv_slope(PyObject* self, PyObject* args, PyObject* kwargs) {
    PyObject *pc, *pv;
    int n = 10;
    static const char* kwlist[] = {"close", "volume", "n", nullptr};

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|i",
            const_cast<char**>(kwlist), &pc, &pv, &n))
        return nullptr;

    auto c = seq_to_vec(pc, "close");
    auto v = seq_to_vec(pv, "volume");
    int sz = (int)std::min(c.size(), v.size());

    if (sz < n + 2 || n <= 0)
        return PyFloat_FromDouble(0.0);

    // Build OBV
    std::vector<double> obv(sz, 0.0);
    for (int i = 1; i < sz; ++i) {
        if      (c[i] > c[i-1]) obv[i] = obv[i-1] + v[i];
        else if (c[i] < c[i-1]) obv[i] = obv[i-1] - v[i];
        else                     obv[i] = obv[i-1];
    }

    // Linear regression on last n OBV values
    // y = a + b*x  →  slope b
    int start = sz - n;
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    for (int i = 0; i < n; ++i) {
        double xi = (double)i;
        double yi = obv[start + i];
        sx  += xi;
        sy  += yi;
        sxx += xi * xi;
        sxy += xi * yi;
    }
    double denom = (double)n * sxx - sx * sx;
    if (std::fabs(denom) < 1e-12)
        return PyFloat_FromDouble(0.0);

    double slope = ((double)n * sxy - sx * sy) / denom;

    // Normalise by std of recent OBV window
    double mean = sy / (double)n;
    double var  = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = obv[start + i] - mean;
        var += d * d;
    }
    double std_obv = std::sqrt(var / (double)n);
    if (std_obv < 1e-9)
        return PyFloat_FromDouble(0.0);

    double norm = std::tanh(slope / std_obv);
    return PyFloat_FromDouble(norm);
}

// ─────────────────────────────────────────────────────────────────────────────
// fi.vwap_curve(curve, start_idx, n_slices, interval_min,
//               d1_weight, d2_weight, min_slice_pct)
//
// curve        : list of 375 floats — normalised intraday volume fractions
// start_idx    : minute index to start (0 = 9:15 AM)
// n_slices     : number of execution slices
// interval_min : minutes per slice
// d1_weight    : weight of first-derivative signal
// d2_weight    : weight of second-derivative signal
// min_slice_pct: minimum fraction per slice
//
// Returns: list of n_slices floats summing to 1.0
// ─────────────────────────────────────────────────────────────────────────────

static PyObject* py_vwap_curve(PyObject* self, PyObject* args, PyObject* kwargs) {
    PyObject* pcurve;
    int start_idx, n_slices, interval_min;
    double d1_weight, d2_weight, min_slice_pct;
    static const char* kwlist[] = {
        "curve", "start_idx", "n_slices", "interval_min",
        "d1_weight", "d2_weight", "min_slice_pct", nullptr
    };

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "Oiiiddd",
            const_cast<char**>(kwlist),
            &pcurve, &start_idx, &n_slices, &interval_min,
            &d1_weight, &d2_weight, &min_slice_pct))
        return nullptr;

    auto curve = seq_to_vec(pcurve, "curve");
    int NSE_MIN = (int)curve.size();
    if (NSE_MIN == 0 || n_slices <= 0) {
        PyObject* lst = PyList_New(0);
        return lst;
    }
    if (n_slices == 1) {
        PyObject* lst = PyList_New(1);
        PyList_SET_ITEM(lst, 0, PyFloat_FromDouble(1.0));
        return lst;
    }

    std::vector<double> base(n_slices), d1(n_slices), d2(n_slices);

    for (int i = 0; i < n_slices; ++i) {
        int idx = std::min(start_idx + i * interval_min, NSE_MIN - 1);
        int lo  = idx;
        int hi  = std::min(idx + interval_min, NSE_MIN);

        // Base: sum of curve over slice window
        double b = 0.0;
        for (int j = lo; j < hi; ++j) b += curve[j];
        base[i] = std::max(b, 1e-9);

        // Centre of slice
        int centre = std::min(idx + interval_min / 2, NSE_MIN - 2);

        // d1: forward difference at centre
        d1[i] = curve[centre + 1] - curve[centre];

        // d2: central difference  (Laplacian)
        int c_lo = std::max(centre - 1, 0);
        int c_hi = std::min(centre + 1, NSE_MIN - 1);
        d2[i] = curve[c_hi] - 2.0 * curve[centre] + curve[c_lo];
    }

    // Normalise d1 and d2 independently to [-1, +1]
    auto normalise = [&](std::vector<double>& arr) {
        double peak = 0.0;
        for (double x : arr) peak = std::max(peak, std::fabs(x));
        if (peak < 1e-12) { std::fill(arr.begin(), arr.end(), 0.0); return; }
        for (double& x : arr) x /= peak;
    };
    normalise(d1);
    normalise(d2);

    // Combined weights
    std::vector<double> combined(n_slices);
    for (int i = 0; i < n_slices; ++i) {
        combined[i] = base[i] * (1.0 + d1_weight * d1[i] + d2_weight * d2[i]);
        combined[i] = std::max(combined[i], 1e-9);
    }

    // Normalise to sum to 1
    double total = 0.0;
    for (double x : combined) total += x;
    if (total < 1e-9) {
        // Degenerate: return equal weights
        PyObject* lst = PyList_New(n_slices);
        double eq = 1.0 / (double)n_slices;
        for (int i = 0; i < n_slices; ++i)
            PyList_SET_ITEM(lst, i, PyFloat_FromDouble(eq));
        return lst;
    }
    for (double& x : combined) x /= total;

    // Apply minimum floor
    for (double& x : combined) x = std::max(x, min_slice_pct);
    double total2 = 0.0;
    for (double x : combined) total2 += x;
    for (double& x : combined) x /= total2;

    // Build Python list
    PyObject* lst = PyList_New(n_slices);
    for (int i = 0; i < n_slices; ++i)
        PyList_SET_ITEM(lst, i, PyFloat_FromDouble(combined[i]));
    return lst;
}

// ─────────────────────────────────────────────────────────────────────────────
// fi.nnls_2col(model_temp, model_perm, realized)
//
// Non-Negative Least Squares for 2-column design matrix.
// Solves: min ‖[model_temp | model_perm] × [c_t, c_p]' - realized‖²
//         subject to c_t ≥ 0, c_p ≥ 0
//
// Uses the active-set (Lawson-Hanson) algorithm specialised for 2 variables.
// For 2 unknowns the solution is analytic — no iteration needed.
//
// Returns (c_temp, c_perm) as Python tuple of floats.
// Outlier-filtering (>5× median) applied before fitting.
// Falls back to (1.0, 1.0) on degenerate input.
// ─────────────────────────────────────────────────────────────────────────────

static PyObject* py_nnls_2col(PyObject* self, PyObject* args, PyObject* kwargs) {
    PyObject *pt, *pp, *pr;
    static const char* kwlist[] = {"model_temp", "model_perm", "realized", nullptr};

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOO",
            const_cast<char**>(kwlist), &pt, &pp, &pr))
        return nullptr;

    auto mt = seq_to_vec(pt, "model_temp");
    auto mp = seq_to_vec(pp, "model_perm");
    auto re = seq_to_vec(pr, "realized");

    int n = (int)std::min({mt.size(), mp.size(), re.size()});
    if (n < 4) return Py_BuildValue("(dd)", 1.0, 1.0);

    // Outlier filter: |realized| > 5 × median
    std::vector<double> abs_re(n);
    for (int i = 0; i < n; ++i) abs_re[i] = std::fabs(re[i]);
    std::vector<double> sorted_abs = abs_re;
    std::sort(sorted_abs.begin(), sorted_abs.end());
    double med = sorted_abs[n / 2];
    double thr = 5.0 * med;

    std::vector<double> mt_f, mp_f, re_f;
    mt_f.reserve(n); mp_f.reserve(n); re_f.reserve(n);
    for (int i = 0; i < n; ++i) {
        if (abs_re[i] <= thr || med < 1e-12) {
            mt_f.push_back(mt[i]);
            mp_f.push_back(mp[i]);
            re_f.push_back(re[i]);
        }
    }

    int m = (int)mt_f.size();
    if (m < 4) return Py_BuildValue("(dd)", 1.0, 1.0);

    // Analytical NNLS for 2-variable problem.
    // Normal equations:  A'A x = A'b   where A = [mt_f | mp_f]
    //   [t't  t'p] [c_t]   [t'r]
    //   [p't  p'p] [c_p] = [p'r]
    double tt = 0.0, tp = 0.0, pp_ = 0.0, tr_ = 0.0, pr_ = 0.0;
    for (int i = 0; i < m; ++i) {
        tt  += mt_f[i] * mt_f[i];
        tp  += mt_f[i] * mp_f[i];
        pp_ += mp_f[i] * mp_f[i];
        tr_ += mt_f[i] * re_f[i];
        pr_ += mp_f[i] * re_f[i];
    }

    // Unconstrained solution via Cramer's rule
    double det = tt * pp_ - tp * tp;

    double c_t = 1.0, c_p = 1.0;

    if (std::fabs(det) > 1e-12) {
        c_t = (pp_ * tr_ - tp  * pr_) / det;
        c_p = (tt  * pr_ - tp  * tr_) / det;
    }

    // Apply non-negativity constraints (active-set, 3 cases for 2 vars)
    if (c_t >= 0.0 && c_p >= 0.0) {
        // Case 1: both positive → unconstrained solution is valid
    } else if (c_t < 0.0 && c_p < 0.0) {
        // Case 4: both negative → solution is (0, 0)
        c_t = 0.0; c_p = 0.0;
    } else if (c_t < 0.0) {
        // Case 2: c_t = 0, optimise over c_p only
        c_t = 0.0;
        c_p = (pp_ > 1e-12) ? std::max(0.0, pr_ / pp_) : 0.0;
    } else {
        // Case 3: c_p = 0, optimise over c_t only
        c_p = 0.0;
        c_t = (tt > 1e-12) ? std::max(0.0, tr_ / tt) : 0.0;
    }

    // Fallback: if both still near-zero, use ratio method
    if (c_t < 1e-9 && c_p < 1e-9) {
        double sum_mt = 0.0, sum_re = 0.0;
        for (int i = 0; i < m; ++i) { sum_mt += mt_f[i]; sum_re += re_f[i]; }
        double ratio = (sum_mt > 1e-9) ? sum_re / sum_mt : 1.0;
        c_t = c_p = std::max(0.0, ratio);
    }

    return Py_BuildValue("(dd)", c_t, c_p);
}

// ─────────────────────────────────────────────────────────────────────────────
// fi.stoch_rsi(close)
// Returns (k/100, d/100) — StochRSI K and D  (∈ [0, 1])
// ─────────────────────────────────────────────────────────────────────────────

static PyObject* py_stoch_rsi(PyObject* self, PyObject* args) {
    PyObject* pc;
    if (!PyArg_ParseTuple(args, "O", &pc)) return nullptr;

    auto c = seq_to_vec(pc, "close");
    int n = (int)c.size();
    if (n < 40) return Py_BuildValue("(dd)", 0.5, 0.5);

    // Step 1: RSI(14) series
    double alpha14 = 1.0 / 14.0;
    double avg_g = 0.0, avg_l = 0.0;
    for (int i = 1; i <= 14 && i < n; ++i) {
        double d = c[i] - c[i-1];
        avg_g += (d > 0 ? d : 0.0);
        avg_l += (d < 0 ? -d : 0.0);
    }
    avg_g /= 14.0; avg_l /= 14.0;

    std::vector<double> rsi_v(n, 50.0);
    for (int i = 15; i < n; ++i) {
        double d = c[i] - c[i-1];
        avg_g = avg_g * (1.0 - alpha14) + (d > 0 ? d : 0.0) * alpha14;
        avg_l = avg_l * (1.0 - alpha14) + (d < 0 ? -d : 0.0) * alpha14;
        if (avg_l < 1e-12) rsi_v[i] = 100.0;
        else               rsi_v[i] = 100.0 - 100.0 / (1.0 + avg_g / avg_l);
    }

    // Step 2: StochRSI(14) = (RSI - RSImin14) / (RSImax14 - RSImin14)
    std::vector<double> raw_k(n, 50.0);
    for (int i = 14; i < n; ++i) {
        double rmin = rsi_v[i], rmax = rsi_v[i];
        for (int j = std::max(0, i - 13); j <= i; ++j) {
            rmin = std::min(rmin, rsi_v[j]);
            rmax = std::max(rmax, rsi_v[j]);
        }
        raw_k[i] = (rmax - rmin > 1e-9) ? 100.0 * (rsi_v[i] - rmin) / (rmax - rmin) : 50.0;
    }

    // Step 3: K = SMA3(raw_k), D = SMA3(K)
    std::vector<double> k_v(n, 50.0), d_v(n, 50.0);
    for (int i = 2; i < n; ++i) {
        k_v[i] = (raw_k[i] + raw_k[i-1] + raw_k[i-2]) / 3.0;
    }
    for (int i = 2; i < n; ++i) {
        d_v[i] = (k_v[i] + k_v[i-1] + k_v[i-2]) / 3.0;
    }

    double kv = std::max(0.0, std::min(1.0, k_v[n-1] / 100.0));
    double dv = std::max(0.0, std::min(1.0, d_v[n-1] / 100.0));
    return Py_BuildValue("(dd)", kv, dv);
}

// ─────────────────────────────────────────────────────────────────────────────
// fi.atr(high, low, close, period=14)
// Returns last ATR value (float)
// ─────────────────────────────────────────────────────────────────────────────

static PyObject* py_atr(PyObject* self, PyObject* args, PyObject* kwargs) {
    PyObject *ph, *pl, *pc;
    int period = 14;
    static const char* kwlist[] = {"high", "low", "close", "period", nullptr};

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOO|i",
            const_cast<char**>(kwlist), &ph, &pl, &pc, &period))
        return nullptr;

    auto h = seq_to_vec(ph, "high");
    auto l = seq_to_vec(pl, "low");
    auto c = seq_to_vec(pc, "close");
    int n = (int)std::min({h.size(), l.size(), c.size()});

    if (n < period + 1 || period <= 0) return PyFloat_FromDouble(0.0);

    std::vector<double> tr(n, 0.0);
    for (int i = 1; i < n; ++i) {
        double hl = h[i] - l[i];
        double hc = std::fabs(h[i] - c[i-1]);
        double lc = std::fabs(l[i] - c[i-1]);
        tr[i] = std::max({hl, hc, lc});
    }

    // Wilder EWM (same as RMA)
    double alpha = 1.0 / (double)period;
    double atr   = 0.0;
    for (int i = 1; i <= period && i < n; ++i) atr += tr[i];
    atr /= (double)period;
    for (int i = period + 1; i < n; ++i)
        atr = atr * (1.0 - alpha) + tr[i] * alpha;

    return PyFloat_FromDouble(atr);
}

// ─────────────────────────────────────────────────────────────────────────────
// Method table
// ─────────────────────────────────────────────────────────────────────────────

static PyMethodDef FastIndicatorsMethods[] = {
    {
        "adx_di", (PyCFunction)py_adx_di,
        METH_VARARGS | METH_KEYWORDS,
        "adx_di(high, low, close, period=14) -> (adx/100, di+/100, di-/100)\n"
        "Wilder ADX + Directional Indicators. O(N)."
    },
    {
        "rsi", (PyCFunction)py_rsi,
        METH_VARARGS | METH_KEYWORDS,
        "rsi(close, period=14) -> float in [0,1]\n"
        "Wilder RSI via EWM. O(N)."
    },
    {
        "ema", (PyCFunction)py_ema,
        METH_VARARGS | METH_KEYWORDS,
        "ema(close, span) -> float\n"
        "Exponential moving average (last value). O(N)."
    },
    {
        "stoch_rsi", (PyCFunction)py_stoch_rsi,
        METH_VARARGS,
        "stoch_rsi(close) -> (k/100, d/100)\n"
        "StochRSI(14,14,3,3). O(N)."
    },
    {
        "obv_slope", (PyCFunction)py_obv_slope,
        METH_VARARGS | METH_KEYWORDS,
        "obv_slope(close, volume, n=10) -> float ~[-1,+1]\n"
        "OBV linear slope, tanh-normalised. O(N)."
    },
    {
        "atr", (PyCFunction)py_atr,
        METH_VARARGS | METH_KEYWORDS,
        "atr(high, low, close, period=14) -> float\n"
        "Wilder ATR (last value). O(N)."
    },
    {
        "vwap_curve", (PyCFunction)py_vwap_curve,
        METH_VARARGS | METH_KEYWORDS,
        "vwap_curve(curve, start_idx, n_slices, interval_min,\n"
        "           d1_weight, d2_weight, min_slice_pct) -> list[float]\n"
        "VWAP execution fractions with d1+d2 differentiation. O(N)."
    },
    {
        "nnls_2col", (PyCFunction)py_nnls_2col,
        METH_VARARGS | METH_KEYWORDS,
        "nnls_2col(model_temp, model_perm, realized) -> (c_temp, c_perm)\n"
        "Analytic NNLS for 2-column design matrix with outlier filter. O(N)."
    },
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef fast_indicators_module = {
    PyModuleDef_HEAD_INIT,
    "fast_indicators",
    "NIFTY EDGE v30: C++ indicator kernels (ADX, RSI, OBV, EMA, StochRSI, ATR, VWAP, NNLS)",
    -1,
    FastIndicatorsMethods
};

PyMODINIT_FUNC PyInit_fast_indicators(void) {
    PyObject* m = PyModule_Create(&fast_indicators_module);
    if (!m) return nullptr;
    PyModule_AddStringConstant(m, "__version__", "30.0.0");
    PyModule_AddIntConstant(m,    "__n_kernels__", 8);
    return m;
}
