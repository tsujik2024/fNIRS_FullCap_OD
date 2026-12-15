import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_DEFAULT_BASELINE_S = 20.0
_BASELINE_START_SAMPLE = 4
_AUTO = object()

# cm^-1 / M for (HbO2, Hb). 757, 759 and 839 are interpolated between the 2 nm entries.
_PRAHL_RAW = {
    750: (518.0, 1405.24),
    752: (533.2, 1515.32),
    754: (548.4, 1541.76),
    756: (562.0, 1560.48),
    757: (568.0, 1560.48),
    758: (574.0, 1560.48),
    759: (580.0, 1554.50),
    760: (586.0, 1548.52),
    762: (598.0, 1508.44),
    764: (610.0, 1459.56),
    836: (1001.2, 692.64),
    838: (1011.6, 692.48),
    839: (1016.8, 692.42),
    840: (1022.0, 692.36),
    842: (1032.4, 692.20),
    844: (1042.8, 691.96),
    846: (1050.0, 691.76),
    848: (1054.0, 691.52),
    850: (1058.0, 691.32),
    852: (1062.0, 691.08),
}

# MBLL wants cm^-1 / mM
EXT_COEFFS = {wl: {"HbO": hbo2 / 1000.0, "HbR": hb / 1000.0} for wl, (hbo2, hb) in _PRAHL_RAW.items()}


def get_extinction_coefficient(wavelength: int) -> dict:
    if wavelength in EXT_COEFFS:
        return EXT_COEFFS[wavelength]
    nearest = min(EXT_COEFFS, key=lambda wl: abs(wl - wavelength))
    logger.warning(f"Wavelength {wavelength} nm not in table, using nearest: {nearest} nm")
    return EXT_COEFFS[nearest]


def _baseline_window(events, fs, n, baseline_s=_DEFAULT_BASELINE_S):
    """Own S1/W1/S2 rules, only used when the caller doesn't supply a window."""
    if events is None or events.empty or "Event" not in events.columns:
        return None

    max_end = int(baseline_s * fs)
    ev = events.copy()
    ev["Event"] = ev["Event"].astype(str).str.strip()
    ev["Sample number"] = pd.to_numeric(ev["Sample number"], errors="coerce")
    ev = ev.dropna(subset=["Sample number"]).sort_values("Sample number")

    def clamp(a, b):
        a = int(max(0, min(a, n - 1)))
        b = int(max(0, min(b, n)))
        return (a, b) if b - a >= max(1, int(fs)) else None

    def match(pattern):
        return ev["Event"].str.match(pattern, case=False, na=False)

    s1 = ev[match(r"^S1$")]
    if not s1.empty:
        s1_pos = s1.iloc[0]["Sample number"]
        for pattern in (r"^W1$", r"^S2$"):
            nxt = ev[match(pattern) & (ev["Sample number"] > s1_pos)]
            if not nxt.empty and (w := clamp(s1_pos, nxt.iloc[0]["Sample number"])):
                return w
        if w := clamp(s1_pos, s1_pos + max_end):
            return w

    # unlike bare S1, these do mark the end of a baseline
    task_start = ev[match(r"^Task.*Start$|^Baseline.*End$")]
    if not task_start.empty:
        pos = int(task_start.iloc[0]["Sample number"])
        return clamp(_BASELINE_START_SAMPLE, min(pos - 1, max_end))
    return None


def mbll_dual_wavelength(od1, od2, wl1, wl2, dpf, distance_cm):
    """Solve delta-OD at two wavelengths for (dHbO, dHbR) in uM."""
    e1 = get_extinction_coefficient(wl1)
    e2 = get_extinction_coefficient(wl2)

    det = e1["HbO"] * e2["HbR"] - e2["HbO"] * e1["HbR"]
    if abs(det) < 1e-12:
        raise ValueError(f"Singular extinction matrix for {wl1},{wl2} nm")

    length = dpf * distance_cm
    hbo = (e2["HbR"] * od1 - e1["HbR"] * od2) / (det * length)
    hbr = (-e2["HbO"] * od1 + e1["HbO"] * od2) / (det * length)
    return hbo * 1000.0, hbr * 1000.0


def convert_od_to_concentration(df_od, channel_map, metadata=None, events=None, fs=50.0,
                                baseline_duration=_DEFAULT_BASELINE_S, reference_baseline=True,
                                baseline_window=_AUTO):
    """OD -> delta-concentration for every two-wavelength channel in channel_map.

    events must be in the same sample coordinates as df_od (after any initial
    crop). baseline_window is (start, end), or None for the whole-record mean;
    leave it out to find the window from events. metadata is unused.
    """
    df_conc = pd.DataFrame(index=df_od.index)
    n = len(df_od)
    done = skipped = 0

    window = None
    if reference_baseline:
        window = _baseline_window(events, fs, n, baseline_duration) if baseline_window is _AUTO else baseline_window
        if window is not None:
            logger.info(f"OD referenced to baseline samples {window[0]}-{window[1]} ({(window[1] - window[0]) / fs:.1f}s)")
        else:
            logger.info("OD referenced to whole-record per-channel mean (no usable baseline window)")
    else:
        logger.info("OD not baseline-referenced; returning absolute concentration")

    def ref(sig):
        if not reference_baseline:
            return 0.0
        if window is not None:
            r = np.nanmean(sig[window[0]:window[1]])
            if np.isfinite(r):
                return r
        return np.nanmean(sig)

    for ch, info in channel_map.items():
        dist_mm = info.get("distance_mm")
        wl_cols = info.get("columns")
        if dist_mm is None or wl_cols is None:
            logger.warning(f"Channel {ch} missing distance_mm or columns, skipping")
            skipped += 1
            continue

        wls = sorted(wl_cols)
        if len(wls) != 2:
            logger.warning(f"Channel {ch} has {len(wls)} wavelengths, need exactly 2")
            skipped += 1
            continue
        wl1, wl2 = wls

        if not wl_cols[wl1] or not wl_cols[wl2]:
            logger.warning(f"Channel {ch} missing column names for wavelengths")
            skipped += 1
            continue
        col1, col2 = wl_cols[wl1][0], wl_cols[wl2][0]
        if col1 not in df_od.columns or col2 not in df_od.columns:
            logger.warning(f"Channel {ch}: columns {col1} or {col2} not found in data")
            skipped += 1
            continue

        od1 = df_od[col1].to_numpy(dtype=np.float64)
        od2 = df_od[col2].to_numpy(dtype=np.float64)
        od1 = od1 - ref(od1)
        od2 = od2 - ref(od2)

        try:
            hbo, hbr = mbll_dual_wavelength(od1, od2, wl1, wl2, info.get("dpf", 6.0), dist_mm / 10.0)
        except ValueError as e:
            logger.error(f"MBLL failed for channel {ch}: {e}")
            skipped += 1
            continue
        df_conc[f"CH{ch} HbO"] = hbo
        df_conc[f"CH{ch} HHb"] = hbr
        done += 1

    if df_conc.empty:
        logger.error("No channels were successfully converted!")
    else:
        logger.info(f"Converted {done} channels ({skipped} skipped)")
    return df_conc


def print_extinction_coefficients():
    print(f"{'Wavelength (nm)':<20} {'HbO':<15} {'HbR':<15}")
    for wl in sorted(EXT_COEFFS):
        print(f"{wl:<20} {EXT_COEFFS[wl]['HbO']:<15.4f} {EXT_COEFFS[wl]['HbR']:<15.4f}")


if __name__ == "__main__":
    print_extinction_coefficients()
