"""fNIRS full-cap processing pipeline.

Order: quality metrics -> TDDR -> OD to concentration -> SCR -> bandpass -> baseline.

Quality metrics run on the pre-TDDR signal: SQI/SCI/PSP are there to catch the
artifacts TDDR removes, so scoring after TDDR would inflate every metric.

Channel exclusion is a gate chain, not a flat OR of tests. A channel only enters
the SD-based steps if SCI >= 0.75; otherwise only the active criterion applies
to it. PSP is still computed and reported but isn't part of the gate. For
channels that pass the gate:
    1. flag if cardiac-band amplitude is weak vs the dataset or its own history
    2/3. drop a flagged channel that is dead in this file (whole recording, or
         >= half of its 5 s windows)
    4. drop a flagged channel that survived 2/3 if SQI <= 1
The criterion runs on every channel regardless.

Baseline windows come from processing/task_events.py (the PFC pipeline's event
logic), keyed on the task type in the file name.

Output per file: *_processed.csv (long-channel regional means, bilateral/left/
right, no whole-cap average), *_quality_report.csv, and optionally
*_channel_quality.pdf.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from read.loaders import read_txt_file
from read.channel_config import (
    LONG_TO_SHORT_MAP,
    SCR_PRIORITY_LONGS,
    CH_REGION_MAP,
    CH_REGION_MAP_COMBINED,
    SHORT_CHANNEL_LIST,
)

from preprocessing.od_to_concentration import convert_od_to_concentration
from preprocessing.butterworth_filter import butterworth_bandpass
from preprocessing.short_channel_regression import scr_regression
from preprocessing.tddr import tddr
from preprocessing.baseline_correction import baseline_subtraction
from preprocessing.average_channels import FullCapChannelAverager

from channel_quality.signalqualityindex import SQI
from channel_quality.sci import scalp_coupling_index, cardiac_band_sd
from channel_quality.psp import peak_spectral_power
from channel_quality.exclusion import ExclusionCriterion, make_criterion

from processing.task_events import (
    baseline_window as event_baseline_window,
    determine_task_type,
    get_events,
    od_baseline_window,
    task_ok,
)

from viz.visualizer import FNIRSVisualizer
from viz.channel_quality_plots import plot_channel_quality_pdf

logger = logging.getLogger(__name__)

OXY = "_oxy"
DEOXY = "_deoxy"

# Every export is 50 Hz. This is a constant, not a flag: TDDR, the bandpass, the
# SQI and cardiac-band filters and the window sizes all derive from it, and a
# wrong rate would quietly point them at the wrong part of the spectrum.
FS_HZ = 50.0

# order is a pole count here; the old FIR version couldn't get a clean 0.01 Hz edge
_BANDPASS_BAND = (0.01, 0.1)
_BUTTERWORTH_ORDER = 4

_DROP_INITIAL_S = 1.0

_METRIC_COLS = ("SQI", "SCI", "PSP", "CardiacSD_WL1", "CardiacSD_WL2", "CardiacSD")

_SCI_MIN = 0.75

# step 1 flags a channel whose cardiac SD is under these fractions of the
# dataset median / its own median. One file can't produce those medians, so they
# are passed in; without them nothing gets flagged.
_FLAG_DATASET_RATIO = 0.05
_FLAG_CHANNEL_RATIO = 0.20

# steps 2/3 only see flagged channels, hence the very strict ratio
_DEAD_RATIO = 1e-4
_DEAD_WINDOW_S = 5.0
_DEAD_WINDOW_FRACTION = 0.5

_HARD_SQI_DISCARD = 1.0
DEFAULT_HARD_SQI_DISCARD = _HARD_SQI_DISCARD  # batch.py and main.py import this

# order drives column layout on the summary heatmap
COMPARISON_METHODS = ("sqi", "sci", "psp", "sci_psp")

# what a bad file can realistically raise; anything else is a bug and should surface
_FILE_ERRORS = (OSError, ValueError, KeyError, IndexError)


def _to_oxy_deoxy(df):
    return df.rename(columns=lambda c: c.replace(" HbO", OXY).replace(" HHb", DEOXY))


def _finite(x):
    return isinstance(x, (int, float)) and bool(np.isfinite(x))


def _window_sds(oxy, deoxy, fs, window_s):
    # a short trailing remainder is dropped, not padded, so it can't look dead
    win = max(1, int(window_s * fs))
    return np.array([
        max(np.std(oxy[i * win:(i + 1) * win]), np.std(deoxy[i * win:(i + 1) * win]))
        for i in range(len(oxy) // win)
    ])


class FullCapProcessor:
    def __init__(
        self,
        criterion: Optional[ExclusionCriterion] = None,
        plot_channel_quality: bool = False,
        comparison_criteria: Optional[Sequence[ExclusionCriterion]] = None,
        skip_plots: bool = False,
        hard_sqi_discard: Optional[float] = _HARD_SQI_DISCARD,
        dataset_median_cardiac_sd: Optional[float] = None,
        channel_median_cardiac_sd: Optional[Dict[int, float]] = None,
    ):
        self.fs = FS_HZ
        self.criterion = criterion or make_criterion("sci")
        self.plot_channel_quality = plot_channel_quality
        self.comparison_criteria: List[ExclusionCriterion] = (
            list(comparison_criteria) if comparison_criteria is not None
            else [make_criterion(m) for m in COMPARISON_METHODS]
        )
        self.skip_plots = skip_plots
        self.hard_sqi_discard = hard_sqi_discard
        self.dataset_median_cardiac_sd = dataset_median_cardiac_sd
        self.channel_median_cardiac_sd: Dict[int, float] = channel_median_cardiac_sd or {}
        self.viz_od = FNIRSVisualizer(fs=self.fs, data_type="od")
        self.viz_conc = FNIRSVisualizer(fs=self.fs, data_type="concentration")
        self.averager = FullCapChannelAverager()
        self.warning_files: List[Tuple[str, str]] = []

        # set per file by _set_task_context
        self._name = ""
        self._task = "Unknown"
        self._ev = get_events(None, 0)

    # ---- entry points ----

    def process_file(
        self, file_path, output_base_dir, input_base_dir, apply_filter=True, plot_raw=True,
    ) -> Optional[pd.DataFrame]:
        """Run one file through the pipeline.

        With apply_filter, channels that fail the criterion or the gates are dropped
        before SCR/bandpass/baseline and output goes to with_<method>_filtering/;
        otherwise nothing is dropped and output goes to no_filtering/.
        """
        try:
            fp = Path(file_path)
            out_dir = self._make_output_dir(output_base_dir, input_base_dir, fp, apply_filter)
            basename = f"{fp.stem}_{'filtered' if apply_filter else 'unfiltered'}"

            loaded = read_txt_file(fp)
            df_od, events = loaded["data"], loaded["events"]
            metadata, channel_map = loaded["metadata"], loaded["channel_map"]
            self._check_sample_rate(metadata, fp)
            df_od, events = self._drop_initial_seconds(df_od, events)

            self._set_task_context(fp, df_od, events)
            if not task_ok(self._task, self._ev):
                reason = f"{self._task} needs more/other event markers"
                logger.warning(f"{fp.name}: {reason}; file skipped")
                self.warning_files.append((str(file_path), reason))
                return None

            if plot_raw and not self.skip_plots:
                self._plot_raw(df_od, channel_map, metadata, out_dir, basename, events)

            df_conc, quality = self._run_pipeline(df_od, events, metadata, channel_map, apply_filter)
            if df_conc is None:
                return None

            df_final = self._add_aggregates(df_conc)
            if not self.skip_plots:
                self._plot_processed(df_final, out_dir, basename)
            df_final = self._inject_events(df_final, events)

            df_final.to_csv(out_dir / f"{basename}_processed.csv", index=False)
            self._save_quality_report(quality, out_dir, basename, applied=apply_filter)

            if self.plot_channel_quality and quality:
                conc_pre = self._pre_tddr_concentration(df_od, channel_map, metadata, events)
                if conc_pre is not None:
                    self._plot_channel_quality(df_od, conc_pre, channel_map, quality, out_dir, basename, events)
            return df_final

        except _FILE_ERRORS as exc:
            logger.error(f"Failed to process {file_path}: {exc}", exc_info=True)
            self.warning_files.append((str(file_path), str(exc)))
            return None

    def process_file_quality_only(self, file_path, output_base_dir, input_base_dir) -> Optional[Dict]:
        """Pre-TDDR quality metrics only; no motion correction, SCR, bandpass or baseline."""
        try:
            fp = Path(file_path)
            out_dir = self._make_quality_only_output_dir(output_base_dir, input_base_dir, fp)

            loaded = read_txt_file(fp)
            df_od, events = loaded["data"], loaded["events"]
            metadata, channel_map = loaded["metadata"], loaded["channel_map"]
            self._check_sample_rate(metadata, fp)
            df_od, events = self._drop_initial_seconds(df_od, events)
            self._set_task_context(fp, df_od, events)

            conc = self._pre_tddr_concentration(df_od, channel_map, metadata, events)
            if conc is None:
                logger.error("No wavelength columns in input; aborting quality assessment")
                return None

            quality = self._compute_quality_metrics(df_od, conc, channel_map)
            self._save_quality_report(quality, out_dir, fp.stem, applied=False)
            if self.plot_channel_quality:
                self._plot_channel_quality(df_od, conc, channel_map, quality, out_dir, fp.stem, events)
            return quality

        except _FILE_ERRORS as exc:
            logger.error(f"Failed quality assessment for {file_path}: {exc}", exc_info=True)
            self.warning_files.append((str(file_path), str(exc)))
            return None

    # ---- pipeline ----

    def _run_pipeline(self, df_od, events, metadata, channel_map, apply_filter):
        conc_pre = self._pre_tddr_concentration(df_od, channel_map, metadata, events)
        if conc_pre is None:
            logger.error("No wavelength columns in input; aborting pipeline")
            return None, None
        quality = self._compute_quality_metrics(df_od, conc_pre, channel_map)

        od_only = self._apply_tddr(df_od).filter(regex="WL")
        if od_only.empty:
            logger.error("No wavelength columns after TDDR; aborting pipeline")
            return None, None
        conc = _to_oxy_deoxy(convert_od_to_concentration(
            od_only, channel_map=channel_map, metadata=metadata, events=events, fs=self.fs,
            baseline_window=self._od_window(len(df_od)),
        ))

        if apply_filter and quality["excluded_columns"]:
            logger.info(
                f"{self.criterion.name}: excluding {len(quality['excluded_channels'])} channels "
                f"({len(quality['excluded_columns'])} columns) - {self.criterion.description}"
            )
            conc = conc.drop(columns=quality["excluded_columns"], errors="ignore")
        elif not apply_filter:
            logger.info(
                f"Channel exclusion disabled (would have excluded "
                f"{len(quality['excluded_channels'])} channels under {self.criterion.description})"
            )

        conc = self._apply_scr(conc, quality["excluded_channels"], apply_filter)

        filtered = pd.DataFrame(
            butterworth_bandpass(conc, order=_BUTTERWORTH_ORDER, Wn=list(_BANDPASS_BAND), fs=int(self.fs)),
            columns=conc.columns, index=conc.index,
        )
        return self._apply_baseline_correction(filtered), quality

    def _apply_tddr(self, df_od):
        out = tddr(df_od.filter(regex="WL|Sample"), sample_rate=self.fs)
        for col in df_od.columns:
            if col not in out.columns:
                out[col] = df_od[col]
        return out

    # ---- quality metrics ----

    def _compute_quality_metrics(self, df_od, df_conc, channel_map):
        metrics, ch_cols, ch_windows = self._measure_channels(df_od, df_conc, channel_map)
        dead_threshold = self._dead_threshold(metrics)

        bad_cols = set()
        bad_chs = set()

        for m in metrics:
            measurement_failed = m.get("status") == "fail"
            m.update(self._run_gate_chain(m, ch_windows.get(m["channel"]), dead_threshold))

            # kept apart from the chain flags so the report shows which gate fired
            m["CriterionExcluded"] = bool(self.criterion.excludes(m))

            chain_fail = m["GateAFlagged"] and (m["Flatlined"] or m["PartialDropout"] or m["HardSQIDiscard"])
            failed = measurement_failed or chain_fail or m["CriterionExcluded"]
            m["status"] = "fail" if failed else "pass"

            if failed:
                bad_chs.add(m["channel"])
                bad_cols.update(ch_cols.get(m["channel"], ()))

        self._log_quality_summary(metrics)

        return {
            "metrics": metrics,
            "excluded_columns": sorted(bad_cols),
            "excluded_channels": sorted(bad_chs),
            "num_passed": sum(m["status"] == "pass" for m in metrics),
            "num_failed": sum(m["status"] == "fail" for m in metrics),
        }

    def _measure_channels(self, df_od, df_conc, channel_map):
        metrics = []
        ch_cols = {}
        ch_windows = {}

        for ch, info in channel_map.items():
            cols = self._channel_columns(ch, info, df_od, df_conc)
            if cols is None:
                continue
            od1_col, od2_col, oxy_col, deoxy_col = cols
            ch_cols[ch] = (oxy_col, deoxy_col)

            od1, od2 = df_od[od1_col].values, df_od[od2_col].values
            oxy, deoxy = df_conc[oxy_col].values, df_conc[deoxy_col].values

            if not all(np.all(np.isfinite(sig)) for sig in (od1, od2, oxy, deoxy)):
                metrics.append(self._nan_row(ch, status="fail"))
                continue

            try:
                sqi = float(SQI(od1, od2, oxy, deoxy, Fs=self.fs))
            except (ValueError, IndexError, ZeroDivisionError) as exc:
                logger.warning(f"SQI failed on channel {ch}: {exc}")
                metrics.append(self._nan_row(ch, status="fail"))
                continue

            sd1, sd2 = cardiac_band_sd(od1, od2, fs=self.fs)
            both_nan = np.isnan(sd1) and np.isnan(sd2)
            metrics.append({
                "channel": ch,
                "SQI": sqi,
                "SCI": scalp_coupling_index(od1, od2, fs=self.fs),
                "PSP": peak_spectral_power(od1, od2, fs=self.fs),
                "CardiacSD_WL1": sd1,
                "CardiacSD_WL2": sd2,
                "CardiacSD": float("nan") if both_nan else float(np.nanmax([sd1, sd2])),
                "SD_oxy": float(np.std(oxy)),
                "SD_deoxy": float(np.std(deoxy)),
            })
            ch_windows[ch] = _window_sds(oxy, deoxy, self.fs, _DEAD_WINDOW_S)

        return metrics, ch_cols, ch_windows

    @staticmethod
    def _channel_columns(ch, info, df_od, df_conc):
        wls = sorted(info["columns"])
        if len(wls) != 2:
            return None

        od_cols = [info["columns"].get(wl) or [] for wl in wls]
        if not all(od_cols):
            return None
        od1_col, od2_col = od_cols[0][0], od_cols[1][0]
        oxy_col, deoxy_col = f"CH{ch}{OXY}", f"CH{ch}{DEOXY}"

        if od1_col in df_od.columns and od2_col in df_od.columns \
                and oxy_col in df_conc.columns and deoxy_col in df_conc.columns:
            return od1_col, od2_col, oxy_col, deoxy_col
        return None

    def _run_gate_chain(self, m, windows, dead_threshold):
        res = {
            "SciPass": False,
            "GateAFlagged": False,
            "Flatlined": False,
            "PartialDropout": False,
            "PartialDropoutFraction": float("nan"),
            "HardSQIDiscard": False,
        }

        sci = m.get("SCI")
        if not (_finite(sci) and sci >= _SCI_MIN):
            return res
        res["SciPass"] = True

        if not self._weak_cardiac(m):
            return res
        res["GateAFlagged"] = True

        sd_oxy, sd_deoxy = m.get("SD_oxy"), m.get("SD_deoxy")
        have_sd = _finite(sd_oxy) and _finite(sd_deoxy)
        flat = (not have_sd) or (dead_threshold is not None and max(sd_oxy, sd_deoxy) < dead_threshold)

        partial = False
        if windows is not None and windows.size and dead_threshold is not None:
            frac = float(np.mean(windows < dead_threshold))
            partial = frac >= _DEAD_WINDOW_FRACTION
            res["PartialDropoutFraction"] = frac

        res["Flatlined"] = bool(flat)
        res["PartialDropout"] = partial

        if not (flat or partial):
            sqi = m.get("SQI")
            res["HardSQIDiscard"] = bool(
                self.hard_sqi_discard is not None and _finite(sqi) and sqi <= self.hard_sqi_discard
            )
        return res

    def _weak_cardiac(self, m):
        sd = m.get("CardiacSD")
        if not _finite(sd):
            return False

        if self.dataset_median_cardiac_sd is not None and sd < _FLAG_DATASET_RATIO * self.dataset_median_cardiac_sd:
            return True

        own = self.channel_median_cardiac_sd.get(m["channel"])
        return bool(own is not None and np.isfinite(own) and sd < _FLAG_CHANNEL_RATIO * own)

    def _log_quality_summary(self, metrics):
        if not metrics:
            return

        def count(key):
            return sum(1 for m in metrics if m.get(key))

        n = len(metrics)
        passed = sum(1 for m in metrics if m["status"] == "pass")
        no_baseline = self.dataset_median_cardiac_sd is None and not self.channel_median_cardiac_sd

        bits = [
            f"{passed}/{n} pass under {self.criterion.description}",
            f"sci_pass={count('SciPass')}/{n} (SCI >= {_SCI_MIN} -- gate 0)",
            f"gate_a_flagged={count('GateAFlagged')}" + (" (no dataset baseline supplied)" if no_baseline else ""),
            f"dead_whole_file={count('Flatlined')}",
            f"dead_windowed={count('PartialDropout')} (>={_DEAD_WINDOW_FRACTION:.0%} of {_DEAD_WINDOW_S:g}s windows)",
            f"hard_sqi_discard={count('HardSQIDiscard')}"
            + (f" (threshold<={self.hard_sqi_discard})" if self.hard_sqi_discard is not None else " (off)"),
        ]

        for col in _METRIC_COLS:
            vals = [m[col] for m in metrics if not (m[col] is None or (isinstance(m[col], float) and np.isnan(m[col])))]
            if vals:
                bits.append(f"{col}=[{min(vals):.3g}, {float(np.mean(vals)):.3g}, {max(vals):.3g}]")

        logger.info("Quality: " + "; ".join(bits))

    @staticmethod
    def _nan_row(ch, status):
        return {"channel": ch, **{c: float("nan") for c in _METRIC_COLS}, "status": status}

    @staticmethod
    def _dead_threshold(metrics):
        """_DEAD_RATIO x the median of max(SD_oxy, SD_deoxy), over channels with finite positive SDs."""
        live = [
            max(m["SD_oxy"], m["SD_deoxy"]) for m in metrics
            if _finite(m.get("SD_oxy")) and _finite(m.get("SD_deoxy"))
        ]
        live = [v for v in live if v > 0]
        return _DEAD_RATIO * float(np.median(live)) if live else None

    def _save_quality_report(self, quality, out_dir, basename, applied):
        if not quality or not quality["metrics"]:
            return

        metrics = quality["metrics"]
        excluded = set(quality["excluded_channels"])
        rows = [
            {
                "Channel": m["channel"],
                **{c: m[c] for c in _METRIC_COLS},
                "Status": m["status"],
                "SciPass": bool(m.get("SciPass", False)),
                "GateAFlagged": bool(m.get("GateAFlagged", False)),
                "Flatlined": bool(m.get("Flatlined", False)),
                "PartialDropout": bool(m.get("PartialDropout", False)),
                "PartialDropoutFraction": m.get("PartialDropoutFraction", float("nan")),
                "HardSQIDiscard": bool(m.get("HardSQIDiscard", False)),
                "CriterionExcluded": bool(m.get("CriterionExcluded", False)),
                "SD_oxy": m.get("SD_oxy", float("nan")),
                "SD_deoxy": m.get("SD_deoxy", float("nan")),
                "Excluded": applied and m["channel"] in excluded,
                "Method": self.criterion.name,
                "Criterion": self.criterion.description,
            }
            for m in metrics
        ]
        df = pd.DataFrame(rows).sort_values("Channel")

        def total(key):
            return sum(1 for m in metrics if m.get(key))

        summary = {"Channel": "SUMMARY"}
        summary.update({col: float(np.nanmean([m[col] for m in metrics])) for col in _METRIC_COLS})
        summary.update({
            "Status": f"pass={quality['num_passed']} fail={quality['num_failed']}",
            "SciPass": total("SciPass"),
            "GateAFlagged": total("GateAFlagged"),
            "Flatlined": total("Flatlined"),
            "PartialDropout": total("PartialDropout"),
            "PartialDropoutFraction": float(np.nanmean([m["PartialDropoutFraction"] for m in metrics])),
            "HardSQIDiscard": total("HardSQIDiscard"),
            "CriterionExcluded": total("CriterionExcluded"),
            "SD_oxy": float("nan"),
            "SD_deoxy": float("nan"),
            "Excluded": f"applied ({len(excluded)} excluded)" if applied else "not applied",
            "Method": self.criterion.name,
            "Criterion": self.criterion.description,
        })

        pd.concat([df, pd.DataFrame([summary])], ignore_index=True).to_csv(
            out_dir / f"{basename}_quality_report.csv", index=False)

    # ---- SCR / baseline ----

    def _apply_scr(self, conc, excluded_channels, filter_applied):
        """Regress each long channel against its mapped short channel(s).

        PFC longs (SCR_PRIORITY_LONGS) use one short: the ipsilateral one, or the
        contralateral one if that failed quality. They're never pooled, since
        averaging in the opposite hemisphere's scalp signal isn't a meaningful
        correction. Motor longs pool every Brite24 short that passed into one
        averaged regressor. V1 longs aren't in the map and pass through. A long is
        skipped only when all its shorts failed.
        """
        res = conc.copy()
        excluded = set(excluded_channels) if filter_applied else set()
        applied = fallback = skipped_excluded = skipped_missing = 0

        for long_ch, short_refs in LONG_TO_SHORT_MAP.items():
            usable = [s for s in short_refs if s not in excluded]
            if long_ch in excluded or not usable:
                skipped_excluded += 1
                continue

            if long_ch in SCR_PRIORITY_LONGS:
                chosen = usable[:1]
                fallback += chosen[0] != short_refs[0]
            else:
                chosen = usable

            long_cols = [f"CH{long_ch}{OXY}", f"CH{long_ch}{DEOXY}"]
            short_oxy = [f"CH{s}{OXY}" for s in chosen]
            short_deoxy = [f"CH{s}{DEOXY}" for s in chosen]
            if not all(c in res.columns for c in long_cols + short_oxy + short_deoxy):
                skipped_missing += 1
                continue

            regressor = pd.DataFrame({
                f"CH_shortmean{OXY}": res[short_oxy].mean(axis=1),
                f"CH_shortmean{DEOXY}": res[short_deoxy].mean(axis=1),
            }, index=res.index)

            res.loc[:, long_cols] = np.asarray(scr_regression(res[long_cols], regressor))
            applied += 1

        logger.info(
            f"SCR: applied to {applied}/{len(LONG_TO_SHORT_MAP)} long channels "
            f"({fallback} PFC longs used their contralateral fallback short; "
            f"skipped {skipped_excluded} excluded, {skipped_missing} missing columns)"
        )
        return res

    def _set_task_context(self, fp, df_od, events):
        self._name = fp.name
        self._task = determine_task_type(fp.name)
        self._ev = get_events(events, len(df_od))

    def _od_window(self, n):
        return od_baseline_window(self._ev, self._task, n, self.fs, self._name)

    def _apply_baseline_correction(self, df):
        window, desc = event_baseline_window(self._ev, self._task, len(df), self.fs, self._name)
        if window is None:
            logger.warning(f"Baseline: {desc}")
            return df
        start, end = window
        logger.info(f"Baseline: samples {start}-{end} ({desc})")

        bounds = pd.DataFrame({"Sample number": [start, end], "Event": ["BaselineStart", "BaselineEnd"]})
        try:
            return baseline_subtraction(df, bounds)
        except (ValueError, KeyError) as exc:
            logger.warning(f"Baseline correction failed: {exc}")
            return df

    def _add_aggregates(self, conc):
        short_cols = {f"CH{ch}{sfx}" for ch in SHORT_CHANNEL_LIST for sfx in (OXY, DEOXY)}
        long_only = conc.drop(columns=[c for c in short_cols if c in conc.columns])

        out = pd.DataFrame(index=conc.index)
        for region_map in (CH_REGION_MAP_COMBINED, CH_REGION_MAP):
            for region, chs in region_map.items():
                for sfx in (OXY, DEOXY):
                    cols = [f"CH{ch}{sfx}" for ch in chs if f"CH{ch}{sfx}" in long_only.columns]
                    if cols:
                        out[f"{region}{sfx}"] = long_only[cols].mean(axis=1)
        return out

    # ---- helpers ----

    def _pre_tddr_concentration(self, df_od, channel_map, metadata, events=None):
        od_pre = df_od.filter(regex="WL")
        if od_pre.empty:
            return None
        return _to_oxy_deoxy(convert_od_to_concentration(
            od_pre, channel_map=channel_map, metadata=metadata, events=events, fs=self.fs,
            baseline_window=self._od_window(len(df_od)),
        ))

    def _plot_channel_quality(self, df_od, df_conc, channel_map, quality, out_dir, basename, events=None):
        self._safe("Per-channel quality plot", lambda: plot_channel_quality_pdf(
            df_od=df_od, df_conc=df_conc, channel_map=channel_map, metrics=quality["metrics"],
            criteria=self.comparison_criteria, fs=self.fs,
            output_path=out_dir / f"{basename}_channel_quality.pdf", title=basename, events=events,
        ))

    def _check_sample_rate(self, metadata, file_path):
        for key in ("sample_rate", "export_rate"):
            val = metadata.get(key)
            if val is not None and float(val) != FS_HZ:
                logger.warning(
                    f"{file_path.name}: header {key}={val} Hz, but this pipeline assumes {FS_HZ} Hz "
                    f"for every file. Processing at {FS_HZ} Hz regardless; if the file really was "
                    f"recorded at {val} Hz its results will be wrong."
                )

    def _make_output_dir(self, output_base, input_base, fp, apply_filter):
        sub = f"with_{self.criterion.method}_filtering" if apply_filter else "no_filtering"
        out = Path(output_base) / fp.parent.relative_to(input_base) / sub
        out.mkdir(parents=True, exist_ok=True)
        return out

    def _make_quality_only_output_dir(self, output_base, input_base, fp):
        out = Path(output_base) / fp.parent.relative_to(input_base) / "channel_quality"
        out.mkdir(parents=True, exist_ok=True)
        return out

    def _drop_initial_seconds(self, df, events, seconds=_DROP_INITIAL_S):
        n = int(seconds * self.fs)
        if len(df) <= n:
            return df, events
        df = df.iloc[n:].reset_index(drop=True)
        df["Sample number"] = np.arange(len(df))
        if not events.empty:
            events = events[events["Sample number"] >= n].copy()
            events["Sample number"] -= n
        return df, events

    def _inject_events(self, df, events):
        if "Sample number" not in df.columns:
            df.insert(0, "Sample number", np.arange(len(df)))
        df["Event"] = ""
        if events.empty or "Sample number" not in events.columns:
            return df
        for _, row in events.iterrows():
            i = int(row["Sample number"])
            if 0 <= i < len(df):
                cur = df.at[i, "Event"]
                df.at[i, "Event"] = f"{cur};{row['Event']}" if cur else str(row["Event"])
        logger.info(f"Mapped {len(events)} event markers into output CSV")
        return df

    # ---- plotting ----

    def _safe(self, label, fn):
        # a plot failing shouldn't take the rest of the file's plots with it
        try:
            fn()
        except (ValueError, KeyError, IndexError, OSError, RuntimeError) as exc:
            logger.warning(f"{label} failed: {exc}")

    def _plot_raw(self, df_od, channel_map, metadata, out_dir, basename, events):
        self._safe("Raw OD plot", lambda: self.viz_od.plot_raw_od(
            data=df_od, output_path=str(out_dir / f"{basename}_raw_OD.pdf"), y_limits=None,
        ))

        try:
            conc = self._pre_tddr_concentration(df_od, channel_map, metadata, events)
        except (ValueError, KeyError, IndexError) as exc:
            logger.warning(f"Raw concentration conversion failed: {exc}")
            return
        if conc is None:
            logger.warning("Raw concentration conversion skipped: no wavelength columns")
            return

        self._safe("Raw all-channels plot", lambda: self.viz_conc.plot_raw_all_channels(
            data=conc, output_path=str(out_dir / f"{basename}_raw_all_channels.pdf"), y_limits=None,
        ))
        self._safe("Raw regions plot", lambda: self.viz_conc.plot_raw_regions(
            regional_data=_to_oxy_deoxy(self.averager.average_regions(conc)),
            output_path=str(out_dir / f"{basename}_raw_regions.pdf"), y_limits=None, channel_map=channel_map,
        ))

        def overall():
            oxy = [c for c in conc.columns if c.endswith(OXY)]
            deoxy = [c for c in conc.columns if c.endswith(DEOXY)]
            if not (oxy and deoxy):
                return
            with_grand = conc.copy()
            with_grand["grand_oxy"] = conc[oxy].mean(axis=1)
            with_grand["grand_deoxy"] = conc[deoxy].mean(axis=1)
            self.viz_conc.plot_raw_overall(
                data=with_grand, output_path=str(out_dir / f"{basename}_raw_overall.pdf"),
                y_limits=None, events=events,
            )
        self._safe("Raw overall plot", overall)

    def _plot_processed(self, df_final, out_dir, basename):
        # no processed-overall plot
        # only when grand_deoxy exist, which _add_aggregates never makes, so every file
        # would get a blank PDF
        self._safe("Processed regions plot", lambda: self.viz_conc.plot_processed_regions(
            data=df_final, output_path=str(out_dir / f"{basename}_processed_regions.pdf"), y_limits=None,
        ))
