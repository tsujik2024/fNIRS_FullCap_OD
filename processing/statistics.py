"""Batch-level statistics from the per-file processed CSVs and quality reports.

Statistics are computed over the task window only (see processing/task_events.py),
not the whole recording. Each row carries TaskWindow / TaskStartBasis /
TaskStartSample / TaskEndSample / TaskSeconds so every window can be checked.


"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from processing.task_events import determine_task_type, events_from_csv, get_events, task_window
from read.channel_config import CH_REGION_MAP, CH_REGION_MAP_COMBINED, CHANNEL_TO_REGION
from channel_quality.exclusion import (
    DEFAULT_SQI_THRESHOLD,
    DEFAULT_SCI_THRESHOLD,
    DEFAULT_PSP_THRESHOLD,
    COMBINED_SCI_THRESHOLD,
)

logger = logging.getLogger(__name__)

OXY = "_oxy"
DEOXY = "_deoxy"
FS_HZ = 50.0  # same fixed value as process_file.py

# Every per-file stat column ends in one of these. The sheet writer keeps columns
# by suffix, so a new statistic has to be listed here or it silently disappears.
_STAT_SUFFIXES = ("Mean", "Range", "SD", "CV (%)")
_TASK_META_COLS = ("TaskWindow", "TaskStartBasis", "TaskStartSample", "TaskEndSample", "TaskSeconds")

_METRIC_COLS = ("SQI", "SCI", "PSP")

# cardiac-band amplitude columns written next to SQI/SCI/PSP; older reports lack them
_CARDIAC_COLS = ("CardiacSD_WL1", "CardiacSD_WL2", "CardiacSD")

# gate 0 and the step 1 flag. They don't exclude anything themselves, they decide
# whether the exclusion steps run. SciPspPass is what older reports called gate 0.
_CHAIN_COLS = ("SciPass", "SciPspPass", "GateAFlagged")

# the flags that can actually exclude a channel
_GATE_COLS = ("Flatlined", "PartialDropout", "HardSQIDiscard", "CriterionExcluded")

_DIAGNOSTIC_COLS = ("PartialDropoutFraction",)

# these only affect the cardiac sheets, never exclusion
_CARDIAC_SCI_THRESHOLDS = (0.50, 0.60, 0.70, 0.75, 0.80, 0.90)
_CARDIAC_FLATLINE_RATIO = 0.05  # vs dataset median
_CARDIAC_LOW_SD_RATIO = 0.20    # vs the channel's own median

_CH_TO_BASE_REGION = {ch: region.split("_", 1)[0] for ch, region in CHANNEL_TO_REGION.items()}

_QUALITY_SHEET_FILENAMES = {
    "exclusion_comparison": "exclusion_comparison.csv",
    "exclusion_by_condition": "exclusion_by_condition.csv",
    "exclusion_by_region": "exclusion_by_region.csv",
    "exclusion_by_gate": "exclusion_by_gate.csv",
    "gate_a_funnel": "gate_a_funnel.csv",
    "cardiac_sd_by_threshold": "cardiac_sd_by_sci_threshold.csv",
    "cardiac_sd_by_channel": "cardiac_sd_by_channel.csv",
    "cardiac_sd_flagged": "cardiac_sd_flagged_high_sci_low_sd.csv",
    "cardiac_sd_by_retention_rule": "cardiac_sd_by_retention_rule.csv",
}

_FILENAME_SUFFIX_RE = re.compile(r"(?:_(?:filtered|unfiltered))?_(?:processed|quality_report)\.csv$")
_RAW_EXT_RE = re.compile(r"\.(?:txt|csv|oxy4|oxyproj)$", re.I)
_FILTERED_DIR_RE = re.compile(r"^with_.+_filtering$")
_UNFILTERED_DIR = "no_filtering"
_QUALITY_ONLY_DIR = "channel_quality"
_UNKNOWN = "Unknown"


def _spread_stats(series, label):
    """Range, sample SD and CV (%) = SD / |mean| * 100. CV is NaN when the mean is exactly 0.

    The signal is baseline-corrected so its mean sits near zero and CV blows up
    on tiny shifts; SD and Range are the steadier numbers.
    """
    s = series.dropna()
    if s.empty:
        return {f"{label} Range": np.nan, f"{label} SD": np.nan, f"{label} CV (%)": np.nan}
    mean, sd = s.mean(), s.std()
    return {
        f"{label} Range": s.max() - s.min(),
        f"{label} SD": sd,
        f"{label} CV (%)": abs(sd / mean) * 100 if mean != 0 else np.nan,
    }


def _task_stats(series, label):
    half = len(series) // 2
    return {
        f"{label} Overall Mean": series.mean(),
        f"{label} First Half Mean": series.iloc[:half].mean(),
        f"{label} Second Half Mean": series.iloc[half:].mean(),
        **_spread_stats(series, label),
    }


def _fail_mask(df):
    return df["Status"].astype(str).str.lower().eq("fail")


class StatisticsCalculator:
    def __init__(self, input_base_dir=None):
        self.input_base_dir = Path(input_base_dir) if input_base_dir else None

    # ---- entry points ----

    def collect_dual_pass_statistics(self, output_base_dir):
        """One row per *_processed.csv under output_base_dir, filtered and unfiltered runs both."""
        filtered, unfiltered = self._find_processed_files(Path(output_base_dir))
        logger.info(f"Found {len(filtered)} filtered and {len(unfiltered)} unfiltered processed CSVs")

        rows = [self._summarize_file(p, filtered=True) for p in filtered]
        rows += [self._summarize_file(p, filtered=False) for p in unfiltered]
        rows = [r for r in rows if r]

        if not rows:
            logger.warning("No statistics generated")
            return pd.DataFrame()
        return pd.DataFrame(rows)

    def collect_quality_summary(
        self, output_base_dir,
        sqi_threshold=DEFAULT_SQI_THRESHOLD, sci_threshold=DEFAULT_SCI_THRESHOLD,
        psp_threshold=DEFAULT_PSP_THRESHOLD, combined_sci_threshold=COMBINED_SCI_THRESHOLD,
    ):
        """Aggregate the per-file quality reports into summary tables.

        Reports come from with_<method>_filtering/, no_filtering/ or
        channel_quality/; a recording found in more than one keeps the filtered
        one. The thresholds only drive the cross-method comparison sheets, they
        don't change which channels were excluded when the file was processed.
        cardiac_sd_by_channel is the file to feed back in as
        --channel-median-cardiac-sd-file to turn on the "own history" half of step 1.
        """
        root = Path(output_base_dir)
        reports = self._find_quality_reports(root)
        if not reports:
            logger.warning(f"No quality reports found under {root}")
            return {}

        chunks = []
        for path in reports:
            df = self._read_quality_report(path)
            if df is None:
                continue
            for k, v in self._extract_metadata(path).items():
                df[k] = v
            chunks.append(df)
        if not chunks:
            return {}

        long_df = pd.concat(chunks, ignore_index=True)
        if "Channel" in long_df.columns:
            long_df["Region"] = long_df["Channel"].map(_CH_TO_BASE_REGION).fillna(_UNKNOWN)

        # judge cardiac amplitude on the livelier wavelength, so one healthy
        # wavelength isn't enough to get a channel flagged
        if {"CardiacSD_WL1", "CardiacSD_WL2"} <= set(long_df.columns):
            long_df["CardiacSD"] = long_df[["CardiacSD_WL1", "CardiacSD_WL2"]].max(axis=1)

        ordered = (
            ["Subject", "Timepoint", "Condition", "Region", "SourceFile", "Channel"]
            + list(_METRIC_COLS) + list(_CARDIAC_COLS) + list(_CHAIN_COLS) + list(_GATE_COLS)
            + list(_DIAGNOSTIC_COLS) + ["Status", "Excluded", "Method", "Criterion"]
        )
        long_df = long_df[[c for c in ordered if c in long_df.columns]]

        thresholds = {
            "sqi_threshold": sqi_threshold,
            "sci_threshold": sci_threshold,
            "psp_threshold": psp_threshold,
            "combined_sci_threshold": combined_sci_threshold,
        }
        result = {
            "long": long_df,
            "per_channel": self._per_channel_summary(long_df),
            "per_subject": self._per_subject_summary(long_df),
            "exclusion_comparison": self._exclusion_comparison(long_df, **thresholds),
            "exclusion_by_condition": self._exclusion_by_group(long_df, "Condition", thresholds),
            "exclusion_by_region": self._exclusion_by_group(long_df, "Region", thresholds),
        }

        if any(c in long_df.columns for c in _GATE_COLS):
            result["exclusion_by_gate"] = self._exclusion_by_gate(long_df)
        if any(c in long_df.columns for c in _CHAIN_COLS):
            result["gate_a_funnel"] = self._gate_a_funnel(long_df)

        if "CardiacSD" in long_df.columns:
            cardiac_thresholds = sorted(set(_CARDIAC_SCI_THRESHOLDS) | {sci_threshold})
            result.update({
                "cardiac_sd_by_threshold": self._cardiac_by_sci_threshold(long_df, cardiac_thresholds),
                "cardiac_sd_by_channel": self._cardiac_by_channel(long_df, sci_threshold),
                "cardiac_sd_flagged": self._cardiac_flagged(long_df, sci_threshold),
                "cardiac_sd_by_retention_rule": self._cardiac_by_retention_rule(
                    long_df, sci_threshold, psp_threshold, combined_sci_threshold),
            })
        return result

    # ---- writers ----

    def write_summary_sheets(self, stats_df, output_folder, group_by="Condition"):
        """group_by: "Condition" (summary_<condition>.csv), "Timepoint", or "both"."""
        if stats_df.empty:
            logger.warning("No statistics to write")
            return

        out = Path(output_folder)
        out.mkdir(parents=True, exist_ok=True)

        meta = [c for c in ("Subject", "Timepoint", "Condition", "Filtered", "SourceFile", "TotalSamples",
                            *_TASK_META_COLS) if c in stats_df.columns]
        cols = meta + sorted(c for c in stats_df.columns if c.endswith(_STAT_SUFFIXES))

        stats_df[cols].to_csv(out / "all_subjects_statistics.csv", index=False)

        if "Filtered" in stats_df.columns:
            for value, name in (("Yes", "filtered_statistics.csv"), ("No", "unfiltered_statistics.csv")):
                subset = stats_df[stats_df["Filtered"] == value]
                if not subset.empty:
                    subset[cols].to_csv(out / name, index=False)

        self._write_grouped(stats_df, out, cols, group_by)
        logger.info(f"Wrote summary sheets to {out}")

    def _write_grouped(self, stats_df, out, cols, group_by):
        mode = (group_by or "Condition").strip().lower()
        if mode not in {"condition", "timepoint", "both"}:
            logger.warning(f"Unknown group_by={group_by!r}; falling back to 'Condition'")
            mode = "condition"

        keys = {"condition": ["Condition"], "timepoint": ["Timepoint"], "both": ["Timepoint", "Condition"]}[mode]
        missing = [k for k in keys if k not in stats_df.columns]
        if missing:
            logger.warning(f"Cannot group by {keys}: missing column(s) {missing}; skipping per-group sheets")
            return

        for key, subset in stats_df.dropna(subset=keys).groupby(keys, dropna=True):
            # pandas >= 2 hands back a tuple even for a one-column groupby
            label = "_".join(str(v) for v in (key if isinstance(key, tuple) else (key,)))
            subset[cols].to_csv(out / f"summary_{label}.csv", index=False)

    def write_quality_sheets(self, quality_summary, output_folder):
        if not quality_summary:
            return
        out = Path(output_folder)
        out.mkdir(parents=True, exist_ok=True)
        for name, df in quality_summary.items():
            if df is None or df.empty:
                continue
            path = out / _QUALITY_SHEET_FILENAMES.get(name, f"quality_{name}.csv")
            df.to_csv(path, index=False)
            logger.info(f"Wrote {name} sheet ({len(df)} rows) to {path}")

    # ---- file discovery ----

    @staticmethod
    def _find_processed_files(root):
        filtered, unfiltered = [], []
        for path in sorted(root.rglob("*_processed.csv")):
            if any(_FILTERED_DIR_RE.match(p) for p in path.parts):
                filtered.append(path)
            elif _UNFILTERED_DIR in path.parts:
                unfiltered.append(path)
            else:
                logger.warning(f"Cannot classify {path} (no recognised pipeline subdirectory); skipping")
        return filtered, unfiltered

    @staticmethod
    def _find_quality_reports(root):
        """One report per recording; filtered beats quality-only beats unfiltered."""
        chosen = {}
        for p in sorted(root.rglob("*_quality_report.csv")):
            if any(_FILTERED_DIR_RE.match(part) for part in p.parts):
                priority = 0
            elif _QUALITY_ONLY_DIR in p.parts:
                priority = 1
            elif _UNFILTERED_DIR in p.parts:
                priority = 2
            else:
                continue
            key = (str(p.parent.parent), _FILENAME_SUFFIX_RE.sub("", p.name))
            if key not in chosen or chosen[key][0] > priority:
                chosen[key] = (priority, p)
        return sorted(p for _, p in chosen.values())

    # ---- per-file stats ----

    def _summarize_file(self, csv_path, filtered):
        try:
            df = pd.read_csv(csv_path)
        except (OSError, pd.errors.ParserError) as e:
            logger.error(f"Failed to read {csv_path}: {e}")
            return None
        if df.empty:
            logger.warning(f"Empty CSV: {csv_path}")
            return None

        meta = self._extract_metadata(csv_path)
        meta["Filtered"] = "Yes" if filtered else "No"
        meta["TotalSamples"] = len(df)

        name = _FILENAME_SUFFIX_RE.sub("", csv_path.name)
        ev = get_events(events_from_csv(df), len(df))
        start, end, desc, basis = task_window(ev, determine_task_type(name), len(df), FS_HZ, name)
        meta["TaskWindow"] = desc
        meta["TaskStartBasis"] = basis
        if start is None:
            logger.warning(f"{csv_path.name}: {desc}; statistics left blank")
            return meta
        if basis != "marker":
            logger.info(f"{csv_path.name}: task start not read from a marker ({desc})")
        meta["TaskStartSample"], meta["TaskEndSample"] = start, end
        meta["TaskSeconds"] = round((end - start) / FS_HZ, 2)

        task_df = df.iloc[start:end]
        return {**meta, **self._grand_stats(task_df), **self._region_stats(task_df)}

    @staticmethod
    def _grand_stats(task):
        out = {}
        for kind, col in (("Oxy", "grand_oxy"), ("Deoxy", "grand_deoxy")):
            if col in task.columns:
                out.update(_task_stats(task[col], f"Grand {kind}"))
        return out

    @staticmethod
    def _region_stats(task):
        out = {}
        for region in list(CH_REGION_MAP) + list(CH_REGION_MAP_COMBINED):
            for kind, sfx in (("Oxy", OXY), ("Deoxy", DEOXY)):
                if f"{region}{sfx}" in task.columns:
                    out.update(_task_stats(task[f"{region}{sfx}"], f"{region} {kind}"))
        return out

    # ---- quality report aggregation ----

    @staticmethod
    def _read_quality_report(path):
        try:
            df = pd.read_csv(path)
        except (OSError, pd.errors.ParserError) as e:
            logger.warning(f"Failed to read quality report {path}: {e}")
            return None
        df["Channel"] = pd.to_numeric(df["Channel"], errors="coerce").astype("Int64")
        for col in (*_METRIC_COLS, *_CARDIAC_COLS, *_DIAGNOSTIC_COLS):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        for col in (*_CHAIN_COLS, *_GATE_COLS):
            if col in df.columns:
                df[col] = df[col].astype(str).str.lower().eq("true")
        return df.dropna(subset=["Channel"])

    @staticmethod
    def _per_channel_summary(long_df):
        metrics = [c for c in _METRIC_COLS if c in long_df.columns]
        grouped = long_df.groupby("Channel")
        agg = grouped[metrics].agg(["mean", "median", "min", "max"])
        agg.columns = [f"{m}_{stat}" for m, stat in agg.columns]
        agg["n_observations"] = grouped.size()

        if "Status" in long_df.columns:
            pct = long_df.assign(_fail=_fail_mask(long_df)).groupby("Channel")["_fail"].mean().mul(100).round(2)
            agg["pct_failed_active_criterion"] = pct
        return agg.reset_index()

    @staticmethod
    def _per_subject_summary(long_df):
        metrics = [c for c in _METRIC_COLS if c in long_df.columns]
        grouped = long_df.groupby("Subject")
        agg = grouped[metrics].agg(["mean", "median"])
        agg.columns = [f"{m}_{stat}" for m, stat in agg.columns]
        agg["n_files"] = grouped["SourceFile"].nunique() if "SourceFile" in long_df.columns else grouped.size()
        agg["n_channel_observations"] = grouped.size()

        if "Status" in long_df.columns:
            failed = long_df.assign(_fail=_fail_mask(long_df)).groupby("Subject")["_fail"].sum()
            agg["n_failed_active_criterion"] = failed.astype(int)
            agg["pct_failed_active_criterion"] = (
                agg["n_failed_active_criterion"] / agg["n_channel_observations"] * 100).round(2)
        return agg.reset_index().sort_values("Subject")

    @staticmethod
    def _exclusion_comparison(long_df, sqi_threshold, sci_threshold, psp_threshold, combined_sci_threshold):
        """Exclusion rate per criterion, re-evaluated on the raw metrics whatever ran at
        processing time (that's Status/Excluded). NaN counts as a fail."""
        if long_df.empty:
            return pd.DataFrame()

        n = len(long_df)

        def row(method, desc, fail):
            excluded = int(fail.sum())
            return {"Method": method, "Criterion": desc, "N_Channels": n, "N_Excluded": excluded,
                    "Pct_Excluded": round(100.0 * excluded / n, 2) if n else 0.0}

        rows = []
        if "SQI" in long_df.columns:
            sqi = long_df["SQI"]
            rows.append(row("SQI", f"SQI < {sqi_threshold}", (sqi < sqi_threshold) | sqi.isna()))
        if "SCI" in long_df.columns:
            sci = long_df["SCI"]
            rows.append(row("SCI", f"SCI < {sci_threshold}", (sci < sci_threshold) | sci.isna()))
        if "PSP" in long_df.columns:
            psp = long_df["PSP"]
            rows.append(row("PSP", f"PSP < {psp_threshold}", (psp < psp_threshold) | psp.isna()))
        if "SCI" in long_df.columns and "PSP" in long_df.columns:
            sci, psp = long_df["SCI"], long_df["PSP"]
            rows.append(row(
                "SCI+PSP", f"SCI < {combined_sci_threshold} OR PSP < {psp_threshold}",
                (sci < combined_sci_threshold) | (psp < psp_threshold) | sci.isna() | psp.isna(),
            ))
        return pd.DataFrame(rows)

    @classmethod
    def _exclusion_by_group(cls, long_df, group_col, thresholds):
        if long_df.empty or group_col not in long_df.columns:
            return pd.DataFrame()

        rows = []
        for value in sorted(long_df[group_col].dropna().unique()):
            subset = long_df[long_df[group_col] == value]
            if subset.empty:
                continue
            for _, r in cls._exclusion_comparison(subset, **thresholds).iterrows():
                rows.append({group_col: value, **r.to_dict()})
        return pd.DataFrame(rows)

    @staticmethod
    def _exclusion_by_gate(long_df):
        """Per gate: how many (file, channel) rows it caught, and how many no other gate caught.

        A channel can trip several gates, so N_Caught doesn't sum to the final fail count.
        """
        n = len(long_df)
        if n == 0:
            return pd.DataFrame()

        labels = {
            "Flatlined": "Flatlined (step 2: whole-file dead check)",
            "PartialDropout": "PartialDropout (step 3: windowed dead check)",
            "HardSQIDiscard": "HardSQIDiscard (step 4: SQI tiebreaker)",
            "CriterionExcluded": "Active criterion (independent of the chain)",
        }
        present = [c for c in _GATE_COLS if c in long_df.columns]
        flags = {c: long_df[c].fillna(False) for c in present}

        rows = []
        for col in present:
            caught = flags[col]
            others = [flags[o] for o in present if o != col]
            alone = caught & ~pd.concat(others, axis=1).any(axis=1) if others else caught
            rows.append({
                "Gate": labels.get(col, col),
                "N_Channels": n,
                "N_Caught": int(caught.sum()),
                "Pct_Caught": round(100.0 * caught.sum() / n, 2),
                "N_Caught_By_This_Gate_Alone": int(alone.sum()),
            })

        if "Status" in long_df.columns:
            fail = int(_fail_mask(long_df).sum())
            rows.append({"Gate": "Any (final Status == fail)", "N_Channels": n, "N_Caught": fail,
                         "Pct_Caught": round(100.0 * fail / n, 2), "N_Caught_By_This_Gate_Alone": np.nan})
        return pd.DataFrame(rows)

    @staticmethod
    def _gate_a_funnel(long_df):
        """How many rows reach each stage of the gate chain, and how many flagged ones the chain excluded."""
        n = len(long_df)
        if n == 0:
            return pd.DataFrame()

        rows = [{"Stage": "Total channel observations", "N": n, "Pct_Of_Total": 100.0}]

        gate0 = next((c for c in ("SciPass", "SciPspPass") if c in long_df.columns), None)
        if gate0 is None:
            return pd.DataFrame(rows)
        passed = long_df[gate0].fillna(False)
        label = "SCI precondition" if gate0 == "SciPass" else "SCI/PSP precondition"
        rows.append({"Stage": f"Cleared gate 0 ({label})",
                     "N": int(passed.sum()), "Pct_Of_Total": round(100.0 * passed.sum() / n, 2)})

        if "GateAFlagged" not in long_df.columns:
            return pd.DataFrame(rows)
        flagged = long_df["GateAFlagged"].fillna(False)
        rows.append({"Stage": "Flagged by step 1 (weak vs. dataset/own history)",
                     "N": int(flagged.sum()), "Pct_Of_Total": round(100.0 * flagged.sum() / n, 2)})

        chain = [c for c in ("Flatlined", "PartialDropout", "HardSQIDiscard") if c in long_df.columns]
        if chain and flagged.any():
            via_chain = pd.concat([long_df[c].fillna(False) for c in chain], axis=1).any(axis=1)
            n_flagged = int(flagged.sum())
            n_excluded = int((flagged & via_chain).sum())
            rows.append({"Stage": "  -> excluded by the chain (steps 2-4)",
                         "N": n_excluded, "Pct_Of_Total": round(100.0 * n_excluded / n, 2)})
            rows.append({"Stage": "  -> kept despite the flag",
                         "N": n_flagged - n_excluded, "Pct_Of_Total": round(100.0 * (n_flagged - n_excluded) / n, 2)})
        return pd.DataFrame(rows)

    # ---- cardiac-band amplitude sheets ----

    @staticmethod
    def _cardiac_by_sci_threshold(long_df, thresholds):
        """CardiacSD among channels kept at each SCI cutoff; low-end percentiles climb as it tightens."""
        if long_df.empty or "SCI" not in long_df.columns or "CardiacSD" not in long_df.columns:
            return pd.DataFrame()
        valid = long_df.dropna(subset=["SCI"])
        total = len(valid)
        rows = []
        for thr in sorted({float(t) for t in thresholds}):
            keep = valid[valid["SCI"] > thr]
            sd = keep["CardiacSD"].dropna()
            rows.append({
                "SCI_Threshold": thr, "N_Channels": total, "N_Retained": len(keep),
                "Pct_Retained": round(100.0 * len(keep) / total, 2) if total else np.nan,
                "N_Discarded": total - len(keep),
                "CardiacSD_Median": round(float(sd.median()), 6) if len(sd) else np.nan,
                "CardiacSD_P05": round(float(sd.quantile(0.05)), 6) if len(sd) else np.nan,
                "CardiacSD_P95": round(float(sd.quantile(0.95)), 6) if len(sd) else np.nan,
                "CardiacSD_Min": round(float(sd.min()), 6) if len(sd) else np.nan,
            })
        return pd.DataFrame(rows)

    @staticmethod
    def _cardiac_by_channel(long_df, sci_threshold):
        """Per-channel CardiacSD among SCI > threshold rows, low to high, as a pct of the dataset median.

        Channel / CardiacSD_Median are exactly the per-channel baseline step 1
        wants, so this file can go straight back in as --channel-median-cardiac-sd-file.
        """
        if long_df.empty or "SCI" not in long_df.columns or "CardiacSD" not in long_df.columns:
            return pd.DataFrame()
        r = long_df.dropna(subset=["SCI", "CardiacSD"])
        r = r[r["SCI"] > sci_threshold]
        if r.empty:
            return pd.DataFrame()
        out = r.groupby("Channel")["CardiacSD"].agg(
            N="size", CardiacSD_Median="median",
            CardiacSD_P05=lambda s: s.quantile(0.05), CardiacSD_Min="min",
        ).reset_index()
        dataset_median = float(r["CardiacSD"].median())
        out["Pct_Of_Dataset_Median"] = (
            (out["CardiacSD_Median"] / dataset_median * 100).round(1) if dataset_median else np.nan)
        return out.sort_values("CardiacSD_Median").reset_index(drop=True)

    @staticmethod
    def _cardiac_flagged(long_df, sci_threshold, flatline_ratio=_CARDIAC_FLATLINE_RATIO,
                         low_sd_ratio=_CARDIAC_LOW_SD_RATIO):
        """SCI > threshold rows with dead or weak cardiac SD.

        flat_line / weak_for_channel are this sheet's own checks and never exclude
        anything; the Excluded_By_* columns show whether the pipeline's real gates
        fired. A row flagged here but False on every real gate is the "channel 13"
        pattern: borderline without ever tripping a gate.
        """
        if long_df.empty or "SCI" not in long_df.columns or "CardiacSD" not in long_df.columns:
            return pd.DataFrame()
        kept = long_df.dropna(subset=["SCI", "CardiacSD"])
        kept = kept[kept["SCI"] > sci_threshold].copy()
        if kept.empty:
            return pd.DataFrame()
        dataset_median = float(kept["CardiacSD"].median())
        kept["Channel_Median_SD"] = kept.groupby("Channel")["CardiacSD"].transform("median")
        kept["Dataset_Median_SD"] = dataset_median
        kept["flat_line"] = kept["CardiacSD"] < flatline_ratio * dataset_median
        kept["weak_for_channel"] = kept["CardiacSD"] < low_sd_ratio * kept["Channel_Median_SD"]
        flagged = kept[kept["flat_line"] | kept["weak_for_channel"]].rename(columns={
            "GateAFlagged": "Flagged_By_Step1",
            "Flatlined": "Excluded_By_Flatline_Gate",
            "PartialDropout": "Excluded_By_PartialDropout_Gate",
            "HardSQIDiscard": "Excluded_By_HardSQI_Gate",
            "CriterionExcluded": "Excluded_By_Active_Criterion",
        })
        cols = [c for c in (
            "Subject", "Timepoint", "Condition", "Region", "SourceFile", "Channel",
            "SCI", "PSP", "SQI", "CardiacSD", "CardiacSD_WL1", "CardiacSD_WL2",
            "Channel_Median_SD", "Dataset_Median_SD", "flat_line", "weak_for_channel",
            "Flagged_By_Step1", "Excluded_By_Flatline_Gate", "Excluded_By_PartialDropout_Gate",
            "Excluded_By_HardSQI_Gate", "Excluded_By_Active_Criterion", "Status", "Excluded",
        ) if c in flagged.columns]
        return flagged[cols].sort_values("CardiacSD").reset_index(drop=True)

    @staticmethod
    def _cardiac_by_retention_rule(long_df, sci_threshold, psp_threshold, combined_sci_threshold,
                                   flatline_ratio=_CARDIAC_FLATLINE_RATIO):
        """Does adding PSP to an SCI cutoff drop the flat channels SCI alone keeps?

        N_Flatline counts kept rows with CardiacSD under flatline_ratio * dataset
        median. NaN metrics count as not retained. The last row uses Status, the
        full pipeline outcome (chain plus active criterion).
        """
        if long_df.empty or "SCI" not in long_df.columns or "CardiacSD" not in long_df.columns:
            return pd.DataFrame()
        v = long_df.dropna(subset=["SCI", "CardiacSD"]).copy()
        if v.empty:
            return pd.DataFrame()
        total = len(v)
        flat_cut = flatline_ratio * float(v["CardiacSD"].median())

        def summarise(rule, desc, mask):
            ret = v[mask]
            sd = ret["CardiacSD"]
            return {
                "Rule": rule, "Criterion": desc, "N_Total": total, "N_Retained": len(ret),
                "Pct_Retained": round(100.0 * len(ret) / total, 2) if total else np.nan,
                "N_Flatline": int((sd < flat_cut).sum()),
                "CardiacSD_Median": round(float(sd.median()), 6) if len(sd) else np.nan,
                "CardiacSD_P05": round(float(sd.quantile(0.05)), 6) if len(sd) else np.nan,
                "CardiacSD_Min": round(float(sd.min()), 6) if len(sd) else np.nan,
            }

        rows = [summarise("SCI", f"SCI >= {sci_threshold}", v["SCI"] >= sci_threshold)]
        if "PSP" in v.columns:
            rows.append(summarise("PSP", f"PSP >= {psp_threshold}", v["PSP"] >= psp_threshold))
            rows.append(summarise(
                "SCI+PSP", f"SCI >= {combined_sci_threshold} AND PSP >= {psp_threshold}",
                (v["SCI"] >= combined_sci_threshold) & (v["PSP"] >= psp_threshold),
            ))
        if "Status" in v.columns:
            rows.append(summarise("Full pipeline", "Status == pass (as processed)",
                                  v["Status"].astype(str).str.lower().eq("pass")))
        return pd.DataFrame(rows)

    # ---- metadata from the path ----

    def _extract_metadata(self, path):
        return {
            "Subject": self._subject(path), "Timepoint": self._visit(path),
            "Condition": self._condition(path.name), "SourceFile": path.name,
        }

    @staticmethod
    def _subject(path):
        m = re.search(r"AUT_\d{3}", str(path))
        return m.group(0) if m else _UNKNOWN

    @staticmethod
    def _visit(path):
        # V<digits> anywhere in the path, but not glued to letters (WL1, MOVE)
        m = re.search(r"(?<![A-Za-z])V(\d+)(?![A-Za-z])", str(path))
        if m:
            return f"V{m.group(1)}"
        logger.warning(f"Could not extract Timepoint from {path.name!r}; using {_UNKNOWN!r}")
        return _UNKNOWN

    @staticmethod
    def _condition(filename):
        clean = _FILENAME_SUFFIX_RE.sub("", filename)
        clean = _RAW_EXT_RE.sub("", clean)
        clean = re.sub(r"^[A-Za-z]+_\d+_", "", clean, count=1)  # subject prefix
        clean = re.sub(r"^[Vv]\d+_", "", clean, count=1)        # visit prefix
        clean = re.split(r"_O[DS](?:_|$)", clean, maxsplit=1, flags=re.I)[0]  # cut at the optics marker

        prev = None
        while prev != clean:
            prev = clean
            clean = re.sub(r"_(?:correct(?:ed)?|[Vv]\d+)$", "", clean, flags=re.I)

        tokens = [t for t in clean.split("_") if t]
        if not tokens:
            logger.warning(f"Could not extract Condition from {filename!r}; using {_UNKNOWN!r}")
            return _UNKNOWN
        return "_".join(StatisticsCalculator._normalize_token(t) for t in tokens)

    @staticmethod
    def _normalize_token(tok):
        if re.fullmatch(r"(?:DT|ST)\d*", tok, re.I):
            return tok.upper()
        return tok[:1].upper() + tok[1:].lower()
