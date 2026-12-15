import logging
import re

import pandas as pd

logger = logging.getLogger(__name__)

POST_WALK_TRIM_S = 3.0
TAIL_S = 10.0
BASELINE_S = 20.0

_WALK = ['W1', 'WALK', 'START_WALK', 'WALKING']
_START = ['S2', 'START', 'TASK_START', 'GO']
WALK_EVENTS = {
    'DT': _WALK, 'ST': _WALK, 'LongWalk': _WALK,
    'fTurn': _START, 'Obstacle': _START, 'Navigation': _START,
    'LShape': ['W1', 'WALK', 'START_WALK', 'S3'],
}
TASK_KIND = {
    'DT': 'long_walk', 'ST': 'long_walk', 'LongWalk': 'long_walk',
    'fTurn': 'event_dependent', 'LShape': 'event_dependent',
    'Obstacle': 'event_dependent', 'Navigation': 'event_dependent',
}
MIN_EVENTS = {'fTurn': 3, 'LShape': 3, 'Obstacle': 3, 'Navigation': 2}
_BAD_LABELS = {'', 'NAN', 'NONE', 'NULL'}


def determine_task_type(name):
    s = name.upper()
    if "FTURN" in s or "F_TURN" in s:
        return "fTurn"
    if "LSHAPE" in s or "L_SHAPE" in s:
        return "LShape"
    if "OBSTACLE" in s:
        return "Obstacle"
    # lookarounds, not \b: underscore counts as a word char there
    if "NAVIGATION" in s or re.search(r'(?<![A-Z])NAV(?![A-Z])', s):
        return "Navigation"
    if re.search(r'(?<![A-Z])DT(?![A-Z])', s):
        return "DT"
    if re.search(r'(?<![A-Z])ST(?![A-Z])', s):
        return "ST"
    if "WALK" in s:
        return "LongWalk"
    return "Unknown"


def timing(name):
    task = 60.0 if re.search(r'(?<![A-EG-Z])TURN', name.upper()) else 120.0
    return {'base': BASELINE_S, 'task': task, 'tail': TAIL_S, 'total': BASELINE_S + task + TAIL_S}


def get_events(events, n):
    """One upper-cased marker per sample, sorted, nothing past the end of the data."""
    if events is None or events.empty or not {'Event', 'Sample number'} <= set(events.columns):
        return pd.DataFrame(columns=['Sample number', 'Event'])
    ev = events.loc[events['Event'].notna(), ['Sample number', 'Event']].copy()
    ev['Sample number'] = pd.to_numeric(ev['Sample number'], errors='coerce')
    ev = ev.dropna(subset=['Sample number'])
    ev['Event'] = ev['Event'].astype(str).str.strip().str.upper()
    ev = ev[~ev['Event'].isin(_BAD_LABELS) & (ev['Sample number'] <= n)]
    return ev.drop_duplicates('Sample number').sort_values('Sample number').reset_index(drop=True)


def events_from_csv(df):
    """Markers from a processed CSV: row number is the sample, several markers on a row are ';'-joined."""
    if 'Event' not in df.columns:
        return pd.DataFrame(columns=['Sample number', 'Event'])
    rows = [(i, label) for i, cell in enumerate(df['Event'].fillna('').astype(str)) for label in cell.split(';')]
    return pd.DataFrame(rows, columns=['Sample number', 'Event'])


def task_ok(task, ev):
    if TASK_KIND.get(task) != 'event_dependent':
        return True
    if len(ev) < MIN_EVENTS[task]:
        return False
    return task == 'LShape' or 'S1' in ev['Event'].values


def _walk_bounds(ev, task, fs, name):
    """(baseline start, walk start, task end or None, how the start was found) for DT/ST/LongWalk."""
    if TASK_KIND.get(task) != 'long_walk':
        return None
    smp, lab = ev['Sample number'], ev['Event']

    def first(names):
        hit = smp[lab.isin(names)]
        return int(hit.iloc[0]) if not hit.empty else None

    s1, s2, w1 = first(['S1']), first(['S2']), first(WALK_EVENTS[task])
    if s1 is None and s2 is None and w1 is None:
        return None

    t = timing(name)
    base_n, task_n = int(t['base'] * fs), int(t['task'] * fs)

    def close(a, b, ref):
        return abs(a - b) / fs <= 0.5 * max(ref, 1.0)

    # a W1/S2 marker only counts if it lands within 50% of where the protocol
    # says it should be; otherwise the start is inferred from S1 (or S2)
    if s1 is not None:
        start, how = s1 + base_n, "inferred from S1 + 20 s"
    elif s2 is not None:
        start, how = s2 - task_n, f"inferred from S2 - {t['task']:.0f} s"
    else:
        start, how = w1, "marker"
    guess = start

    for marker in (w1, s2):
        if marker is not None and close(marker, guess, t['base']):
            start, how = marker, "marker"
            break
    if w1 is not None and w1 != start:
        logger.warning("%s: W1 marker at sample %d doesn't fit the protocol timing; using %d", name, w1, start)

    end = s2 if s2 is not None and s2 > start and close(s2, start + task_n, t['task']) else None
    base_start = s1 if s1 is not None else start - base_n
    return base_start, start, end, how


def _walk_start(ev, task):
    names = WALK_EVENTS.get(task)
    if names is None:
        return None
    smp, lab = ev['Sample number'], ev['Event']

    for name in names:
        hit = smp[lab == name]
        if not hit.empty:
            return int(hit.iloc[0])

    def after(s):
        nxt = smp[smp > s]
        return int(nxt.iloc[0]) if not nxt.empty else None

    s1 = smp[lab == 'S1']
    s1 = s1.iloc[0] if not s1.empty else None
    kind = TASK_KIND.get(task)
    if kind == 'long_walk':
        s_any = smp[lab.str.match(r'S[1-9]')]
        if len(s_any) >= 2:
            return int(s_any.iloc[1])
        if s1 is not None and after(s1) is not None:
            return after(s1)
    elif kind == 'event_dependent' and s1 is not None:
        s2 = smp[(lab == 'S2') & (smp > s1)]
        if not s2.empty:
            return int(s2.iloc[0])
        if after(s1) is not None:
            return after(s1)

    if task == 'LShape' and (lab == 'S2').any():
        s2 = smp[lab == 'S2'].iloc[0]
        w1 = smp[(lab == 'W1') & (smp > s2)]
        if not w1.empty:
            return int(w1.iloc[0])
        if after(s2) is not None:
            return after(s2)

    if len(ev) >= 2:
        return int(smp.iloc[1])
    return None


def od_baseline_window(ev, task, n, fs, name):
    """(start, end) used to reference OD -> delta-OD, or None for the whole-record mean."""
    min_span = max(1, int(fs))

    def clamp(a, b):
        a = int(max(0, min(a, n - 1)))
        b = int(max(0, min(b, n)))
        return (a, b) if b - a >= min_span else None

    base = int(timing(name)['base'] * fs)
    if not ev.empty:
        smp, lab = ev['Sample number'], ev['Event']
        if task == 'LShape' and len(ev) >= 3:
            if w := clamp(smp.iloc[1], smp.iloc[2]):
                return w
        if TASK_KIND.get(task) == 'long_walk':
            bounds = _walk_bounds(ev, task, fs, name)
            if bounds and (w := clamp(bounds[0], bounds[1])):
                return w
        elif (lab == 'S1').any():
            s1 = smp[lab == 'S1'].iloc[0]
            for label in ('W1', 'S2'):
                nxt = smp[(lab == label) & (smp > s1)]
                if not nxt.empty and (w := clamp(s1, nxt.iloc[0])):
                    return w
            if w := clamp(s1, s1 + base):
                return w
    return clamp(0, base)


def baseline_window(ev, task, n, fs, name):
    """((start, end) or None, description) of the baseline that gets subtracted.

    None means leave the data uncorrected. Raises ValueError like the PFC
    pipeline: an L-Shape without three ordered markers, or an event-dependent
    task with no S1 followed by W1/S2.
    """
    if ev.empty:
        return _baseline_from_end(n, fs, name)

    smp, lab = ev['Sample number'], ev['Event']
    if task == 'LShape':
        if len(ev) < 3 or smp.iloc[2] <= smp.iloc[1]:
            raise ValueError("L-Shape baseline needs 3 ordered event markers")
        return (int(smp.iloc[1]), int(smp.iloc[2])), "LShape: markers 2->3"

    if TASK_KIND.get(task) == 'long_walk':
        bounds = _walk_bounds(ev, task, fs, name)
        if bounds and bounds[1] > bounds[0]:
            return (int(bounds[0]), int(bounds[1])), f"{task}: S1/walk-start bounds"
        return _baseline_from_end(n, fs, name)

    if (lab == 'S1').any():
        s1 = smp[lab == 'S1'].iloc[0]
        for label in ('W1', 'S2'):
            nxt = smp[(lab == label) & (smp > s1)]
            if not nxt.empty:
                return (int(s1), int(nxt.iloc[0])), f"{task}: S1->{label}"
    raise ValueError("no usable baseline markers (S1 followed by W1/S2)")


def _baseline_from_end(n, fs, name):
    # no markers, so count back from the end of the recording using the protocol lengths
    t = timing(name)
    if n < int(t['base'] * fs):
        return None, "no markers and recording shorter than the baseline; not corrected"

    def clip(x):
        return max(0, min(n - 1, int(x)))

    marks = sorted({clip(n - t['total'] * fs),
                    clip(n - (t['total'] - t['base']) * fs),
                    clip(n - t['tail'] * fs)})
    if len(marks) < 3 or marks[1] - marks[0] < int(2 * fs):
        start = max(0, n - int(t['total'] * fs))
        marks = [start, start + int(2 * fs)]
    logger.warning("%s: no baseline markers, using timing from end of recording", name)
    return (int(marks[0]), int(marks[1])), "no markers; timed back from the end of the recording"


def task_window(ev, task, n, fs, name, trim_s=POST_WALK_TRIM_S, tail_s=TAIL_S):
    """(start, stop, description, basis); start and stop are None when there's no usable window."""
    limit = n - int(round(tail_s * fs))

    def finish(start, stop, basis, how):
        stop = min(stop, limit)
        if stop - start < int(fs):
            return None, None, f"{task}: {how}; task window too short ({max(stop - start, 0)} samples from {start})", basis
        return start, stop, f"{task}: {how}; task {start} -> {stop} (last {tail_s:g} s dropped)", basis

    def from_end(why):
        t = timing(name)
        if n < int(t['total'] * fs):
            return None, None, f"{task}: {why}; recording shorter than the {t['total']:g} s protocol", "time-based fallback"
        walk = int(n - (t['total'] - t['base']) * fs)
        start = max(0, walk + int(round(trim_s * fs)))
        stop = n
        if TASK_KIND.get(task) == 'long_walk':
            stop = max(start, int(n - t['tail'] * fs))
        return finish(start, stop, "time-based fallback", f"{why}; timed back from the end of the recording")

    if ev.empty:
        return from_end("no markers")

    end, basis = None, "marker"
    bounds = _walk_bounds(ev, task, fs, name)
    if bounds:
        _, walk, end, basis = bounds
    else:
        walk = _walk_start(ev, task)
        if walk is not None and not ev['Event'].isin(WALK_EVENTS.get(task, [])).any():
            basis = "inferred from S-markers"
    if walk is None:
        return from_end("no walk-start marker")

    start = walk + int(round(trim_s * fs))
    if start >= n:
        return from_end("walk start past the end of the recording")

    # Same quirk as the PFC code: the range below starts AT the walk start, so a
    # walk-start marker pulls the cut to marker + 1 and the trim only applies to
    # an inferred start.
    smp, lab = ev['Sample number'], ev['Event']
    hits = smp[(smp >= walk) & (smp < start) & lab.isin(WALK_EVENTS.get(task, []))]
    if not hits.empty:
        start = int(hits.max()) + 1

    stop = n
    if end is not None:
        if end > start:
            stop = min(end, n)
    elif TASK_KIND.get(task) == 'long_walk':
        candidate = walk + int(timing(name)['task'] * fs)
        if candidate > start:
            stop = min(candidate, n)
    return finish(start, stop, basis, f"walk start {walk} ({basis})")
