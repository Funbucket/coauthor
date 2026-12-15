"""Audit CoAuthor's displayed waiting times and short-run writing responses."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from audit_suggestion_exposure import WORKBOOK, workbook_rows


HORIZONS = (5, 10, 20)


@dataclass
class Display:
    requested: int
    age: float
    document_units: int
    number: int
    shown: int = 0
    decision: int = 0
    closed: int = 0
    wait_typing: int = 0
    prior_chars: int = 0
    prior_deletes: int = 0
    post_chars: tuple = ()
    next_request_20s: bool = False
    accepted_10s: bool = False

    @property
    def wait(self):
        return (self.shown - self.requested) / 1000


def count_in_windows(times, amounts, starts, ends):
    """Count events in intervals of the form (start, end]."""
    cumulative = np.r_[0, np.cumsum(amounts, dtype=np.int64)]
    return (cumulative[np.searchsorted(times, ends, side="right")]
            - cumulative[np.searchsorted(times, starts, side="right")])


def trace(path):
    counts = Counter()
    displays, requests, edit_times, inserted, deleted = [], [], [], [], []
    pending = active = None
    uncertain_until = 0
    with path.open() as stream:
        for line in stream:
            event = json.loads(line)
            name = event["eventName"]
            now = event["eventTimestamp"]
            if name == "system-initialize":
                initialized = now
                document_units = len(event["currentDoc"].encode("utf-16-le", errors="surrogatepass")) // 2
            elif name == "suggestion-get":
                if active is not None:
                    active.closed = now
                active = None
                requests.append(now)
                if pending is not None or now <= uncertain_until:
                    counts["requests_in_ambiguous_sequence"] += 1 + (pending is not None)
                    pending = None
                    uncertain_until = now + 8000
                else:
                    pending = Display(now, (now - initialized) / 1000, document_units, len(requests))
            elif name == "suggestion-reopen":
                active = None
                if pending is not None:
                    counts["requests_interrupted_by_reopen"] += 1
                    uncertain_until = now + 8000
                    pending = None
            elif name == "suggestion-open":
                active = None
                if pending is None:
                    counts["unmatched_displays"] += 1
                elif now > pending.requested and event["currentSuggestions"]:
                    pending.shown = now
                    displays.append(pending)
                    active = pending
                else:
                    counts["empty_or_invalid_displays"] += 1
                pending = None
            elif name == "suggestion-select" and active is not None:
                active.decision = now
                active.closed = now
                active = None
            elif name == "suggestion-close":
                if active is not None:
                    active.closed = now
                active = None
            elif name == "suggestion-fail" and pending is not None:
                counts["logged_failed_requests"] += 1
                pending = None

            if name in {"text-insert", "text-delete"} and (raw := event["textDelta"]):
                operations = (json.loads(raw) if isinstance(raw, str) else raw)["ops"]
                removals = sum(op.get("delete", 0) for op in operations)
                values = [op["insert"] for op in operations if "insert" in op]
                document_units += sum(len(value.encode("utf-16-le", errors="surrogatepass")) // 2
                                      if isinstance(value, str) else 1 for value in values) - removals
                if event["eventSource"] == "user":
                    additions = sum(char.isalnum() for value in values if isinstance(value, str) for char in value)
                    if additions or removals:
                        edit_times.append(now)
                        inserted.append(additions)
                        deleted.append(removals)

    counts["requests"] = len(requests)
    counts["pending_at_end"] = int(pending is not None)
    counts["sessions_with_requests"] = int(bool(requests))
    times = np.asarray(edit_times)
    order = np.argsort(times, kind="stable")
    times, inserted, deleted = times[order], np.asarray(inserted)[order], np.asarray(deleted)[order]
    starts = np.asarray([display.requested for display in displays])
    shown = np.asarray([display.shown for display in displays])
    during = count_in_windows(times, inserted, starts, np.maximum(starts, shown - 1))
    prior_chars = count_in_windows(times, inserted, starts - 5000, starts - 1)
    prior_deletes = count_in_windows(times, deleted, starts - 5000, starts - 1)
    post = [count_in_windows(times, inserted, starts, starts + horizon * 1000) for horizon in HORIZONS]
    for index, display in enumerate(displays):
        display.wait_typing = int(during[index])
        display.prior_chars = int(prior_chars[index])
        display.prior_deletes = int(prior_deletes[index])
        display.post_chars = tuple(int(amounts[index]) for amounts in post)
        display.next_request_20s = (display.number < len(requests)
                                    and requests[display.number] - display.requested <= 20000)
        display.accepted_10s = 0 < display.decision - display.requested <= 10000
    return displays, counts


def load(root):
    rows, counts = [], Counter()
    for sheet in (1, 2):
        header, *records = workbook_rows(root / WORKBOOK, sheet)
        columns = {name: col for col, name in header.items()}
        for record in records:
            session = record.get(columns["session_id"])
            if not session:
                continue
            displays, session_counts = trace(root / "coauthor-v1.0" / f"{session}.jsonl")
            counts.update(session_counts)
            counts["sessions"] += 1
            for display in displays:
                rows.append(dict(vars(display), wait=display.wait, session=session,
                                 writer=record[columns["worker_id"]], prompt=record[columns["prompt_code"]],
                                 condition=float(record[columns["temperature"]])))
    return rows, dict(counts)


def design_controls(rows, *, prior=True):
    controls = [[np.log1p(row["document_units"]), np.log1p(row["age"]), row["condition"]] for row in rows]
    if prior:
        for values, row in zip(controls, rows):
            values.extend((np.log1p(row["prior_chars"]), np.log1p(row["prior_deletes"])))
    same_utc_day = np.asarray([row["requested"] // 86400000 for row in rows])
    _, day = np.unique(same_utc_day, return_inverse=True)
    return np.column_stack((controls, np.eye(day.max() + 1)[day, 1:]))


def within_fit(rows, predictor, outcome, *, prior=True):
    _, block = np.unique([f'{row["writer"]}|{row["prompt"]}' for row in rows], return_inverse=True)
    _, writer = np.unique([row["writer"] for row in rows], return_inverse=True)
    values = np.column_stack((predictor, design_controls(rows, prior=prior), outcome))
    sizes = np.bincount(block)
    sums = np.zeros((len(sizes), values.shape[1]))
    np.add.at(sums, block, values)
    informative = sizes[block] > 1
    values = (values - (sums / sizes[:, None])[block])[informative]
    _, writer = np.unique(writer[informative], return_inverse=True)
    x, y = values[:, :-1], values[:, -1]
    rank = np.linalg.matrix_rank(x)
    bread = np.linalg.pinv(x.T @ x, hermitian=True)
    beta = bread @ x.T @ y
    scores = np.zeros((writer.max() + 1, x.shape[1]))
    np.add.at(scores, writer, x * (y - x @ beta)[:, None])
    g, n, blocks = len(scores), len(y), int((sizes > 1).sum())
    correction = g / (g - 1) * (n - 1) / (n - blocks - rank)
    se = float(np.sqrt(correction * np.square(scores @ bread[:, 0]).sum()))
    return {"estimate": float(beta[0]), "ci95": [float(beta[0] - 2 * se), float(beta[0] + 2 * se)],
            "clustered_t_squared": (float(beta[0]) / se) ** 2, "n_with_overlap": n,
            "n_before_overlap": len(rows), "writer_clusters": g, "writer_prompt_blocks": blocks,
            "outcome_mean_with_overlap": float(np.asarray(outcome)[informative].mean())}


def peer_window(rows, first, minutes, *, field="wait"):
    by_writer = defaultdict(list)
    for row in rows:
        by_writer[row["writer"]].append(row)
    requested = np.asarray([row["requested"] for row in first])
    writers = np.asarray([row["writer"] for row in first])
    total, peer_count = np.zeros(len(first)), np.zeros(len(first), dtype=int)
    for writer, points in by_writer.items():
        points.sort(key=lambda row: row["requested"])
        times = [p["requested"] for p in points]
        interval = minutes * 60 * 1000
        start = np.searchsorted(times, requested - interval)
        end = np.searchsorted(times, requested + interval, side="right")
        eligible = (end > start) & (writers != writer)
        cumulative = np.r_[0, np.cumsum([p[field] for p in points])]
        total[eligible] += (cumulative[end] - cumulative[start])[eligible] / (end - start)[eligible]
        peer_count += eligible
    means = np.divide(total, peer_count, out=np.zeros_like(total), where=peer_count > 0)
    return means, peer_count


def peer_diagnostics(rows, first):
    results = {}
    for minutes in (1, 5, 15):
        for field in ("wait", "residual_wait"):
            means, counts = peer_window(rows, first, minutes, field=field)
            key = f"plus_minus_{minutes}m_{field}"
            result = {"sessions_by_minimum_other_writers": {threshold: int((counts >= threshold).sum())
                                                            for threshold in (1, 2, 3, 5)}}
            for threshold in (1, 2):
                included = [row for row, count in zip(first, counts) if count >= threshold]
                if len(included) >= 80:
                    result[f"first_stage_min_{threshold}_other_writers"] = within_fit(
                        included, means[counts >= threshold], [row["wait"] for row in included])
            results[key] = result
    return results


def summary(rows):
    waits = np.asarray([r["wait"] for r in rows])
    return {"n": len(rows), "writers": len({r["writer"] for r in rows}),
            "any_alphanumeric_input_before_display": sum(r["wait_typing"] > 0 for r in rows),
            "at_least_5_alphanumeric_chars_before_display": sum(r["wait_typing"] >= 5 for r in rows),
            "quantiles_seconds": dict(zip(("p01", "p10", "p25", "p50", "p75", "p90", "p99"),
                                          np.quantile(waits, [.01, .10, .25, .5, .75, .90, .99]).tolist())),
            "bands": {label: {"n": sum(lo <= r["wait"] < hi for r in rows),
                              "any_typing_while_waiting": sum(lo <= r["wait"] < hi and r["wait_typing"] > 0
                                                             for r in rows)}
                      for lo, hi, label in ((0, .5, "less_than_0.5s"), (.5, 1.5, "0.5_to_1.5s"),
                                            (1.5, 2, "1.5_to_2s"), (2, 3, "2_to_3s"),
                                            (3, 4, "3_to_4s"), (4, np.inf, "4s_and_up"))}}


def phase_timing(rows):
    closed = [r for r in rows if r["closed"] >= r["shown"]]
    wait = np.asarray([r["wait"] for r in closed])
    visible = np.asarray([(r["closed"] - r["shown"]) / 1000 for r in closed])
    return {"n_closed_or_accepted_or_replaced": len(closed), "median_wait_s": float(np.median(wait)),
            "median_visible_s": float(np.median(visible)),
            "visible_longer_than_wait_pct": float(100 * (visible > wait).mean()),
            "visible_share_of_total_seconds_pct": float(100 * visible.sum() / (wait + visible).sum())}


def analyze(rows, counts):
    first = [r for r in rows if r["number"] == 1]
    waits = [r["wait"] for r in rows]
    controls = np.asarray([[1, np.log1p(r["document_units"]), np.log1p(r["age"]), np.log1p(r["number"]),
                            np.log1p(r["prior_chars"]), np.log1p(r["prior_deletes"]), r["condition"]]
                           for r in rows])
    residuals = waits - controls @ np.linalg.lstsq(controls, waits, rcond=None)[0]
    for row, residual in zip(rows, residuals):
        row["residual_wait"] = float(residual)

    behavior = {}
    for label, sample in (("all_clean_first_displays", first),
                          ("central_wait_range_1.5_to_3s", [r for r in first if 1.5 <= r["wait"] < 3])):
        observed_wait = [r["wait"] for r in sample]
        result = {f"at_least_5_human_chars_in_{horizon}s_percentage_points": within_fit(
            sample, observed_wait, [100 * (r["post_chars"][i] >= 5) for r in sample])
                  for i, horizon in enumerate(HORIZONS)}
        result["human_chars_in_10s"] = within_fit(sample, observed_wait, [r["post_chars"][1] for r in sample])
        result["any_acceptance_in_10s_percentage_points"] = within_fit(
            sample, observed_wait, [100 * r["accepted_10s"] for r in sample])
        result["repeat_request_in_20s_percentage_points"] = within_fit(
            sample, observed_wait, [100 * r["next_request_20s"] for r in sample])
        result["prior_human_chars_in_5s_placebo"] = within_fit(
            sample, observed_wait, [r["prior_chars"] for r in sample], prior=False)
        behavior[label] = result
    return {"counts": counts, "all_clean_displays": summary(rows), "first_clean_displays": summary(first),
            "phase_timing": {"all_clean_displays": phase_timing(rows), "first_clean_displays": phase_timing(first)},
            "other_writer_latency": peer_diagnostics(rows, first), "behavior_per_one_second": behavior}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(analyze(*load(args.root)), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result)
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
