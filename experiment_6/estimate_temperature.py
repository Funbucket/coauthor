"""Estimate within-writer, within-prompt temperature contrasts in CoAuthor."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
import re
from statistics import mean

import numpy as np

from audit_suggestion_exposure import USER_ORIGIN, WORKBOOK, apply_delta, workbook_rows


WORD = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")
METRICS = (
    "human_words", "ai_words", "mixed_words", "total_words", "ai_share_pct",
    "final_mattr50_pct", "human_mattr50_pct", "mattr_gap50_pct", "mattr_gap25_pct", "mattr_gap75_pct",
    "first_list_distance_pct",
    "pre_query_words", "pre_query_seconds", "survey_response_pct", "ideas",
    "satisfaction", "ownership", "self_reported_human_pct",
)


@dataclass
class BlockContrast:
    worker: str
    low_mean: float
    high_mean: float
    covariate_differences: list
    nearest_gap_days: float
    nearest_difference: float
    low_n: int
    high_n: int


def document_words(text, origins):
    document = text.decode("utf-16-le", errors="surrogatepass")
    offsets = None
    if len(document) != len(origins):
        offsets = [0]
        for char in document:
            offsets.append(offsets[-1] + (2 if ord(char) > 0xFFFF else 1))
    for match in WORD.finditer(document):
        begin, end = match.span()
        if offsets is not None:
            begin, end = offsets[begin], offsets[end]
        sources = set(origins[begin:end])
        if sources != {0}:
            yield match.group().casefold(), sources


def vocabulary_variety(tokens, window=50):
    if len(tokens) < window:
        return None
    counts = Counter(tokens[:window])
    distinct = len(counts)
    for old, new in zip(tokens, tokens[window:]):
        counts[old] -= 1
        if not counts[old]:
            del counts[old]
        counts[new] += 1
        distinct += len(counts)
    return 100 * distinct / (window * (len(tokens) - window + 1))


def list_distance(candidates):
    terms = [set(WORD.findall(item["trimmed"].casefold())) for item in candidates]
    distances = [1 - len(a & b) / len(a | b) for a, b in combinations(terms, 2) if a | b]
    return 100 * mean(distances) if distances else None


def replay(path, temperature):
    text = bytearray()
    origins = bytearray()
    initial_time = None
    event_number = None
    first_list = None
    first_list_seen = False
    first_query = None
    pending_selection = False
    unexplained_api_inserts = 0
    with path.open() as log:
        for line in log:
            event = json.loads(line)
            number = event.get("eventNum")
            if number is not None:
                if event_number is not None and number != event_number + 1:
                    raise ValueError(f"Nonconsecutive event numbers in {path.name}")
                event_number = number
            name = event["eventName"]
            event_time = event["eventTimestamp"]
            if name == "system-initialize":
                if initial_time is not None:
                    raise ValueError(f"Repeated initialization in {path.name}")
                initial_time = event_time
                text = bytearray(event["currentDoc"].encode("utf-16-le", errors="surrogatepass"))
                origins = bytearray(len(text) // 2)
            if name in {"system-initialize", "suggestion-get", "suggestion-open"}:
                actual_setup = float(event["currentTemperature"]), float(event["currentFrequencyPenalty"])
                if actual_setup != (temperature, 0.5):
                    raise ValueError(f"Unexpected decoding setting in {path.name}")
            if name == "suggestion-get" and first_query is None:
                first_query = sum(1 for _ in document_words(text, origins)), (event_time - initial_time) / 1000
            if name == "suggestion-open" and not first_list_seen:
                first_list_seen = True
                first_list = list_distance(event["currentSuggestions"])
            if name == "suggestion-select":
                pending_selection = True
            if raw := event["textDelta"]:
                delta = json.loads(raw) if isinstance(raw, str) else raw
                origin = USER_ORIGIN if event["eventSource"] == "user" else 2
                if origin == 2 and any("insert" in op for op in delta["ops"]):
                    unexplained_api_inserts += int(not pending_selection)
                    pending_selection = False
                apply_delta(text, origins, delta, origin)
    if initial_time is None:
        raise ValueError(f"Missing initialization in {path.name}")
    words = list(document_words(text, origins))
    human = [word for word, sources in words if sources == {USER_ORIGIN}]
    ai_words = sum(sources == {2} for _, sources in words)
    final = [word for word, _ in words]
    result = {
        "start_day": initial_time / 86_400_000,
        "human_words": len(human), "ai_words": ai_words,
        "mixed_words": len(words) - len(human) - ai_words, "total_words": len(words),
        "ai_share_pct": 100 * ai_words / len(words) if words else None,
        "first_list_distance_pct": first_list,
        "pre_query_words": first_query[0] if first_query else None,
        "pre_query_seconds": first_query[1] if first_query else None,
        "unexplained_api_inserts": unexplained_api_inserts,
    }
    for window in (25, 50, 75):
        final_diversity = vocabulary_variety(final, window)
        human_diversity = vocabulary_variety(human, window)
        if window == 50:
            result.update(final_mattr50_pct=final_diversity, human_mattr50_pct=human_diversity)
        result[f"mattr_gap{window}_pct"] = final_diversity - human_diversity if human_diversity is not None else None
    return result


def collect_sessions(root):
    workbook = root / WORKBOOK
    _, *surveys = workbook_rows(workbook, 4)
    by_identity = defaultdict(list)
    for row in surveys:
        if row.get("C") and row.get("B"):
            by_identity[row["C"], row["B"]].append(row)

    _, *metadata = workbook_rows(workbook, 2)
    sessions = []
    for row in metadata:
        if not row.get("C"):
            continue
        if float(row["E"]) not in {0.2, 0.9} or float(row["F"]) != 0.5:
            raise ValueError("Unexpected metadata decoding setting")
        data = replay(root / "coauthor-v1.0" / f"{row['C']}.jsonl", float(row["E"]))
        forms = by_identity[row["C"], row["B"]]
        data.update(worker=row["B"], prompt=row["D"], high=float(row["E"]) == 0.9,
                    survey_response_pct=100 * (len(forms) == 1))
        for metric, field in (("ideas", "G"), ("satisfaction", "N"), ("ownership", "P"),
                              ("self_reported_human_pct", "Q")):
            try:
                value = float(forms[0][field]) if len(forms) == 1 and forms[0].get(field) else None
            except ValueError:
                value = None
            maximum = 100 if field == "Q" else 7
            minimum = 0 if field == "Q" else 1
            data[metric] = value if value is not None and minimum <= value <= maximum else None
        sessions.append(data)
    return sessions


def make_blocks(sessions):
    blocks = defaultdict(list)
    worker_sessions = Counter()
    for row in sorted(sessions, key=lambda row: row["start_day"]):
        block = blocks[row["worker"], row["prompt"]]
        row["repeat"] = len(block) + 1
        worker_sessions[row["worker"]] += 1
        row["experience"] = worker_sessions[row["worker"]]
        block.append(row)
    return {key: block for key, block in blocks.items() if len({row["high"] for row in block}) == 2}


def block_contrasts(blocks, metric):
    for (worker, _), rows in blocks.items():
        low = [row for row in rows if not row["high"] and row[metric] is not None]
        high = [row for row in rows if row["high"] and row[metric] is not None]
        if not low or not high:
            continue
        low_mean, high_mean = mean(r[metric] for r in low), mean(r[metric] for r in high)
        differences = [mean(r[key] for r in high) - mean(r[key] for r in low)
                       for key in ("repeat", "start_day", "experience")]
        low_nearest, high_nearest = min(
            ((a, b) for a in low for b in high),
            key=lambda pair: abs(pair[1]["start_day"] - pair[0]["start_day"]),
        )
        yield BlockContrast(worker, low_mean, high_mean, differences,
                            high_nearest["start_day"] - low_nearest["start_day"],
                            high_nearest[metric] - low_nearest[metric], len(low), len(high))


def summarize(blocks, metric, bootstrap_count):
    comparisons = list(block_contrasts(blocks, metric))
    if not comparisons:
        return None
    low = np.array([item.low_mean for item in comparisons])
    high = np.array([item.high_mean for item in comparisons])
    changes = high - low
    workers, membership = np.unique([item.worker for item in comparisons], return_inverse=True)
    sums = np.bincount(membership, weights=changes)
    counts = np.bincount(membership)
    samples = np.random.default_rng(67).integers(0, len(workers), (bootstrap_count, len(workers)))
    bootstraps = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
    omitted = (sums.sum() - sums) / (counts.sum() - counts)
    covariates = np.asarray([item.covariate_differences for item in comparisons])
    adjusted = np.linalg.lstsq(np.column_stack((np.ones(len(changes)), covariates)), changes, rcond=None)[0][0]
    close = [item.nearest_difference for item in comparisons if abs(item.nearest_gap_days) <= 1]
    return {
        "blocks": len(comparisons), "writers": len(workers),
        "low_n": sum(item.low_n for item in comparisons), "high_n": sum(item.high_n for item in comparisons),
        "low_mean": float(low.mean()), "high_mean": float(high.mean()),
        "difference": float(changes.mean()), "ci95": np.quantile(bootstraps, [0.025, 0.975]).tolist(),
        "time_and_order_adjusted": float(adjusted), "leave_one_writer_out": [float(omitted.min()), float(omitted.max())],
        "nearest_within_24h_n": len(close), "nearest_within_24h_difference": mean(close) if close else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    sessions = collect_sessions(args.root)
    blocks = make_blocks(sessions)
    analyze = [row for block in blocks.values() for row in block]
    output = {
        "sample": {"all_sessions": len(sessions), "all_writers": len({r['worker'] for r in sessions}),
                   "overlap_sessions": len(analyze), "overlap_blocks": len(blocks),
                   "overlap_writers": len({r['worker'] for r in analyze}),
                   "prompts": len({r['prompt'] for r in analyze}),
                   "unexplained_api_inserts": sum(r['unexplained_api_inserts'] for r in sessions),
                   "high_first_blocks": sum(rows[0]['high'] for rows in blocks.values())},
        "matched_estimates": {key: summarize(blocks, key, 9999) for key in METRICS},
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
