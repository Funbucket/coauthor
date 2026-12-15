"""Follow accepted CoAuthor suggestions through later edits and the final log."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re

from audit_suggestion_exposure import WORKBOOK, apply_delta, workbook_rows


ASCII_LETTERS_AND_DIGITS = re.compile(rb"[A-Za-z0-9]\x00")


def text_units(encoded):
    units = (match.start() // 2 for match in ASCII_LETTERS_AND_DIGITS.finditer(encoded)
             if match.start() % 2 == 0)
    return units


@dataclass
class Suggestion:
    inserted_at: int
    user_units_before_insert: int
    size: int
    deleted_units: int = 0
    majority_removed_at: int | None = None
    intervening_user_units: int = 0
    intervening_suggestions: int = 0


def session_retention(path):
    text = bytearray()
    origins = []
    suggestions = []
    user_units = 0
    selected_at = None
    selections = 0
    unpaired_system_inserts = 0
    last_time = None
    last_event = None
    with path.open() as log:
        for line in log:
            event = json.loads(line)
            name = event["eventName"]
            number = event.get("eventNum")
            if number is not None:
                if last_event is not None and number != last_event + 1:
                    raise ValueError(f"Nonconsecutive events in {path.name}")
                last_event = number
            time = event["eventTimestamp"]
            last_time = max(last_time, time) if last_time is not None else time
            if name == "system-initialize":
                text = bytearray(event["currentDoc"].encode("utf-16-le", errors="surrogatepass"))
                origins = [0] * (len(text) // 2)
            if name == "suggestion-select":
                selected_at = time
                selections += 1
            if not (payload := event["textDelta"]):
                continue
            delta = json.loads(payload) if isinstance(payload, str) else payload
            inserts = sum(sum(1 for _ in text_units(op["insert"].encode("utf-16-le", errors="surrogatepass")))
                          for op in delta["ops"] if isinstance(op.get("insert"), str))
            is_user = event["eventSource"] == "user"
            suggestions_before_edit = len(suggestions)
            origin = int(is_user)
            if not is_user and inserts:
                if selected_at is None:
                    unpaired_system_inserts += 1
                else:
                    origin = len(suggestions) + 2
                    suggestions.append(Suggestion(time, user_units, inserts))
                    selected_at = None
            deleted = []
            apply_delta(text, origins, delta, origin, deleted)
            removed = Counter(tag for span, tags in deleted for unit in text_units(span)
                              if (tag := tags[unit]) >= 2)
            for tag, count in removed.items():
                suggestion = suggestions[tag - 2]
                suggestion.deleted_units += count
                if suggestion.majority_removed_at is None and 2 * suggestion.deleted_units > suggestion.size:
                    suggestion.majority_removed_at = time
                    suggestion.intervening_user_units = user_units - suggestion.user_units_before_insert
                    suggestion.intervening_suggestions = suggestions_before_edit - (tag - 1)
            if is_user:
                user_units += inserts

    final_counts = Counter(origins[unit] for unit in text_units(text))
    if last_time is None or any(final_counts[tag] != proposal.size - proposal.deleted_units
                               for tag, proposal in enumerate(suggestions, start=2)):
        raise ValueError(f"Replay verification failed in {path.name}")
    return suggestions, last_time, selections, unpaired_system_inserts


def summarize(root):
    results = {}
    for sheet, genre in ((1, "creative"), (2, "argumentative")):
        _, *metadata = workbook_rows(root / WORKBOOK, sheet)
        sessions = Counter()
        metrics = Counter()
        sessions_with_loss = set()
        for row in metadata:
            if not row.get("C"):
                continue
            proposals, last_time, selections, unpaired = session_retention(root / "coauthor-v1.0" / f"{row['C']}.jsonl")
            sessions["sessions"] += 1
            sessions["selection_events"] += selections
            sessions["selections_without_traced_insert"] += selections - len(proposals)
            sessions["unpaired_system_inserts"] += unpaired
            sessions["sessions_with_insert"] += bool(proposals)
            for proposal in proposals:
                lost_majority = proposal.majority_removed_at is not None
                metrics["insertions"] += 1
                metrics["inserted_units"] += proposal.size
                metrics["retained_units"] += proposal.size - proposal.deleted_units
                metrics["insertions_with_any_deletion"] += proposal.deleted_units > 0
                metrics["insertions_with_majority_deleted"] += lost_majority
                metrics["fully_deleted_insertions"] += proposal.deleted_units == proposal.size
                if last_time - proposal.inserted_at >= 30_000:
                    metrics["insertions_observable_for_30_seconds"] += 1
                    metrics["observable_insertions_with_majority_deleted_within_30s"] += (
                        lost_majority and proposal.majority_removed_at - proposal.inserted_at <= 30_000
                    )
                if proposal.size >= 30:
                    metrics["insertions_at_least_30_units"] += 1
                    metrics["longer_insertions_with_majority_deleted"] += lost_majority
                if lost_majority:
                    sessions_with_loss.add(row["C"])
                    metrics["majority_removed_after_30s"] += proposal.majority_removed_at - proposal.inserted_at > 30_000
                    metrics["majority_removed_after_50_user_units"] += proposal.intervening_user_units >= 50
                    metrics["majority_removed_after_another_ai_insert"] += proposal.intervening_suggestions >= 1
                    metrics["majority_removed_after_more_work"] += (
                        proposal.intervening_user_units >= 50 or proposal.intervening_suggestions >= 1
                    )
        results[genre] = {**sessions, "sessions_with_majority_loss": len(sessions_with_loss), **metrics}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    print(json.dumps(summarize(parser.parse_args().root), indent=2))


if __name__ == "__main__":
    main()
