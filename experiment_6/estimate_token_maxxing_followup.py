"""Complete the CoAuthor token-maxxing accounting and plan a parallel online trial."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import combinations, permutations
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

from estimate_token_maxxing import (SETTINGS, WORD, clustered_ratio, collect, mean, outside_seconds,
                                     regress, setting_fit, union)

FACTORS = ("requests", "acceptances_per_request", "inserted_words_per_acceptance", "retained_words_per_inserted_word")
REWORK_KEYS = ("early_delete", "delete_after_new_request_within_30s", "delete_after_30s")


def candidate_stats(candidates):
    terms = [WORD.findall(candidate["trimmed"].casefold()) for candidate in candidates]
    sets = [set(words) for words in terms]
    distances = [1 - len(a & b) / len(a | b) for a, b in combinations(sets, 2) if a | b]
    return len(terms), sum(map(len, terms)), mean(distances)


def adjacent_ai_letter(text, origins, start, step):
    cursor = start
    while 0 <= cursor < len(origins) and abs(cursor - start) < 64:
        tag = origins[cursor]
        if tag > 0 and chr(text[2 * cursor] | text[2 * cursor + 1] << 8).isalnum():
            return tag, cursor
        cursor += step
    return None, start


class StudyAudit:
    def __init__(self):
        self.displays = []
        self.gross_words = 0
        self.inside = set()
        self.inside_narrow = set()
        self.reworked = set()
        self.deletion_hist = Counter()
        self.deletion_chars = Counter()
        self.edits = []
        self.edit_actions = Counter()
        self.first_ai_edit_at = {}

    def record_display(self, menu, suggestions):
        self.displays.append((menu, candidate_stats(suggestions)))

    def record_ai_insertion(self, tag, values):
        self.gross_words += sum(len(WORD.findall(value)) for value in values)

    def inspect_user_insertion(self, delta, text, origins):
        self.inside.clear()
        self.inside_narrow.clear()
        cursor = 0
        for operation in delta["ops"]:
            if "retain" in operation:
                cursor += operation["retain"]
            elif "delete" in operation:
                cursor += operation["delete"]
            elif operation.get("insert") and 0 < cursor < len(origins):
                # Alphanumeric anchors avoid treating the editor's trailing whitespace
                # as the right edge of an AI span when a writer continues the document.
                right, stop = adjacent_ai_letter(text, origins, cursor, 1)
                if right is not None:
                    left, begin = adjacent_ai_letter(text, origins, cursor - 1, -1)
                    if left == right and stop - begin <= 64:
                        self.inside.add(right)
                        if stop - begin <= 16:
                            self.inside_narrow.add(right)

    def record_user_edit(self, index, times, requests, insertions, erased, removed):
        touched = {tag for _, owners in erased for tag in owners if tag > 0}
        tags = touched | self.inside
        if not tags:
            self.edit_actions["other"] += 1
            return
        now = times[index]
        categories = set()
        for tag, count in removed.items():
            splice = insertions[tag - 1].inserted
            lag = now - times[splice]
            self.deletion_hist[lag] += count
            if lag > 30000:
                key = "delete_after_30s"
            elif requests and requests[-1] > splice:
                key = "delete_after_new_request_within_30s"
            else:
                key = "early_delete"
            categories.add(key)
            self.deletion_chars[key] += count
        self.edit_actions["targeted"] += 1
        for name, active in (("ai_deletion_any_symbol", touched), ("ai_deletion_alphanumeric", removed),
                             ("ai_interior_insertion", self.inside)):
            if active:
                self.edit_actions[name] += 1
        for tag in tags:
            self.first_ai_edit_at.setdefault(tag, now - times[insertions[tag - 1].inserted])
        self.reworked.update(tags)
        edit_type = next(iter(categories)) if len(categories) == 1 else "mixed_deletion_times" if categories else "no_alnum_deletion"
        self.edits.append((index, edit_type, bool(touched), bool(removed), tuple(self.inside), tuple(self.inside_narrow)))

    def summarize(self, times, manual, requests, menus, insertions, rounds, session):
        display_stats = [stats for menu, stats in self.displays if menu.request is not None]
        five_stats = [stats for stats in display_stats if stats[0] == 5]
        linked = [r for r in rounds if r["new_matched"]]
        linked_accepted = sum(r["decision"] == "accept" for r in linked)
        interface = union([(times[m.request], times[m.opened]) for m in menus if m.request is not None] +
                          [(times[m.opened], times[m.end]) for m in menus])
        interval_ends = [end for _, end in interface]
        return_windows = []
        for row in rounds:
            if row["decision"] not in {"accept", "dismiss"}:
                continue
            stop_after = min([30, row["after_s"]] + [row[key] for key in ("any_return_s", "next_ui_s")
                                                    if row[key] is not None])
            start = times[row["end_event"]]
            return_windows.append((start, start + int(round(stop_after * 1000))))
        return_gap = sum(outside_seconds(start, end, interface, interval_ends)
                         for start, end in union(return_windows))
        charged = {cap: Counter() for cap in (1, 2, 5)}
        modified_by_insertion = set()
        modified_by_narrow_insertion = set()
        edit_lags = Counter()
        for idx, category, touched, removed, inside_tags, narrow_tags in self.edits:
            modified_by_insertion.update(inside_tags)
            modified_by_narrow_insertion.update(narrow_tags)
            if inside_tags:
                edit_lags[min(times[idx] - times[insertions[tag - 1].inserted] for tag in inside_tags)] += 1
            for cap in charged:
                seconds = outside_seconds(max(times[idx - 1], times[idx] - cap * 1000), times[idx],
                                          interface, interval_ends)
                charged[cap]["all_targeted"] += seconds
                charged[cap][category] += seconds
                if touched:
                    charged[cap]["touching_api_deletion"] += seconds
                if removed:
                    charged[cap]["alnum_deletion"] += seconds
                    if category == "early_delete":
                        charged[cap]["early_alnum_deletion_only"] += seconds
                if inside_tags:
                    charged[cap]["interior_insertion"] += seconds
                if inside_tags and not touched:
                    charged[cap]["insertion_without_api_deletion"] += seconds
                if narrow_tags:
                    charged[cap]["interior_insertion_narrow"] += seconds
                if touched or narrow_tags:
                    charged[cap]["all_targeted_narrow"] += seconds

        first_tab_time = first_tab_return_pct = None
        if requests:
            first = requests[0]
            reach = bisect_right(manual, manual[first + 1] + 4, lo=first + 1)
            hit = (times[reach - 1] - times[first]) / 1000 if reach < len(manual) else None
            first_tab_time = min(30., hit) if hit is not None else 30.
            first_tab_return_pct = 100 * (hit is not None and hit <= 30.)

        display_word_counts = [words for _, words, _ in display_stats]
        distances_five = [distance for _, _, distance in five_stats if distance is not None]
        out = dict(gross_ai_words=self.gross_words, observed_candidate_count=mean([n for n, _, _ in display_stats]),
                   observed_candidate_words=mean([words / n for n, words, _ in display_stats]),
                   words_per_display=mean(display_word_counts), five_candidate_words=mean([words / 5 for _, words, _ in five_stats]),
                   five_candidate_distance_pct=100 * mean(distances_five) if distances_five else None,
                   count_five=len(five_stats), display_rate_pct=100 * len(display_stats) / len(requests) if requests else None,
                   selections_per_get_pct=100 * len(insertions) / len(requests) if requests else None,
                   accepts_per_linked_pct=100 * linked_accepted / len(linked) if linked else None,
                   gross_words_per_accept=self.gross_words / len(insertions) if insertions else None,
                   final_words_per_accept=session["api_words"] / len(insertions) if insertions else None,
                   word_yield_pct=100 * session["api_words"] / self.gross_words if self.gross_words else None,
                   total_dwell_s=session["visible_s"] + session["reopened_s"], return_gap_s=return_gap,
                   interface_plus_gap_s=session["total_interface_s"] + return_gap,
                   first_tab_capped_return_s=first_tab_time, first_tab_return_pct=first_tab_return_pct,
                   deletion_hist=self.deletion_hist, deletion_chars=self.deletion_chars, inside_lag_hist=edit_lags,
                   first_ai_edit_hist=Counter(self.first_ai_edit_at.values()),
                   rework_insertions=len(self.reworked), interior_insertions=len(modified_by_insertion),
                   narrow_interior_insertions=len(modified_by_narrow_insertion),
                   edit_actions=self.edit_actions, charged=charged)
        out["interface_plus_gap_minus_manual_equivalent_s"] = out["interface_plus_gap_s"] - session["api_words"] * 60 / 41.39
        return out


def group_totals(rows):
    return np.asarray([sum(row[key] for row in rows) for key in ("n_requests", "n_selections", "gross_ai_words", "api_words")],
                      dtype=float)


def factors(totals, pooled, n_sessions):
    result = [totals[0] / n_sessions]
    for i in range(1, 4):
        if totals[i - 1] > 0:
            result.append(totals[i] / totals[i - 1])
        else:
            result.append(pooled[i] / pooled[i - 1] if pooled[i - 1] > 0 else 0)
    return np.asarray(result)


def decomposition(rows):
    cells = defaultdict(lambda: [[], []])
    for row in rows:
        cells[row["block"]][row["high"]].append(row)
    pieces = []
    n_borrow = Counter()
    for low, high in cells.values():
        if not low or not high:
            continue
        a, b = group_totals(low), group_totals(high)
        base, end = factors(a, a + b, len(low)), factors(b, a + b, len(high))
        contributions = np.zeros(4)
        for order in permutations(range(4)):
            state = base.copy()
            for coordinate in order:
                before = float(np.prod(state))
                state[coordinate] = end[coordinate]
                contributions[coordinate] += float(np.prod(state)) - before
        contributions /= math.factorial(4)
        if not np.isclose(sum(contributions), b[-1] / len(high) - a[-1] / len(low)):
            raise ValueError("Retained-word decomposition does not close")
        zero = bool(np.any(np.minimum(a[:3], b[:3]) == 0))
        n_borrow[low[0]["genre"]] += zero
        for row in low + high:
            pieces.append(dict(row, degenerate=zero, **{name: float(value) * row["high"]
                                                       for name, value in zip(FACTORS, contributions)}))
    return dict(main={name: setting_fit(pieces, name) for name in FACTORS},
                positive_exposure_cells={name: setting_fit([r for r in pieces if not r["degenerate"]], name)
                                         for name in ("api_words", *FACTORS)}, cells_with_undefined_factors=dict(n_borrow))


def quantiles(hist):
    if not hist:
        return None
    times = sorted(hist)
    counts = np.cumsum([hist[t] for t in times])
    return {str(q): times[np.searchsorted(counts, q * counts[-1])] / 1000 for q in (.1, .25, .5, .75, .9, .99)}


def breakdown(sessions):
    keys = ("n_requests", "n_selections", "selections_per_get_pct", "display_rate_pct", "accepts_per_linked_pct",
            "gross_words_per_accept", "final_words_per_accept", "gross_ai_words", "api_words", "word_yield_pct",
            "observed_candidate_count", "observed_candidate_words", "words_per_display", "five_candidate_words",
            "five_candidate_distance_pct", "visible_per_link_s", "total_dwell_s", "wait_s", "total_interface_s",
            "return_gap_s", "interface_plus_gap_s", "interface_plus_gap_minus_manual_equivalent_s", "net_wpm", "human_words")
    main = {key: setting_fit(sessions, key) for key in keys}
    clean = [row for row in sessions if row["clean_bill"]]
    clean_timing = {key: setting_fit(clean, key) for key in ("api_words", "total_dwell_s", "total_interface_s",
                                                           "return_gap_s", "interface_plus_gap_s", "interface_plus_gap_minus_manual_equivalent_s")}
    offsets = {}
    for genre in SETTINGS:
        name = f"{genre}_high_minus_low"
        parts = {key: main[key][name]["genre_separate"]["estimate"]
                 for key in ("api_words", "total_dwell_s", "total_interface_s", "return_gap_s", "interface_plus_gap_s")}
        manual_equivalent = parts["api_words"] * 60 / 41.39
        offsets[genre] = dict(parts, equivalent_s_at_41_39_manual_wpm=manual_equivalent,
                              display_plus_gap_s=parts["total_dwell_s"] + parts["return_gap_s"],
                              recovered_fraction_interface_plus_gap=parts["interface_plus_gap_s"] / manual_equivalent)
    return dict(contrasts=main, decomposition=decomposition(sessions), clean_time_sensitivity=clean_timing,
                descriptive_time_offsets=offsets)


def deletion_accounting(sessions):
    result = {}
    for label, rows in (("all", sessions), ("complete_time_sessions", [r for r in sessions if r["clean_bill"] and r["n_requests"]])):
        lookups = {field: Counter()
                   for field in ("deletion_hist", "deletion_chars", "inside_lag_hist", "first_ai_edit_hist", "edit_actions")}
        for row in rows:
            for field, counts in lookups.items():
                counts.update(row[field])
        counts = lookups["deletion_chars"]
        for row in rows:
            row["any_touch_s_2"] = row["charged"][2]["all_targeted"]
            row["interior_insertion_only_s_2"] = row["charged"][2]["insertion_without_api_deletion"]
            row["alnum_deletion_s_2"] = row["charged"][2]["alnum_deletion"]
            for key in REWORK_KEYS:
                row[key + "_count"] = row["deletion_chars"][key]

        expanded = {}
        total_calls = sum(r["n_requests"] for r in rows)
        for cap in (1, 2, 5):
            seconds = Counter()
            for row in rows:
                seconds.update(row["charged"][cap])
            expanded[str(cap)] = {key: value / total_calls for key, value in seconds.items()}
        result[label] = dict(n_sessions=len(rows), requests=total_calls, accepted=sum(r["n_selections"] for r in rows),
                             inserted_chars=sum(r["gross_api_chars"] for r in rows), deletion_char_bins=dict(counts),
                             deleted_pct_of_gross={key: clustered_ratio(rows, key + "_count", "gross_api_chars", scale=100)
                                                   for key in REWORK_KEYS},
                             deletion_char_lag_s_quantiles=quantiles(lookups["deletion_hist"]),
                             first_targeted_edit_lag_s_quantiles=quantiles(lookups["first_ai_edit_hist"]),
                             insertion_event_lag_s_quantiles=quantiles(lookups["inside_lag_hist"]),
                             user_edit_action_counts=dict(lookups["edit_actions"]),
                             api_insertions_with_targeted_edit=clustered_ratio(rows, "rework_insertions", "n_selections", scale=100),
                             api_insertions_with_interior_insertion=clustered_ratio(rows, "interior_insertions", "n_selections", scale=100),
                             api_insertions_with_interior_insertion_16_units=clustered_ratio(rows, "narrow_interior_insertions",
                                                                                          "n_selections", scale=100),
                             charged_seconds_per_request_by_gap_cap=expanded,
                             targeted_s_per_request_cap2=clustered_ratio(rows, "any_touch_s_2", "n_requests"),
                             deletion_s_per_request_cap2=clustered_ratio(rows, "alnum_deletion_s_2", "n_requests"),
                             insertion_only_s_per_request_cap2=clustered_ratio(rows, "interior_insertion_only_s_2", "n_requests"))
        if label == "complete_time_sessions":
            sensitivity = {}
            for cap, definition in ((1, "all_targeted"), (2, "all_targeted"), (5, "all_targeted"),
                                    (2, "all_targeted_narrow")):
                sample = []
                for row in rows:
                    base = row["accounting"][f"cap{cap}_window30"]
                    all_edits = row["charged"][cap][definition]
                    ai_s = row["total_interface_s"] + all_edits
                    human_s = base["human_active_s"] + base["rework_s"] - all_edits
                    if min(ai_s, human_s) > 0 and row["human_words"]:
                        ai = 60 * row["api_words"] / ai_s
                        human = 60 * row["human_words"] / human_s
                        sample.append(dict(row, expanded_gap_wpm=ai - human))
                key = str(cap) if definition == "all_targeted" else "2_16_unit_anchor"
                sensitivity[key] = regress(sample, "expanded_gap_wpm", np.ones((len(sample), 1)),
                                           [[1]], fixed=None, two_way=False)[0]
            result[label]["ai_minus_human_active_wpm_all_detected_rework"] = sensitivity
    return result


def normal_power(n, delta, sd):
    norm = NormalDist()
    z = norm.inv_cdf(.975)
    signal = delta / sd * math.sqrt(n / 2)
    return norm.cdf(signal - z) + norm.cdf(-signal - z)


def sizing(sessions):
    # A trial enrolling argumentative writers and assigning at the first Tab.
    sample = [r for r in sessions if r["genre"] == "argumentative" and r["n_requests"] > 0]
    first = {}
    for row in sorted(sample, key=lambda r: r["start"]):
        first.setdefault(row["writer"], row)

    def describe(sample, field):
        values = [r[field] for r in sample if r[field] is not None]
        return dict(n=len(values), mean=mean(values), sd=float(np.std(values, ddof=1)), writers=len({r["writer"] for r in sample
                                                                                                   if r[field] is not None}))

    out = {}
    design_targets = {"first_tab_capped_return_s": (1.5, 2., 2.5, 3.), "net_wpm": (2., 3., 5.),
                      "ownership": (.25, .35, .5)}
    for field, targets in design_targets.items():
        overall, first_per_writer = describe(sample, field), describe(first.values(), field)
        sd = max(overall["sd"], first_per_writer["sd"])
        scenarios = {}
        for delta in targets:
            powers = {}
            for target in (.8, .9):
                z = NormalDist().inv_cdf(.975) + NormalDist().inv_cdf(target)
                n = math.ceil(2 * (sd * z / delta) ** 2)
                powers[str(target)] = dict(retained_per_arm=n, recruitment_total_with_10pct_loss=2 * math.ceil(n / .9))
            scenarios[str(delta)] = dict(**powers, power_if_150_recruits_per_arm=normal_power(135, delta, sd))
        out[field] = dict(all_requesting_argumentative_sessions=overall, earliest_requesting_session_per_writer=first_per_writer,
                          conservative_sd=sd, effect_sizes=scenarios)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    sessions, _, _ = collect(args.root, audit_factory=StudyAudit)
    if sum(sum(r["deletion_chars"].values()) for r in sessions) != sum(r["user_deleted_api_chars"] for r in sessions):
        raise ValueError("Expanded deletion bins fail to conserve removed API characters")
    result = dict(study1=dict(setting_breakdown=breakdown(sessions), expanded_edit_accounting=deletion_accounting(sessions)),
                  study2=dict(sample_size_planning=sizing(sessions)))
    output = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(output)
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
