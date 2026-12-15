"""Replay CoAuthor and estimate token-maxxing behavior, time accounting and setting contrasts."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from audit_suggestion_exposure import WORKBOOK, apply_delta, workbook_rows
from estimate_temperature import WORD

SETTINGS = {"creative": ((.3, 0.), (.75, 1.)), "argumentative": ((.2, .5), (.9, .5))}
HORIZONS = (10, 30, 60)


@dataclass
class Menu:
    opened: int
    request: int | None
    reopened: bool = False
    end: int | None = None
    decision: str = ""
    insertion: int = 0


@dataclass
class Insertion:
    menu: Menu | None
    selected: int
    inserted: int = 0
    size: int = 0
    all_deleted: int = 0
    user_deleted: int = 0
    user_deleted_30s: int = 0


def document_totals(text, origins):
    document = text.decode("utf-16-le", errors="replace")
    offsets = [0]
    for ch in document:
        offsets.append(offsets[-1] + (2 if ord(ch) > 65535 else 1))
    letters = Counter()
    for i, ch in enumerate(document):
        if ch.isalnum():
            owner = origins[offsets[i]]
            letters[1 if owner > 0 else owner] += 1
    words = Counter()
    for word in WORD.finditer(document):
        labels = {origins[offsets[i]] for i in range(*word.span()) if document[i].isalnum()}
        if labels == {0}:
            continue
        words["total"] += 1
        if min(labels) > 0:
            words["api"] += 1
        elif labels == {-1}:
            words["user"] += 1
        else:
            words["mixed"] += 1
    return words, letters


def deleted_counts(spans):
    result = Counter()
    for encoded, origins in spans:
        if not any(owner > 0 for owner in origins):
            continue
        offset = 0
        for ch in encoded.decode("utf-16-le", errors="replace"):
            owner = origins[offset]
            if owner > 0 and ch.isalnum():
                result[owner] += 1
            offset += 2 if ord(ch) > 65535 else 1
    return result


def union(intervals):
    merged = []
    for begin, end in sorted(intervals):
        if end <= begin:
            continue
        if merged and begin <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(end, merged[-1][1])
        else:
            merged.append((begin, end))
    return merged


def outside_seconds(begin, end, intervals, ends):
    left = bisect_right(ends, begin)
    outside = end - begin
    for start, stop in intervals[left:]:
        if start >= end:
            break
        outside -= min(end, stop) - max(begin, start)
    return outside / 1000


def mean(values):
    return float(np.mean(values)) if len(values) else None


def pct(num, denom):
    return 100 * num / denom if denom else None


def trace(path, setting, study_audit=None):
    text, origins = bytearray(), []
    times, manual, ui_indices, requests = [], [0], [], []
    menus, insertions, human_edits, baseline_ticks = [], [], [], []
    pending = active = awaiting_insert = first_request = None
    ambiguous_until, mismatch, time_reversals = -1, 0, 0
    configurations = set()
    with path.open() as lines:
        for index, line in enumerate(lines):
            event = json.loads(line)
            name, source = event["eventName"], event["eventSource"]
            raw_time = event["eventTimestamp"]
            time_reversals += bool(times and raw_time < times[-1])
            now = max(raw_time, times[-1]) if times else raw_time
            times.append(now)
            manual.append(manual[-1])
            event_number = event.get("eventNum", index)
            if index == 0:
                initial_event_number = event_number
            elif event_number != initial_event_number + index:
                raise ValueError(f"Nonconsecutive event numbers in {path.name}")
            if name in {"system-initialize", "suggestion-get", "suggestion-open"}:
                config = (float(event["currentTemperature"]), float(event["currentFrequencyPenalty"]),
                          int(event["currentN"]), int(event["currentMaxToken"]), float(event["currentTopP"]),
                          float(event["currentPresencePenalty"]))
                if config[:2] != setting:
                    raise ValueError(f"Metadata and editor settings differ in {path.name}")
                configurations.add(config)
            if name == "system-initialize":
                text = bytearray(event["currentDoc"].encode("utf-16-le", errors="surrogatepass"))
                origins = [0] * (len(text) // 2)
            elif name in {"suggestion-get", "suggestion-reopen", "suggestion-open"}:
                if active is not None:
                    active.end, active.decision = index, "replaced"
                    active = None
                if name in {"suggestion-get", "suggestion-reopen"}:
                    ui_indices.append(index)
                if name == "suggestion-get":
                    requests.append(index)
                    if first_request is None:
                        first_request = index
                    if pending is not None or now <= ambiguous_until:
                        ambiguous_until = now + 8000
                        pending = None
                    else:
                        pending = index
                elif name == "suggestion-reopen":
                    if pending is not None:
                        ambiguous_until = now + 8000
                        pending = None
                    active = Menu(index, None, reopened=True)
                    menus.append(active)
                else:
                    if not event["currentSuggestions"]:
                        pending = None
                        continue
                    active = Menu(index, pending)
                    menus.append(active)
                    if study_audit is not None:
                        study_audit.record_display(active, event["currentSuggestions"])
                    pending = None
            elif name in {"suggestion-select", "suggestion-close"}:
                if active is not None:
                    active.end, active.decision = index, "accept" if name == "suggestion-select" else "dismiss"
                if name == "suggestion-select":
                    insertions.append(Insertion(active, index))
                    awaiting_insert = len(insertions)
                    if active is not None:
                        active.insertion = awaiting_insert
                active = None
            elif name == "suggestion-fail":
                pending = None

            if name not in {"text-insert", "text-delete"} or not (raw := event["textDelta"]):
                continue
            delta = json.loads(raw) if isinstance(raw, str) else raw
            values = [op["insert"] for op in delta["ops"] if isinstance(op.get("insert"), str)]
            letters = sum(ch.isalnum() for value in values for ch in value)
            owner = -1 if source == "user" else 0
            if source != "user" and values:
                if awaiting_insert is None:
                    mismatch += 1
                else:
                    owner = awaiting_insert
                    item = insertions[owner - 1]
                    item.size, item.inserted = letters, index
                    awaiting_insert = None
                    if study_audit is not None:
                        study_audit.record_ai_insertion(owner, values)
            erased = []
            if study_audit is not None and source == "user":
                study_audit.inspect_user_insertion(delta, text, origins)
            apply_delta(text, origins, delta, owner, erased)
            removed = deleted_counts(erased)
            for tag, count in removed.items():
                item = insertions[tag - 1]
                item.all_deleted += count
                if source == "user":
                    item.user_deleted += count
                    if now - times[item.inserted] <= 30000:
                        item.user_deleted_30s += count
            if source == "user":
                manual[-1] += letters
                relevant = [now - times[insertions[tag - 1].inserted] for tag in removed
                            if not requests or insertions[tag - 1].inserted > requests[-1]]
                human_edits.append((index, min(relevant) if relevant else None))
                if study_audit is not None:
                    study_audit.record_user_edit(index, times, requests, insertions, erased, removed)
                if first_request is None and now - times[0] <= 30000:
                    if len(values) == 1 and len(values[0]) == 1 and letters == 1 and not erased:
                        baseline_ticks.append(now)
                    else:
                        baseline_ticks.append(None)
    if active is not None:
        active.end, active.decision = len(times) - 1, "record_end"
    words, chars = document_totals(text, origins)
    gross_api = sum(item.size for item in insertions)
    if chars[1] != gross_api - sum(item.all_deleted for item in insertions):
        raise ValueError(f"API provenance conservation failed in {path.name}")
    n_complete = sum(m.request is not None and m.decision in {"accept", "dismiss", "replaced"} for m in menus)
    clean_bill = (n_complete == len(requests) and all(m.reopened or m.request is not None for m in menus)
                  and all(m.decision in {"accept", "dismiss", "replaced"} for m in menus)
                  and not mismatch and all(item.inserted and item.menu is not None for item in insertions))
    session, rounds, segments = measure(times, manual, requests, ui_indices, menus, insertions, words, chars,
                                         human_edits, clean_bill)
    ikis = [b - a for a, b in zip(baseline_ticks, baseline_ticks[1:]) if a is not None and b is not None and 0 < b - a <= 2000]
    session.update(pre_iki_ms=median(ikis) if len(ikis) >= 5 else None, pre_iki_available_pct=100 * (len(ikis) >= 5),
                   pre_iki_pairs=len(ikis), requested_pct=100 * (first_request is not None),
                   pre_request_s=(times[first_request] - times[0]) / 1000 if first_request is not None else None,
                   pre_first_letters=manual[first_request] if first_request is not None else None,
                   pre_last5_letters=(manual[first_request] - manual[bisect_right(times, times[first_request] - 5000)])
                   if first_request is not None else None,
                   start=times[0], timestamp_reversals=time_reversals, unmatched_api_insertions=mismatch,
                   configs=[list(config) for config in sorted(configurations)])
    if study_audit is not None:
        session.update(study_audit.summarize(times, manual, requests, menus, insertions, rounds, session))
    return session, rounds, segments


def measure(times, manual, requests, ui_indices, menus, insertions, words, chars, edits, clean_bill):
    session_seconds = (times[-1] - times[0]) / 1000
    returned, transitions, episodes = [], [], []
    phase = defaultdict(list)
    visible_intervals = []
    request_set = set(requests)
    for menu in menus:
        if menu.end is None:
            raise ValueError("Open menu without an endpoint")
        if menu.request is not None:
            phase["wait"].append((times[menu.request], times[menu.opened]))
        if menu.reopened:
            phase["reopened"].append((times[menu.opened], times[menu.end]))
        else:
            phase["visible"].append((times[menu.opened], times[menu.end]))
        visible_intervals.append((times[menu.opened], times[menu.end]))
        if menu.decision not in {"accept", "dismiss", "replaced"}:
            continue
        end = menu.end
        # manual[i] is cumulative through event i-1. Search after the closing event.
        first5_count = bisect_right(manual, manual[end + 1] + 4, lo=end + 1)
        return_index = first5_count - 1 if first5_count < len(manual) else None
        ui_position = bisect_right(ui_indices, end)
        next_ui = ui_indices[ui_position] if ui_position < len(ui_indices) else None
        return_s = (times[return_index] - times[end]) / 1000 if return_index is not None else None
        ui_s = (times[next_ui] - times[end]) / 1000 if next_ui is not None else None
        returns_before_ai = return_index is not None and (next_ui is None or return_index < next_ui)
        chain = next_ui in request_set and not returns_before_ai
        if next_ui in request_set and menu.decision != "replaced":
            transitions.append(chain)
        transition = "return" if returns_before_ai else "tab" if chain else "reopen" if next_ui is not None else "no_recorded_return"
        row = dict(decision=menu.decision, wait_s=(times[menu.opened] - times[menu.request]) / 1000 if menu.request is not None else None,
                   visible_s=(times[end] - times[menu.opened]) / 1000, time_from_start_s=(times[end] - times[0]) / 1000,
                   after_s=(times[-1] - times[end]) / 1000, any_return_s=return_s, next_ui_s=ui_s,
                   route=transition, new_matched=menu.request is not None, reopened=menu.reopened, end_event=end)
        if menu.insertion:
            item = insertions[menu.insertion - 1]
            row.update(inserted_chars=item.size, deletion_pct=pct(item.user_deleted, item.size),
                       deletion_30s_pct=pct(item.user_deleted_30s, item.size))
        returned.append(row)
        if menu.request is not None:
            stop = times[menu.end]
            phase["accepted_round" if menu.decision == "accept" else "nonaccepted_round"].append((times[menu.request], stop))

        # A stage is known at selection time. A delayed typing threshold, intervening AI
        # interaction, or an unmatched/reopened selection prevents connecting two stages.
        if menu.decision == "accept" and menu.request is not None and menu.insertion:
            previous = episodes[-1] if episodes else None
            linked = (previous is not None and previous[0] == menu.request and previous[1]["route"] == "tab"
                      and manual[end] - manual[previous[1]["end_event"] + 1] < 5)
            row["stage"] = previous[1]["stage"] + 1 if linked else 1
            row["episode"] = previous[1]["episode"] if linked else len(episodes)
            episodes.append((next_ui, row))

    cost_intervals = union(phase["wait"] + visible_intervals)
    ends = [end for _, end in cost_intervals]
    total_interface = sum(stop - begin for begin, stop in cost_intervals) / 1000
    accounting = {}
    for cap in (1, 2, 5):
        edit_seconds = [(outside_seconds(max(times[idx - 1], times[idx] - 1000 * cap), times[idx],
                                         cost_intervals, ends), delay) for idx, delay in edits]
        total_active = sum(seconds for seconds, _ in edit_seconds)
        for window in HORIZONS:
            rework = sum(seconds for seconds, delay in edit_seconds if delay is not None and delay <= 1000 * window)
            accounting[f"cap{cap}_window{window}"] = dict(rework_s=rework, human_active_s=total_active - rework)
    regular = [r for r in returned if r["new_matched"]]
    phase_s = {phase_name: sum(stop - begin for begin, stop in spans) / 1000 for phase_name, spans in phase.items()}
    for phase_name in ("wait", "visible", "reopened", "accepted_round", "nonaccepted_round"):
        phase_s.setdefault(phase_name, 0.)
    capped = [route_metrics(r, 30) for r in regular if r["decision"] != "replaced"]
    per_session = dict(seconds=session_seconds, n_requests=len(requests), n_linked=len(regular),
                       n_return_routes=len(returned), n_chain_eligible=len(transitions), n_chain=sum(transitions),
                       chain_pct=pct(sum(transitions), len(transitions)), api_char_share_pct=pct(chars[1], chars[1] + chars[-1]),
                       api_word_share_pct=pct(words["api"], words["total"]), mixed_words=words["mixed"],
                       survival_pct=pct(chars[1], gross_api := sum(item.size for item in insertions)),
                       gross_api_chars=gross_api, retained_api_chars=chars[1],
                       final_authored_chars=chars[1] + chars[-1],
                       user_deleted_api_chars=sum(item.user_deleted for item in insertions),
                       total_words=words["total"], api_words=words["api"], human_words=words["user"],
                       n_selections=len(insertions), unmatched_selection_count=sum(not bool(i.inserted) for i in insertions),
                       duration_min=session_seconds / 60, net_wpm=words["total"] * 60 / session_seconds,
                       request_rate=len(requests) * 60 / session_seconds, clean_bill=clean_bill,
                       wait_per_link_s=mean([r["wait_s"] for r in regular]),
                       visible_per_link_s=mean([r["visible_s"] for r in regular]),
                       time_per_link_s=mean([r["wait_s"] + r["visible_s"] for r in regular]),
                       restricted_return_s=mean([r["restricted_return_s"] for r in capped if r is not None]),
                       total_interface_s=total_interface, accounting=accounting, **{f"{k}_s": v for k, v in phase_s.items()})
    return per_session, returned, [row for _, row in episodes]


def route_metrics(row, horizon):
    if row["after_s"] < horizon:
        return None
    before = row["route"] == "return" and row["any_return_s"] <= horizon
    again = row["route"] == "tab" and row["next_ui_s"] <= horizon
    any_return = row["any_return_s"]
    return dict(return_pct=100 * before, chained_tab_pct=100 * again,
                restricted_return_s=row["any_return_s"] if before else horizon,
                unrestricted_capped_return_s=min(horizon, any_return) if any_return is not None else horizon,
                conditional_return_s=row["any_return_s"] if before else None)


def collect(root, audit_factory=None):
    workbook = root / WORKBOOK
    sessions, menus, stages = [], [], []
    for sheet, genre in ((1, "creative"), (2, "argumentative")):
        forms = defaultdict(list)
        for form in list(workbook_rows(workbook, sheet + 2))[1:]:
            if form.get("B") and form.get("C"):
                forms[form["B"].strip(), form["C"].strip()].append(form)
        for row in list(workbook_rows(workbook, sheet))[1:]:
            if not row.get("C"):
                continue
            setting = float(row["E"]), float(row["F"])
            audit = audit_factory() if audit_factory is not None else None
            session, rounds, episodes = trace(root / "coauthor-v1.0" / (row["C"] + ".jsonl"), setting, audit)
            identity = dict(writer=row["B"], prompt=f"{genre}:{row['D']}", genre=genre,
                            block=f"{row['B']}:{genre}:{row['D']}", session=row["C"])
            answers = forms[row["B"], row["C"]]
            form = answers[0] if len(answers) == 1 else {}
            for key, column in zip(("ownership", "satisfaction"), ("O", "M") if sheet == 1 else ("P", "N")):
                try:
                    value = float(form.get(column, ""))
                except (TypeError, ValueError):
                    value = None
                session[key] = value if value is not None and 1 <= value <= 7 else None
            session.update(identity, temperature=setting[0], penalty=setting[1], high=int(setting == SETTINGS[genre][1]))
            session["survey_available_pct"] = 100 * (session["ownership"] is not None and session["satisfaction"] is not None)
            if abs(session["duration_min"] - float(row["K"])) > .011:
                raise ValueError(f"Elapsed time disagrees with workbook in {row['C']}")
            sessions.append(session)
            for item in rounds:
                item.update(identity)
            for item in episodes:
                item["episode_id"] = f'{row["C"]}:{item["episode"]}'
                item["later"] = int(item["stage"] >= 2)
            menus.extend(rounds)
            stages.extend(episodes)
    by_writer, by_block = Counter(), Counter()
    first_day = min(s["start"] // 86400000 for s in sessions)
    for session in sorted(sessions, key=lambda r: r["start"]):
        by_writer[session["writer"]] += 1
        by_block[session["block"]] += 1
        session.update(order=by_writer[session["writer"]], repeat=by_block[session["block"]],
                       day=session["start"] // 86400000 - first_day)
    return sessions, menus, stages


# Student t tail probability via quadrature. numpy is the only numerical dependency.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(64)


def t_tail(statistic, df):
    limit = min(abs(statistic), 100)
    values = (_NODES + 1) * limit / 2
    height = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    density = height * (1 + values ** 2 / df) ** (-(df + 1) / 2)
    return max(0., min(1., 1 - limit * float(_WEIGHTS @ density)))


@lru_cache(maxsize=None)
def t_critical(df):
    low, high = 1., 15.
    for _ in range(40):
        halfway = (low + high) / 2
        if t_tail(halfway, df) <= .05:
            high = halfway
        else:
            low = halfway
    return (low + high) / 2


def aggregate(values, group, size):
    sums = np.zeros((size, values.shape[1]))
    np.add.at(sums, group, values)
    return sums


def groups(keys):
    return np.unique(keys, return_inverse=True)[1]


def regress(rows, outcome, design, focus, *, fixed, two_way=True):
    # Frisch-Waugh within transform. Sessions/episodes can carry several observations.
    x = np.asarray(design, dtype=float)
    y = np.asarray([r[outcome] for r in rows], dtype=float)
    if fixed:
        block = groups([r[fixed] for r in rows])
        size = np.bincount(block)
        values = np.column_stack((x, y))
        within = values - (aggregate(values, block, len(size)) / size[:, None])[block]
        varying = aggregate(np.abs(within[:, :-1]), block, len(size)).max(axis=1) > 1e-9
        keep = varying[block]
        absorbed = int(varying.sum())
        x, y = within[keep, :-1], within[keep, -1]
    else:
        keep = np.ones(len(rows), dtype=bool)
        absorbed = 0
    n = len(y)
    rank = int(np.linalg.matrix_rank(x))
    if n <= absorbed + rank:
        raise ValueError(f"Insufficient residual degrees of freedom for {outcome}")
    columns = np.linalg.pinv(x)
    beta = columns @ y
    residual = y - x @ beta
    kept = [r for r, use in zip(rows, keep) if use]
    writer = groups([r["writer"] for r in kept])
    prompt = groups([r["prompt"] for r in kept])
    intersection = groups([r["block"] for r in kept])
    num_writer, num_prompt = writer.max() + 1, prompt.max() + 1
    coef_projection = columns @ x
    contrasts = np.asarray(focus, dtype=float)
    influence = (contrasts @ columns).T * residual[:, None]

    def clustered(group):
        count = int(group.max() + 1)
        scores = aggregate(influence, group, count)
        return (scores ** 2).sum(axis=0) * (count / (count - 1)) * ((n - 1) / (n - absorbed - rank))

    writer_var = clustered(writer)
    two_var = writer_var + clustered(prompt) - clustered(intersection) if two_way else writer_var
    results = []
    for index, contrast in enumerate(contrasts):
        if np.linalg.norm(contrast @ coef_projection - contrast) > 1e-6:
            results.append({"not_estimable": True})
            continue
        est = float(contrast @ beta)
        se_writer = math.sqrt(float(writer_var[index]))
        se = math.sqrt(float(two_var[index])) if two_var[index] >= 0 else None
        df = int(min(num_writer, num_prompt) - 1 if two_way else num_writer - 1)
        if se == 0:
            interval, p_value = [est, est], 1. if est == 0 else 0.
        elif se is not None:
            change = t_critical(df) * se
            interval, p_value = [est - change, est + change], t_tail(est / se, df)
        else:
            interval = p_value = None
        writer_change = t_critical(int(num_writer) - 1) * se_writer
        results.append(dict(estimate=est, ci95=interval, se=se, p=p_value, n=n, fixed_effect_groups=absorbed,
                            writers=int(num_writer), prompts=int(num_prompt), reference_df=df,
                            writer_only_ci95=[est - writer_change, est + writer_change],
                            writer_only_se=se_writer, cluster="writer + prompt - intersection" if two_way else "writer"))
    return results


def overlap(rows, key, outcome, *, block="block"):
    cells = defaultdict(set)
    sample = [r for r in rows if r.get(outcome) is not None]
    for row in sample:
        cells[row[block]].add(row[key])
    return [r for r in sample if len(cells[r[block]]) == 2]


def setting_fit(sessions, metric, *, calendar=False):
    rows = overlap(sessions, "high", metric)
    base = [[r["high"] * (r["genre"] == genre) for genre in SETTINGS] for r in rows]
    controls = [[math.log(r["order"]), r["repeat"], r["day"] / 7] for r in rows] if calendar else [[] for _ in rows]
    focus = [[1, 0], [0, 1], [-1, 1]]
    names = ("creative_high_minus_low", "argumentative_high_minus_low", "argumentative_minus_creative_contrast")
    fit = regress(rows, metric, [x + z for x, z in zip(base, controls)],
                  [x + [0] * len(controls[0]) for x in focus], fixed="block")
    result = dict(zip(names, fit))
    for genre, name in zip(SETTINGS, names):
        available = [r for r in rows if r["genre"] == genre]
        result[name].update(genre_sessions=len(available), genre_writers=len({r["writer"] for r in available}),
                            genre_prompts=len({r["prompt"] for r in available}),
                            low_mean=mean([r[metric] for r in available if not r["high"]]),
                            high_mean=mean([r[metric] for r in available if r["high"]]))
        independent = regress(available, metric,
                              [[r["high"]] + ([math.log(r["order"]), r["repeat"], r["day"] / 7] if calendar else [])
                               for r in available], [[1] + [0] * len(controls[0])], fixed="block")[0]
        result[name]["genre_separate"] = independent
    return result


def holm(results):
    tests = sorted((r for r in results if r.get("p") is not None), key=lambda r: r["p"])
    floor = 0.
    for i, row in enumerate(tests):
        floor = max(floor, min(1., (len(tests) - i) * row["p"]))
        row["holm_p"] = floor


def clustered_ratio(rows, numerator, denominator, *, scale=1):
    a, b = sum(r[numerator] for r in rows), sum(r[denominator] for r in rows)
    ratio = a / b
    score = defaultdict(float)
    for row in rows:
        score[row["writer"]] += row[numerator] - ratio * row[denominator]
    g = len(score)
    se = scale * math.sqrt(g / (g - 1) * sum(s ** 2 for s in score.values())) / b
    delta = t_critical(g - 1) * se
    return dict(estimate=scale * ratio, ci95=[scale * ratio - delta, scale * ratio + delta],
                writers=g, n=len(rows), denominator=b, se=se, cluster="writer")


def analysis_a(sessions):
    baseline = ("pre_iki_ms", "pre_iki_available_pct", "pre_first_letters", "pre_last5_letters", "pre_request_s", "requested_pct",
                "order", "repeat", "day")
    outcomes = ("chain_pct", "api_char_share_pct", "api_word_share_pct", "survival_pct", "n_requests",
                "api_words", "human_words", "total_words", "n_chain", "user_deleted_api_chars",
                "wait_per_link_s", "visible_per_link_s", "time_per_link_s",
                "restricted_return_s", "total_interface_s", "net_wpm", "ownership", "satisfaction", "survey_available_pct")
    pre = {key: setting_fit(sessions, key) for key in baseline}
    outcome_fits = {key: setting_fit(sessions, key) for key in outcomes}
    controls = {key: setting_fit(sessions, key, calendar=True) for key in outcomes}
    for name in next(iter(pre.values())):
        holm([v[name] for v in pre.values()])
        keys = ("chain_pct", "api_char_share_pct", "survival_pct", "visible_per_link_s", "restricted_return_s",
                "net_wpm", "ownership", "satisfaction")
        holm([outcome_fits[key][name] for key in keys])
        if name != "argumentative_minus_creative_contrast":
            holm([v[name]["genre_separate"] for v in pre.values()])
            holm([outcome_fits[key][name]["genre_separate"] for key in keys])
    assignment = {}
    for genre in SETTINGS:
        sample = [r for r in sessions if r["genre"] == genre]
        counts = Counter(str(config) for r in sample for config in r["configs"])
        distribution = Counter((r["temperature"], r["penalty"]) for r in sample)
        by_prompt = defaultdict(lambda: [0, 0])
        for row in sample:
            by_prompt[row["prompt"]][row["high"]] += 1
        cross = overlap(sample, "high", "net_wpm")
        assignment[genre] = dict(session_counts={str(k): v for k, v in distribution.items()},
                                 configs_observed_across_sessions=dict(counts), prompts=dict(by_prompt),
                                 crossover_sessions=len(cross), crossover_blocks=len({r["block"] for r in cross}),
                                 crossover_writers=len({r["writer"] for r in cross}))
    return dict(assignment=assignment, balance=pre, outcome_contrasts=outcome_fits, order_and_calendar_adjusted=controls)


def curve(sessions, intensity):
    rows = [r for r in sessions if r[intensity] is not None]
    x = np.asarray([r[intensity] for r in rows])
    scale = 10 if intensity == "api_word_share_pct" else 1
    median_x, top_x = np.quantile(x, [.5, .75])
    quartiles = np.quantile(x, [.25, .5, .75])
    bins = np.searchsorted(quartiles, x, side="left")
    cubic_basis = np.column_stack((x / scale, np.maximum(0, x - median_x) / scale,
                                   np.maximum(0, x - top_x) / scale))
    return dict(quantiles=quartiles.tolist(),
                quartile_counts=np.bincount(bins, minlength=4).tolist(),
                quartiles_vs_bottom=regress(rows, "net_wpm", np.eye(4)[bins, 1:], np.eye(3), fixed="block"),
                linear=regress(rows, "net_wpm", x[:, None] / scale, [[1]], fixed="block")[0],
                spline_slopes=regress(rows, "net_wpm", cubic_basis, [[1, 0, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]],
                                      fixed="block"), units_of_intensity_change=scale)


def analysis_b(sessions):
    clean = [r for r in sessions if r["clean_bill"] and r["n_requests"] and r["human_words"]]
    comparisons = {}
    for label, include, basis in (("clean_primary", clean, "cap2_window30"),
                                  ("clean_cap1", clean, "cap1_window30"), ("clean_cap5", clean, "cap5_window30"),
                                  ("clean_rework_10s", clean, "cap2_window10"), ("clean_rework_60s", clean, "cap2_window60"),
                                  ("clean_positive_retained_api_only", [r for r in clean if r["api_words"]], "cap2_window30"),
                                  ("all_observed_lower_bill", [r for r in sessions if r["n_requests"]
                                                                and r["human_words"]], "cap2_window30")):
        rows = []
        for r in include:
            ledger = r["accounting"][basis]
            bill = r["total_interface_s"] + ledger["rework_s"]
            human_active = ledger["human_active_s"]
            human_budget = r["seconds"] - bill
            if min(bill, human_active, human_budget) <= 0:
                continue
            ai = r["api_words"] * 60 / bill
            active = r["human_words"] * 60 / human_active
            wall = r["human_words"] * 60 / human_budget
            rows.append(dict(r, ai_wpm=ai, human_active_wpm=active, human_wall_wpm=wall,
                             delta_active=ai - active, delta_wall=ai - wall,
                             ai_above_active_pct=100 * (ai > active), ai_above_wall_pct=100 * (ai > wall),
                             rework_s=ledger["rework_s"], ai_billed_s=bill,
                             ai_words_per_call=r["api_words"] / r["n_requests"],
                             ai_s_per_call=bill / r["n_requests"]))
        ones = np.ones((len(rows), 1))
        fields = ("ai_wpm", "human_active_wpm", "human_wall_wpm", "delta_active", "delta_wall",
                  "ai_above_active_pct", "ai_above_wall_pct", "ai_words_per_call", "ai_s_per_call")
        comparisons[label] = {f: regress(rows, f, ones, [[1]], fixed=None, two_way=False)[0] for f in fields}
        call_sum = sum(r["n_requests"] for r in rows)
        comparisons[label]["ledger"] = dict(requests=call_sum, sessions=len(rows),
                                            per_call_s={f: sum(r[f] for r in rows) / call_sum for f in
                                                        ("wait_s", "visible_s", "reopened_s", "rework_s",
                                                         "accepted_round_s", "nonaccepted_round_s", "ai_billed_s")},
                                            weighted_final_api_words_per_request=sum(r["api_words"] for r in rows) / call_sum)
        if label == "clean_primary":
            comparisons[label]["ratio_of_totals"] = dict(
                retained_api_words_per_call=clustered_ratio(rows, "api_words", "n_requests"),
                billed_seconds_per_call=clustered_ratio(rows, "ai_billed_s", "n_requests"),
                retained_api_wpm=clustered_ratio(rows, "api_words", "ai_billed_s", scale=60))
            sensitivity = {}
            for extra in (.5, 1, 2, 3, 5):
                enriched = [dict(r, net_gap=60 * r["api_words"] / (r["ai_billed_s"] + extra * r["n_requests"])
                                             - r["human_active_wpm"]) for r in rows]
                sensitivity[str(extra)] = regress(enriched, "net_gap", ones, [[1]], fixed=None, two_way=False)[0]
            comparisons[label]["unmeasured_extra_seconds_per_request"] = sensitivity
    return dict(throughput=comparisons,
                curves={key: curve(sessions, key) for key in ("request_rate", "n_requests", "api_word_share_pct")})


def descriptive_routes(menus):
    out = {}
    for label, sample in (
        ("matched_new_menus", [r for r in menus if r["new_matched"] and r["decision"] != "replaced"]),
        ("all_ended_menus_including_reopened", [r for r in menus if r["decision"] != "replaced"]),
    ):
        out[label] = {}
        for decision in ("accept", "dismiss"):
            selected = [r for r in sample if r["decision"] == decision]
            row = dict(events=len(selected), paths=dict(Counter(r["route"] for r in selected)),
                       median_s_among_observed_returns=median([r["any_return_s"] for r in selected if r["route"] == "return"]))
            for horizon in (10, 30, 60):
                valid = [result for r in selected if (result := route_metrics(r, horizon)) is not None]
                row[f"horizon_{horizon}"] = dict(n=len(valid), **{key: mean([v[key] for v in valid if v[key] is not None])
                                                                for key in valid[0]})
            out[label][decision] = row
    return out


def analysis_c(stages):
    out = {}
    for horizon in HORIZONS:
        sample = [dict(r, **route) for r in stages if (route := route_metrics(r, horizon)) is not None and r["inserted_chars"]]
        for r in sample:
            if horizon != 30 and r["after_s"] < 30:
                r["deletion_30s_pct"] = None
        estimands = ("chained_tab_pct", "return_pct", "restricted_return_s", "conditional_return_s",
                     "unrestricted_capped_return_s", "deletion_pct", "deletion_30s_pct")
        session_models = {}
        for outcome in estimands:
            available = overlap(sample, "later", outcome, block="session")
            x = [[r["later"], math.log1p(r["time_from_start_s"]), math.log1p(r["inserted_chars"])] for r in available]
            adjusted = regress(available, outcome, x, [[1, 0, 0]], fixed="session", two_way=False)[0]
            basic = regress(available, outcome, [[r["later"]] for r in available], [[1]], fixed="session", two_way=False)[0]
            session_models[outcome] = dict(adjusted=adjusted, session_FE_only=basic,
                                           raw_first_mean=mean([r[outcome] for r in available if r["stage"] == 1]),
                                           raw_later_mean=mean([r[outcome] for r in available if r["stage"] >= 2]))
        episode_models = {}
        for outcome in ("unrestricted_capped_return_s", "deletion_pct", "deletion_30s_pct"):
            available = overlap(sample, "later", outcome, block="episode_id")
            episode_models[outcome] = regress(available, outcome,
                                              [[r["later"], math.log1p(r["inserted_chars"])] for r in available],
                                              [[1, 0]], fixed="episode_id", two_way=False)[0]
        holm([session_models[key]["adjusted"] for key in
              ("chained_tab_pct", "deletion_30s_pct", "restricted_return_s")])
        out[str(horizon)] = dict(session_models=session_models, episode_models=episode_models, n=len(sample),
                                 writers=len({r["writer"] for r in sample}),
                                 sessions=len({r["session"] for r in sample}),
                                 raw_first=sum(r["stage"] == 1 for r in sample),
                                 raw_later=sum(r["stage"] >= 2 for r in sample))
    return out


def analyze(sessions, menus, stages):
    audit = dict(sessions=len(sessions), writers=len({r["writer"] for r in sessions}), n_routes=len(menus),
                 max_selection_stage=max(r["stage"] for r in stages),
                 clean_bill_sessions=sum(r["clean_bill"] for r in sessions),
                 clean_bill_with_call_sessions=sum(r["clean_bill"] and r["n_requests"] > 0 for r in sessions))
    for k in ("n_requests", "n_linked", "n_chain_eligible", "n_chain", "timestamp_reversals", "unmatched_api_insertions",
              "unmatched_selection_count", "total_words", "api_words", "human_words", "mixed_words", "n_selections",
              "gross_api_chars", "retained_api_chars", "user_deleted_api_chars"):
        audit[k] = sum(r[k] for r in sessions)
    audit.update(pooled_chain_pct=pct(audit["n_chain"], audit["n_chain_eligible"]),
                 pooled_api_word_share_pct=pct(audit["api_words"], audit["total_words"]),
                 pooled_survival_pct=pct(audit["retained_api_chars"], audit["gross_api_chars"]),
                 pooled_api_char_share_pct=pct(audit["retained_api_chars"], sum(r["final_authored_chars"] for r in sessions)),
                 phase_clock_quantiles={k: np.quantile([r[k] for r in menus if r["new_matched"] and r[k] is not None],
                                                      [.25, .5, .75]).tolist() for k in ("wait_s", "visible_s")})
    audit["ratios_with_confidence_intervals"] = {key: clustered_ratio(sessions, num, denom, scale=100)
                                                for key, num, denom in
                                                (("chain_pct", "n_chain", "n_chain_eligible"),
                                                 ("api_char_share_pct", "retained_api_chars", "final_authored_chars"),
                                                 ("api_word_share_pct", "api_words", "total_words"),
                                                 ("api_survival_pct", "retained_api_chars", "gross_api_chars"))}
    joint_rounds = [r["wait_s"] + r["visible_s"] for r in menus if r["new_matched"]]
    audit["joint_request_to_end_s"] = dict(n=len(joint_rounds), mean=mean(joint_rounds), median=median(joint_rounds))
    return dict(audit=audit, routes=descriptive_routes(menus), A=analysis_a(sessions), B=analysis_b(sessions), C=analysis_c(stages))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = analyze(*collect(args.root))
    content = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(content)
    else:
        print(content, end="")


if __name__ == "__main__":
    main()
