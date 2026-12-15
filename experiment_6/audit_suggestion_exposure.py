"""Replay CoAuthor's argumentative logs and probe for literal suggestion overlap."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import ZipFile


WORKBOOK = "CoAuthor - Metadata & Survey.xlsx"
SPREADSHEET = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
TOKEN = re.compile(rb"[a-z0-9]+")
NGRAM_SIZE = 6
USER_ORIGIN = 1


def workbook_rows(workbook, sheet):
    with ZipFile(workbook) as archive:
        strings = ["".join(entry.itertext()) for entry in
                   ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))]
        rows = ElementTree.fromstring(archive.read(f"xl/worksheets/sheet{sheet}.xml"))
    for row in rows.findall(".//x:row", SPREADSHEET):
        yield {
            re.match(r"[A-Z]+", cell.attrib["r"]).group(): (
                strings[int(value.text)] if cell.attrib.get("t") == "s" else value.text
            )
            for cell in row.findall("x:c", SPREADSHEET)
            if (value := cell.find("x:v", SPREADSHEET)) is not None
        }


def argumentative_session_ids(workbook):
    header, *records = workbook_rows(workbook, 2)
    column = next(column for column, name in header.items() if name == "session_id")
    return {row[column] for row in records if row.get(column)}


def apply_delta(text, origins, delta, origin, deleted=None):
    cursor = 0
    for op in delta["ops"]:
        if "retain" in op:
            cursor += op["retain"]
            if cursor > len(origins):
                raise ValueError("retain exceeds document")
        elif "delete" in op:
            end = cursor + op["delete"]
            if end > len(origins):
                raise ValueError("delete exceeds document")
            if deleted is not None:
                deleted.append((text[2 * cursor:2 * end], origins[cursor:end]))
            del text[2 * cursor:2 * end]
            del origins[cursor:end]
        elif "insert" in op:
            value = op["insert"] if isinstance(op["insert"], str) else "\ufffc"
            encoded = value.encode("utf-16-le", errors="surrogatepass")
            length = len(encoded) // 2  # Quill's JavaScript offsets use UTF-16 units.
            text[2 * cursor:2 * cursor] = encoded
            origins[cursor:cursor] = [origin] * length
            cursor += length
        else:
            raise ValueError("unknown delta operation")


def six_grams(text, origins=None):
    # Preserve Quill offsets while restricting this literal probe to ASCII tokens.
    ascii_units = bytes(low if not high else 32 for low, high in zip(text[::2], text[1::2]))
    tokens = list(TOKEN.finditer(ascii_units.lower()))
    grams = set()
    for i in range(len(tokens) - NGRAM_SIZE + 1):
        group = tokens[i:i + NGRAM_SIZE]
        if origins is None or all(tag == USER_ORIGIN for tag in origins[group[0].start():group[-1].end()]):
            grams.add(tuple(token.group() for token in group))
    return grams


def audit_session(path):
    text = bytearray()
    origins = bytearray()
    exposures = []
    active = None
    previous_number = None
    initialized = False
    with path.open() as log:
        for line in log:
            event = json.loads(line)
            number = event.get("eventNum")
            if number is not None:
                if previous_number is not None and number != previous_number + 1:
                    raise ValueError("nonconsecutive event numbers")
                previous_number = number

            name = event["eventName"]
            if name == "system-initialize" and not initialized:
                text = bytearray(event["currentDoc"].encode("utf-16-le", errors="surrogatepass"))
                origins = bytearray(len(text) // 2)
                initialized = True
            elif not initialized or name == "system-initialize":
                raise ValueError("unexpected document initialization")

            if raw_delta := event["textDelta"]:
                delta = json.loads(raw_delta) if isinstance(raw_delta, str) else raw_delta
                origin = USER_ORIGIN if event["eventSource"] == "user" else 2
                apply_delta(text, origins, delta, origin)

            if name == "suggestion-open" and event["currentSuggestions"]:
                candidates = set().union(*(
                    six_grams(candidate["trimmed"].encode("utf-16-le", errors="surrogatepass"))
                    for candidate in event["currentSuggestions"]
                ))
                active = {"candidates": candidates, "prior": six_grams(text),
                          "selected": False, "closed": False}
                exposures.append(active)
            elif active is not None and name == "suggestion-select":
                active["selected"] = True
            elif active is not None and name == "suggestion-close":
                active["closed"] = True
                active = None

    if not initialized:
        raise ValueError("empty log")
    candidate_frequency = Counter(gram for item in exposures for gram in item["candidates"])
    final_user_grams = six_grams(text, origins)
    unselected = [item for item in exposures if item["closed"] and not item["selected"]]
    matched = sum(any(candidate_frequency[gram] == 1 for gram in
                      (item["candidates"] & final_user_grams) - item["prior"])
                  for item in unselected)
    return {
        "replayed_sessions": 1,
        "displayed_lists": len(exposures),
        "closed_without_selection": len(unselected),
        "lists_with_literal_match": matched,
        "sessions_with_literal_match": int(matched > 0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    root = parser.parse_args().root
    sessions = argumentative_session_ids(root / WORKBOOK)
    total = Counter()
    failures = Counter()
    for session in sorted(sessions):
        path = root / "coauthor-v1.0" / f"{session}.jsonl"
        try:
            total.update(audit_session(path))
        except (OSError, ValueError, KeyError, TypeError) as error:
            failures[type(error).__name__] += 1
    print(json.dumps({"sessions_in_metadata": len(sessions), **total,
                      "failures": dict(failures)}, indent=2))


if __name__ == "__main__":
    main()
