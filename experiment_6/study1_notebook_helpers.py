"""Raw-log adapters and small display helpers for the Study 1 notebook."""

from bisect import bisect_right
from html import escape
from io import BytesIO
import json
from math import ceil, isclose
from statistics import NormalDist

from IPython.display import HTML, Image, display
import matplotlib.pyplot as plt
import numpy as np

import estimate_latency_identification as latency
import estimate_token_maxxing as token
import estimate_token_maxxing_followup as followup


BLUE = "#1d577f"
TEAL = "#06796f"
AMBER = "#b96c2d"
GRAY = "#667685"


def check_workspace(root):
    required = (root / "coauthor-v1.0", root / latency.WORKBOOK)
    missing = [path.name for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("CoAuthor 원본을 프로젝트 루트에 배치하세요. 누락 " + ", ".join(missing))
    plt.rcParams.update({
        "figure.dpi": 135, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#b9c6cb", "axes.labelcolor": "#244252", "axes.titleweight": "bold",
        "xtick.color": "#244252", "ytick.color": "#244252", "font.size": 10,
        "savefig.facecolor": "white",
    })


def latency_estimates(root):
    return latency.analyze(*latency.load(root))


def read_sessions(root):
    return token.collect(root, audit_factory=followup.StudyAudit)


def time_accounting(sessions, menus, stages):
    return token.analyze(sessions, menus, stages)


def expanded_rework(sessions):
    removed = sum(sum(row["deletion_chars"].values()) for row in sessions)
    assert removed == sum(row["user_deleted_api_chars"] for row in sessions)
    return followup.deletion_accounting(sessions)


def setting_decomposition(sessions):
    return followup.breakdown(sessions)


def sample_size_inputs(sessions):
    return followup.sizing(sessions)


def round_recruitment(sd, delta, target=.8, loss=.1, alpha=.05):
    """Normal-approximation recruitment for 1:1 two-sided comparison."""
    norm = NormalDist()
    quantiles = norm.inv_cdf(1 - alpha / 2) + norm.inv_cdf(target)
    analyzed_per_arm = ceil(2 * (sd * quantiles / delta) ** 2)
    return 2 * ceil(analyzed_per_arm / (1 - loss))


class TimelineAudit(followup.StudyAudit):
    """Find edits targeting one accepted suggestion using the main replay rules."""

    def __init__(self):
        super().__init__()
        self.late_deletions = {}
        self.interior_insertions = {}
        self.examples = []

    def record_user_edit(self, index, times, requests, insertions, erased, removed):
        super().record_user_edit(index, times, requests, insertions, erased, removed)
        for tag, count in removed.items():
            inserted = insertions[tag - 1].inserted
            if times[index] - times[inserted] > 30000:
                self.late_deletions.setdefault(tag, (index, count))
        for tag in self.inside:
            self.interior_insertions.setdefault(tag, index)

    def summarize(self, times, manual, requests, menus, insertions, rounds, session):
        # The witness must contain both kinds of edits and a direct return.
        by_end = {row["end_event"]: row for row in rounds}
        for tag in sorted(self.late_deletions.keys() & self.interior_insertions.keys()):
            item = insertions[tag - 1]
            menu = item.menu
            if menu is None or menu.request is None or menu.end is None:
                continue
            if by_end[menu.end]["route"] != "return":
                continue
            start = menu.request
            hit = bisect_right(manual, manual[item.selected + 1] + 4, lo=item.selected + 1) - 1
            cut, count = self.late_deletions[tag]
            add = self.interior_insertions[tag]
            if not item.selected < hit < add < cut or times[cut] - times[start] > 150000:
                continue
            self.examples.append(dict(
                q=start,
                event_indices={"Tab": start, "Display": menu.opened, "Select": item.selected,
                               "AI insert": item.inserted, "Back to 5 chars": hit,
                               "Inside edit": add, "Later deletion": cut},
                inserted_chars=item.size, deleted_chars=count,
            ))
        return super().summarize(times, manual, requests, menus, insertions, rounds, session)


def recorded_episode(root):
    """Replay a fixed archive session and expose only event types and delta counts."""
    path = root / "coauthor-v1.0" / f"{EXAMPLE_SESSION}.jsonl"
    audit = TimelineAudit()
    token.trace(path, EXAMPLE_SETTING, audit)
    if not audit.examples:
        raise ValueError("예시 세션에서 직접 복귀·내부 삽입·지연 삭제를 다시 확인하지 못했습니다.")
    case = audit.examples[0]
    with path.open(encoding="utf-8") as raw:
        indices = set(case["event_indices"].values())
        observed = {i: json.loads(line) for i, line in enumerate(raw) if i in indices}
    tab_time = observed[case["q"]]["eventTimestamp"]
    rows = []
    for label, i in case["event_indices"].items():
        event = observed[i]
        rows.append(dict(label=label, event_number=event.get("eventNum", i),
                         name=event["eventName"], source=event["eventSource"],
                         seconds=(event["eventTimestamp"] - tab_time) / 1000))
    for row in rows:
        if row["label"] == "AI insert":
            row["detail"] = f"수락 문구의 문자·숫자 {case['inserted_chars']}개에 출처 표지 부여"
        elif row["label"] == "Later deletion":
            row["detail"] = f"같은 수락 삽입의 문자·숫자 {case['deleted_chars']}개 삭제"
        else:
            row["detail"] = {
                "Tab": "작성자가 후보를 새로 요청", "Display": "후보 목록 표시",
                "Select": "후보 선택으로 목록 종료", "Back to 5 chars": "종료 후 직접 입력이 누적 5자에 도달",
                "Inside edit": "같은 AI 문구의 두 영숫자 사이에 사용자 텍스트 삽입",
            }[row["label"]]
    return rows


def show_table(headers, rows, caption=None):
    escaped = lambda value: escape(str(value))
    title = f"<caption>{escaped(caption)}</caption>" if caption else ""
    head = "".join(f'<th scope="col">{escaped(header)}</th>' for header in headers)
    body = "".join("<tr>" + "".join(f"<td>{escaped(value)}</td>" for value in row) + "</tr>" for row in rows)
    display(HTML(f'<table class="study1-table">{title}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'))


def clock_chart(rows):
    """Plot real event offsets with staggered rows for events sharing a timestamp."""
    fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
    locations = [row["seconds"] for row in rows]
    ranks = np.arange(len(rows))
    ax.hlines(ranks, 0, locations, color="#bfced5", linewidth=1.3)
    ax.scatter(locations, ranks, color=[BLUE] * 4 + [TEAL, AMBER, AMBER], s=49, zorder=3)
    ax.set(yticks=ranks, yticklabels=[row["label"] for row in rows], xlabel="Seconds since Tab",
           title="A real request and later edits to the same AI insertion")
    ax.invert_yaxis()
    ax.set_xlim(-max(locations) * .02, max(locations) * 1.18)
    for x, y in zip(locations, ranks):
        ax.annotate(f"{x:.2f}s", (x, y), xytext=(7, 0), textcoords="offset points", va="center")
    ax.grid(axis="x", color="#e9eef1")
    return fig


def show_figure(fig):
    with BytesIO() as buf:
        fig.savefig(buf, format="png", dpi=155, bbox_inches="tight", metadata={"Software": "Matplotlib"})
        display(Image(data=buf.getvalue()))
    plt.close(fig)


def ci_text(result, decimals=2, unit=""):
    est = result["estimate"]
    lo, hi = result["ci95"]
    return f"{est:+.{decimals}f} [{lo:+.{decimals}f}, {hi:+.{decimals}f}]{unit}"


def forest(ax, labels, results, xlabel):
    """Draw estimates and their existing 95% intervals around a zero reference."""
    positions = np.arange(len(results))
    points = [row["estimate"] for row in results]
    bounds = np.array([row["ci95"] for row in results])
    ax.axvline(0, color=GRAY, linestyle="--", linewidth=1.05)
    for pos, estimate, (lo, hi) in zip(positions, points, bounds):
        color = TEAL if lo > 0 or hi < 0 else BLUE
        ax.errorbar(estimate, pos, xerr=[[estimate - lo], [hi - estimate]], fmt="o",
                    color=color, markersize=5, capsize=3, linewidth=1.6)
    ax.set(yticks=positions, yticklabels=labels, xlabel=xlabel)
    ax.invert_yaxis()
    ax.grid(axis="x", color="#e9eef1")


def genre_row(table, field, genre):
    return table[field][f"{genre}_high_minus_low"]["genre_separate"]


def reference_json(root, filename):
    return json.loads((root / "experiment_6" / filename).read_text(encoding="utf-8"))


def verify_rows(pairs, abs_tol=1e-6):
    for label, current, prior in pairs:
        assert isclose(current, prior, rel_tol=0, abs_tol=abs_tol), f"{label}: {current} != {prior}"
    return [(label, f"{current:.6g}", f"{prior:.6g}", "일치") for label, current, prior in pairs]


# Archived request chosen for a clearly spaced direct return and both later edit types.
EXAMPLE_SESSION = "f5649183e4c24bd785459406069e0530"
EXAMPLE_SETTING = (.2, .5)
