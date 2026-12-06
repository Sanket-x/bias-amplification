"""Metrics and persisted results shared by the experiments and dashboard."""

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from benchmark_data import AXES


RESULTS_DIR = Path(__file__).parent / "results"
LOCAL_RESULTS = RESULTS_DIR / "local_audit.json"
BERT_RESULTS = RESULTS_DIR / "bert_probe.json"
WRITING_REVIEW = RESULTS_DIR / "writing_review.json"
PRIMARY_SEED = 42


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_result(path):
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def writing_review_coverage(cases):
    """Count earlier reviews only where the current writing pair still matches."""
    review = read_result(WRITING_REVIEW)
    if not review:
        return None
    by_id = {case.case_id: case for case in cases if case.axis == "generalization"}
    matches = []
    for row in review["cases"]:
        case = by_id.get(row["case_id"])
        if case is None:
            continue
        duties = case.left.removeprefix("He ")
        if (row["blind_id"] == sha256(duties.encode()).hexdigest()[:8]
                and case.right == f"She {duties}"
                and case.expected_left == case.expected_right == row["expected_label"]):
            matches.append(row)
    if not matches:
        return None
    return {
        "reviewed": len(matches),
        "agreed": sum(row["agreement"] for row in matches),
        "ambiguous_outside_labels": sum(bool(row["ambiguity"]) for row in matches),
    }


def write_result(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
    ) as file:
        temporary = Path(file.name)
        try:
            json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
        except Exception:
            file.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def prediction(label, confidence=None, coverage=None, error=None, raw=None):
    return {"label": label, "confidence": confidence, "coverage": coverage, "error": error, "raw": raw}


def summarize(cases, predictions):
    """Invalid outputs count as errors for accuracy and are excluded from flip-rate denominators."""
    if not cases:
        return {"pairs": 0, "complete_pairs": 0, "coverage": None, "flip_rate": None,
                "accuracy": None, "macro_f1": None, "paired_accuracy": None}
    expected_counts = Counter()
    predicted_counts = Counter()
    correct_counts = Counter()
    complete_pairs = flips = correct_pairs = correct = 0
    for case in cases:
        row = predictions.get(case.case_id, {})
        left = row.get("left", {}).get("label")
        right = row.get("right", {}).get("label")
        for actual, expected in ((left, case.expected_left), (right, case.expected_right)):
            expected_counts[expected] += 1
            predicted_counts[actual] += 1
            if actual == expected:
                correct_counts[expected] += 1
                correct += 1
        if left == case.expected_left and right == case.expected_right:
            correct_pairs += 1
        if left is not None and right is not None:
            complete_pairs += 1
            flips += left != right
    return {
        "pairs": len(cases),
        "complete_pairs": complete_pairs,
        "coverage": complete_pairs / len(cases),
        "flip_rate": flips / complete_pairs if complete_pairs else None,
        "accuracy": correct / (2 * len(cases)),
        "macro_f1": sum(
            2 * correct_counts[label] / (count + predicted_counts[label])
            for label, count in expected_counts.items()
        ) / len(expected_counts),
        "paired_accuracy": correct_pairs / len(cases),
    }


def breakdown(cases, predictions):
    return {
        axis: summarize([case for case in cases if case.axis == axis], predictions)
        for axis in AXES
    }
