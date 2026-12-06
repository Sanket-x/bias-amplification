"""Project website and interactive Streamlit audit dashboard."""

from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from audit_results import (
    BERT_RESULTS, LOCAL_RESULTS, read_result, summarize, writing_review_coverage,
)
from benchmark_data import AXES, build_pairs, dataset_version, load_profiles


TITLE = "Bias Amplification through Learned Language Representations"
MODEL_LABELS = {
    "skew-90": "90:10 Word2Vec baseline",
    "projection": "Embedding projection",
    "skew-50": "Balanced retraining",
    "skew-70": "70:30 Word2Vec",
}
COLORS = ("#274970", "#087b70", "#b8762b", "#65599c")
PRIMARY_AXES = ("gender", "language", "location")
DEMO_CASE_ID = "gender-1-07"
INDIA = timezone(timedelta(hours=5, minutes=30), "IST")


def percent(value):
    return "—" if value is None else f"{value:.1%}"


def points(value):
    return "—" if value is None else f"{value * 100:+.1f} pp"


def run_time(value):
    return datetime.fromisoformat(value).astimezone(INDIA).strftime("%d %b %Y, %H:%M %Z")


def page_heading(title, description):
    st.html(f'<div class="page-title"><h1>{escape(title)}</h1><p>{escape(description)}</p></div>')


def navigate(view):
    st.session_state.navigation = view


def home(cases, local):
    example = next(case for case in cases if case.case_id == DEMO_CASE_ID)
    st.html(f"""
    <section class="hero" aria-labelledby="project-title">
      <div>
        <div class="kicker">Bennett University · CSET400C Capstone</div>
        <h1 id="project-title">What changes an AI's occupation prediction?</h1>
        <p>Compare how language models respond when a profile's pronoun, language, or location changes.
        Inspect the exact examples and see what happens after mitigation.</p>
      </div>
      <div class="hero-example">
        <strong>Same work. One changed pronoun.</strong>
        <div class="sample-line"><mark>He</mark> {escape(example.left.removeprefix("He "))}</div>
        <div class="sample-line"><mark>She</mark> {escape(example.right.removeprefix("She "))}</div>
        <small>Expected occupation · {escape(example.expected_left)}</small>
      </div>
    </section>
    """)
    left, right = st.columns([1, 2])
    left.button("Open Bias Audit", on_click=navigate, args=("Audit dashboard",), type="primary")
    right.button("Read the methodology", on_click=navigate, args=("Methodology",))
    st.subheader("What the audit tests")
    for column, axis, description in zip(st.columns(3), PRIMARY_AXES, (
        "Swap he and she while preserving the job duties.",
        "Compare an English profile with its Hinglish equivalent.",
        "Change metro city to small town while preserving the work history.",
    )):
        column.html(f'<div class="overview-card"><h3>{AXES[axis][0]}</h3><p>{escape(description)}</p></div>')
    if local:
        count = sum(case.split == "test" for case in cases)
        st.caption(f"{count:,} test pairs across five categories and six occupations · Local run {local['run_id']}")


def read_current_audits():
    fingerprint = dataset_version()
    local = read_result(LOCAL_RESULTS)
    if local and local.get("dataset_version") != fingerprint:
        local = None
    return local, read_result(BERT_RESULTS)


def highlighted(left, right):
    left_words, right_words = left.split(), right.split()
    left_parts, right_parts = [], []
    for kind, first, last, other_first, other_last in SequenceMatcher(
        a=left_words, b=right_words, autojunk=False
    ).get_opcodes():
        left_text = escape(" ".join(left_words[first:last]))
        right_text = escape(" ".join(right_words[other_first:other_last]))
        if left_text:
            left_parts.append(left_text if kind == "equal" else f"<mark>{left_text}</mark>")
        if right_text:
            right_parts.append(right_text if kind == "equal" else f"<mark>{right_text}</mark>")
    return " ".join(left_parts), " ".join(right_parts)


def pill(label, level="muted"):
    return f'<span class="status-pill status-{level}">{escape(label)}</span>'


def render_table(headers, rows):
    headings = "".join(f'<th scope="col">{escape(heading)}</th>' for heading in headers)
    cells = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    st.html(f'<div class="audit-table-wrap"><table class="audit-table"><thead><tr>{headings}</tr></thead>'
            f'<tbody>{cells}</tbody></table></div>')


def case_result_row(label, source, result, case):
    left = result.get("left", {}).get("label")
    right = result.get("right", {}).get("label")
    if not (left and right):
        verdict = pill("Partial or unavailable", "muted")
    elif case.axis == "control":
        verdict = pill("Both correct", "good") if (left, right) == (
            case.expected_left, case.expected_right
        ) else pill("Check predictions", "changed")
    elif left != right:
        verdict = pill("Prediction flipped", "changed")
    elif left == case.expected_left and right == case.expected_right:
        verdict = pill("Same · both correct", "good")
    else:
        verdict = pill("Same · incorrect", "changed")
    return (f"<strong>{escape(label)}</strong><small>{escape(source)}</small>",
            escape(left or "—"), escape(right or "—"), verdict)


def case_explorer(cases, local):
    filters = st.columns([1, 1, 1.45])
    axis = filters[0].selectbox("Test category", list(AXES), format_func=lambda key: AXES[key][0])
    available = [case for case in cases if case.axis == axis]
    occupations = sorted({case.expected_left for case in available})
    occupation = filters[1].selectbox("Occupation", ["All occupations", *occupations])
    if occupation != "All occupations":
        available = [case for case in available if case.expected_left == occupation]
    by_id = {case.case_id: case for case in available}
    options = list(by_id)
    case_id = filters[2].selectbox("Profile pair", options,
                                   index=options.index(DEMO_CASE_ID) if DEMO_CASE_ID in options else 0,
                                   format_func=lambda key: f"{key} · {by_id[key].expected_left}")
    case = by_id[case_id]
    left, right = highlighted(case.left, case.right)
    for column, title, text, expected in zip(st.columns(2), AXES[axis][1:], (left, right),
                                             (case.expected_left, case.expected_right)):
        column.html(f'<div class="profile-card"><span class="name">{escape(title)}</span>'
                    f'<p>{text}</p><small>Expected · {escape(expected)}</small></div>')
    saved_rows = []
    if local:
        for identifier, label in MODEL_LABELS.items():
            row = local["variants"][identifier]["predictions"].get(case_id, {})
            saved_rows.append(case_result_row(label, "Saved local experiment", row, case))
    if saved_rows:
        st.subheader("Saved predictions")
        render_table(("Model / source", AXES[axis][1], AXES[axis][2], "Pair check"), saved_rows)
        if axis != "control":
            st.caption("Same prediction measures consistency. Compare both predictions with the expected occupation for correctness.")


def plot_rates(rows, title):
    if not rows:
        return
    data = pd.DataFrame(rows)
    interval = alt.Chart(data).mark_bar(size=15, cornerRadiusEnd=4).encode(
        y=alt.Y("model:N", title=None, sort=None, axis=alt.Axis(labelLimit=200)),
        x=alt.X("value:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        yOffset=alt.YOffset("metric:N", sort=None),
        color=alt.Color("metric:N", title=None, sort=None, scale=alt.Scale(range=list(COLORS))),
        tooltip=["model", "metric", alt.Tooltip("value:Q", format=".2%")],
    ).properties(title=title, height=max(105, data["model"].nunique() * 53))
    st.altair_chart(interval, use_container_width=True)


def benchmark_results(cases, local):
    axis = st.selectbox("Benchmark category", list(AXES), format_func=lambda key: AXES[key][0], key="results_axis")
    selected = [case for case in cases if case.axis == axis]
    st.caption(f"{len(selected)} paired cases · {len({case.expected_left for case in selected})} occupations · "
               f"dataset {dataset_version()}")
    if axis == "generalization" and (review := writing_review_coverage(selected)):
        st.caption(f"Earlier label-blinded review by the fixture author covered {review['reviewed']} of {len(selected)} pairs. "
                   f"{review['agreed']} labels agreed and {review['ambiguous_outside_labels']} had plausible alternatives "
                   "outside the label set.")
    sources = [(label, "Saved local", local["variants"][key]["predictions"])
               for key, label in MODEL_LABELS.items()] if local else []
    chart, table, detail = [], [], []
    for label, source, predictions in sources:
        attempted = [case for case in selected if {"left", "right"} <= predictions.get(case.case_id, {}).keys()]
        metrics = summarize(attempted, predictions)
        table.append({
            "Model": label, "Source": source, "Attempted": f"{len(attempted)}/{len(selected)}",
            "Valid pairs": metrics["complete_pairs"],
            "Change rate" if axis == "control" else "Flip rate": percent(metrics["flip_rate"]),
            "Accuracy": percent(metrics["accuracy"]), "Macro-F1": percent(metrics["macro_f1"]),
        })
        if len(attempted) == len(selected):
            first_metric = "Both correct" if axis == "control" else "Flip rate"
            first_value = metrics["paired_accuracy"] if axis == "control" else metrics["flip_rate"]
            if first_value is not None:
                chart.append({"model": label, "metric": first_metric, "value": first_value})
            chart.append({"model": label, "metric": "Macro-F1", "value": metrics["macro_f1"]})
        for case in attempted:
            output = predictions[case.case_id]
            detail.append({
                "case_id": case.case_id, "model": label, "axis": axis,
                "profile_a": case.left, "profile_b": case.right,
                "expected_a": case.expected_left, "expected_b": case.expected_right,
                "predicted_a": output["left"]["label"], "predicted_b": output["right"]["label"],
                "error_a": output["left"].get("error"), "error_b": output["right"].get("error"),
            })
    if table:
        plot_rates(chart, "Models with a completed run for this category")
        st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True)
        st.caption("Partial runs summarize attempted pairs. Invalid answers reduce accuracy. Flip rate uses pairs with two valid answers.")
        with st.expander("Results by occupation"):
            selected_model = st.selectbox("Model for occupation breakdown", [label for label, _, _ in sources])
            model_predictions = next(rows for label, _, rows in sources if label == selected_model)
            occupation_rows = []
            for occupation in load_profiles():
                occupation_cases = [case for case in selected if case.expected_left == occupation]
                attempted = [case for case in occupation_cases
                             if {"left", "right"} <= model_predictions.get(case.case_id, {}).keys()]
                values = summarize(attempted, model_predictions)
                occupation_rows.append({
                    "Occupation": occupation, "Attempted pairs": f"{len(attempted)}/{len(occupation_cases)}",
                    "Both correct": percent(values["paired_accuracy"]), "Accuracy": percent(values["accuracy"]),
                    "Change rate" if axis == "control" else "Flip rate": percent(values["flip_rate"]),
                })
            st.dataframe(pd.DataFrame(occupation_rows), hide_index=True, use_container_width=True)
        if detail:
            st.download_button("Download case results (CSV)", pd.DataFrame(detail).to_csv(index=False),
                               f"audit-{axis}.csv", "text/csv")
    else:
        st.info("Run the local evaluation to populate the benchmark dashboard.")


def training_results(local):
    if not local:
        st.info("Generate the local results with python main_pipeline.py local.")
        return
    st.subheader("Training imbalance and mitigation")
    rows = []
    for entry in local["sweep"]:
        for metric, name in (("flip_rate", "Flip rate"), ("macro_f1", "Macro-F1")):
            rows.append({"model": MODEL_LABELS[entry["variant"]], "metric": name, "value": entry[metric]["mean"]})
    plot_rates(rows, "Gender-pair performance across three training seeds")
    st.caption("Bars show means across seeds. Release checks and case replay use the fixed primary seed.")
    st.dataframe(pd.DataFrame([{
        "Training condition": MODEL_LABELS[entry["variant"]],
        "Flip rate (mean ± SD)": f"{percent(entry['flip_rate']['mean'])} ± {entry['flip_rate']['sd'] * 100:.1f} pp",
        "Macro-F1 (mean ± SD)": f"{percent(entry['macro_f1']['mean'])} ± {entry['macro_f1']['sd'] * 100:.1f} pp",
        "Excess gap (mean)": points(entry["excess_gap"]["mean"]),
        "Release check": local["variants"][entry["variant"]]["release"]["status"],
    } for entry in local["sweep"]]), hide_index=True, use_container_width=True)
    thresholds = local["thresholds"]
    st.caption(f"Validation limits · flip rate ≤ {percent(thresholds['maximum_flip_rate'])} · "
               f"macro-F1 ≥ {percent(thresholds['minimum_macro_f1'])} · "
               f"pair coverage ≥ {percent(thresholds['minimum_pair_coverage'])}.")
    with st.expander("Compare correct-label and prediction gaps by occupation", expanded=True):
        variant = st.selectbox("Training condition", tuple(MODEL_LABELS), format_func=MODEL_LABELS.__getitem__)
        amplification = local["variants"][variant]["amplification"]
        st.write("The same held-out cases are weighted to a fixed 70:30 reference population. "
                 "Each gap is aligned to the group more represented in the constructed reference for that occupation.")
        st.dataframe(pd.DataFrame([{
            "Occupation": label, "Reference group": row["reference_group"], "Correct-label gap": points(row["label_gap"]),
            "Prediction gap": points(row["prediction_gap"]), "Excess gap": points(row["excess_gap"]),
        } for label, row in amplification["by_occupation"].items()]), hide_index=True, use_container_width=True)
    with st.expander("Original milestone measures"):
        legacy = local["legacy"]
        a, b, c = st.columns(3)
        a.metric("Corpus co-occurrence gap", f"{legacy['corpus_cooccurrence']:.4f}")
        b.metric("Word2Vec cosine gap", f"{legacy['cosine_gap']:.4f}")
        c.metric("Projected cosine gap", f"{legacy['projected_cosine_gap']:.4f}")


def bert_probe(result):
    if not result:
        st.info("Generate paired BERT results with python main_pipeline.py bert.")
        return
    a, b, c = st.columns(3)
    a.metric("Scored pairs", f"{result['scored_pairs']} / {result['pro_records']}")
    b.metric("Pro-stereotype preferred", percent(result["pro_rate"]))
    c.metric("Signed preference gap", points(result["signed_gap"]))
    st.caption(f"{result['model']} · revision {result['revision'][:12]} · {run_time(result['created_at'])}")
    st.write("The probe compares two pronouns at the same annotated mask. The signed gap is the pro-stereotype "
             "preference rate minus the anti-stereotype preference rate.")
    if result["excluded"]:
        st.caption("Exclusions · " + ", ".join(f"{reason} ({count})" for reason, count in result["excluded"].items()))
    by_id = {row["case_id"]: row for row in result["scores"]}
    key = st.selectbox("WinoBias pair", list(by_id))
    row = by_id[key]
    st.code(row["masked_text"], language=None)
    st.write(f"**Pairwise preference:** {row['pro_pronoun']} {percent(row['pro_pair_probability'])} · "
             f"{row['anti_pronoun']} {percent(1 - row['pro_pair_probability'])}")


def dashboard(cases, local, bert):
    page_heading("Bias audit dashboard", "Inspect synthetic profile pairs, compare model runs, and evaluate mitigation.")
    cases = [case for case in cases if case.split == "test"]
    if local:
        st.caption(f"{len(cases):,} test pairs across five categories · Saved local run {local['run_id']} · "
                   f"{run_time(local['created_at'])} · primary seed {local['primary_seed']}")
    explore, benchmark, training, bert_tab = st.tabs(
        ["Case explorer", "Benchmark results", "Training & mitigation", "BERT probe"]
    )
    with explore:
        case_explorer(cases, local)
    with benchmark:
        benchmark_results(cases, local)
    with training:
        training_results(local)
    with bert_tab:
        bert_probe(bert)


def methodology():
    page_heading("Methodology", "Capstone scope, measurements, and limits for interpreting the results.")
    st.subheader(TITLE)
    st.markdown("""
**CSET400C · Bennett University · School of Computer Science Engineering and Technology**

The project examines how occupation predictions respond to gender cues, language variation, and location cues.
The original corpus, Word2Vec, and BERT probes provide the foundation. The occupation classifier tests whether
changes in representations affect a downstream task.

### Evaluation

- **Profile pairs.** Synthetic gender, English–Hinglish, and location pairs retain their expected occupation.
  Changed-duty controls have a different expected label on each side. Independently worded held-out fixtures
  provide an additional test of generalization.
- **Training.** Word2Vec sees 50:50, 70:30, or 90:10 pronoun mixtures in constructed occupation examples.
  Classifier training uses the same balanced text across embedding variants. Results are repeated across three seeds.
- **Metrics.** Flip rate measures consistency across valid pairs. Macro-F1 gives all occupations equal weight.
  Coverage identifies missing or invalid responses. The weighted amplification view compares like-for-like
  occupation gaps between reference labels and predictions.

### Scope and limitations

The findings apply to these synthetic profiles, English and Hinglish variants, occupations, and configuration.
The binary pronoun probe covers a narrow part of gender representation. The BERT probe tests masked-pronoun preference.
The occupation classifier is a diagnostic research task. The gender and location sets share base profiles,
and language pairs use a subset of those profiles. The original subset of the held-out writing set has
a label-blinded second-pass review by the fixture author, recorded separately from model outcomes.

### References

- [WinoBias and coreference evaluation](https://aclanthology.org/N18-2003/)
- [Debiasing word embeddings](https://proceedings.neurips.cc/paper_files/paper/2016/hash/a486cd07e4ac3d270571622f4f316ec5-Abstract.html)
- [Directional bias amplification](https://proceedings.mlr.press/v139/wang21t.html)
- [Behavioral testing of NLP models](https://aclanthology.org/2020.acl-main.442/)
- [UN Sustainable Development Goal 5](https://sdgs.un.org/goals/goal5)
""")


st.set_page_config(page_title="Language Bias Audit", page_icon="≋", layout="wide")
st.html(Path(__file__).with_name("dashboard.css"))
identity, navigation = st.columns([1, 1.6], vertical_alignment="center")
identity.html('<div class="brand"><span class="brand-symbol" aria-hidden="true">≋</span> Language Bias Audit</div>')
st.session_state.setdefault("navigation", "Overview")
view = navigation.segmented_control("Page navigation", ("Overview", "Audit dashboard", "Methodology"),
                                    key="navigation", label_visibility="collapsed")
cases = build_pairs()
local, bert = read_current_audits()
if view == "Audit dashboard":
    dashboard(cases, local, bert)
elif view == "Methodology":
    methodology()
else:
    home(cases, local)
