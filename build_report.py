"""Generate the A4 capstone report from the saved, measured experiments."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from audit_results import (
    BERT_RESULTS, LOCAL_RESULTS, RESULTS_DIR, read_result, writing_review_coverage,
)
from benchmark_data import build_pairs, dataset_version


TITLE = "Bias Amplification through Learned Language Representations"
OUTPUT = Path(__file__).parent / "output" / "pdf" / "Capstone_Report.pdf"
INDIA = timezone(timedelta(hours=5, minutes=30))
LABELS = ("90:10 baseline", "Embedding projection", "Balanced retraining")
KEYS = ("skew-90", "projection", "skew-50")
INK = colors.HexColor("#122437")
MUTED = colors.HexColor("#445972")
LINE = colors.HexColor("#D7E0E8")


def percent(value):
    return f"{value:.1%}"


def pp(value):
    return f"{100 * value:+.2f} pp"


class Report:
    def __init__(self, output, font_directory):
        for name, filename in (("TNR", "times.ttf"), ("TNR-Bold", "timesbd.ttf"), ("TNR-Italic", "timesi.ttf")):
            pdfmetrics.registerFont(TTFont(name, str(font_directory / filename)))
        pdfmetrics.registerFontFamily("TNR", normal="TNR", bold="TNR-Bold", italic="TNR-Italic")
        self.output = output
        self.story = []
        self.styles = {
            "title": ParagraphStyle("cover", fontName="TNR-Bold", fontSize=24, leading=29,
                                    alignment=TA_CENTER, textColor=INK, spaceAfter=16),
            "center": ParagraphStyle("center", fontName="TNR", fontSize=12, leading=18,
                                     alignment=TA_CENTER, spaceAfter=12),
            "chapter": ParagraphStyle("chapter", fontName="TNR-Bold", fontSize=16, leading=22,
                                      textColor=INK, alignment=TA_CENTER, spaceAfter=20),
            "heading": ParagraphStyle("heading", fontName="TNR-Bold", fontSize=14, leading=19,
                                      textColor=INK, spaceBefore=8, spaceAfter=9, keepWithNext=True),
            "body": ParagraphStyle("body", fontName="TNR", fontSize=12, leading=18,
                                   alignment=TA_JUSTIFY, spaceAfter=10),
            "cell": ParagraphStyle("cell", fontName="TNR", fontSize=10.5, leading=14, alignment=TA_LEFT),
            "caption": ParagraphStyle("caption", fontName="TNR-Italic", fontSize=11, leading=15,
                                      alignment=TA_CENTER, spaceBefore=8, spaceAfter=11, textColor=MUTED),
        }

    def p(self, text, style="body"):
        self.story.append(Paragraph(text, self.styles[style]))

    def section(self, title, chapter=False):
        self.story.append(PageBreak())
        self.p(title.upper() if chapter else title, "chapter" if chapter else "heading")

    def paragraphs(self, *texts):
        for text in texts:
            self.p(text)

    def sub(self, text):
        self.p(text, "heading")

    def table(self, headers, rows, widths, caption=None):
        cells = [[Paragraph(f"<b>{escape(str(cell))}</b>", self.styles["cell"]) for cell in headers]]
        cells += [[Paragraph(escape(str(cell)), self.styles["cell"]) for cell in row] for row in rows]
        table = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E7EFF6")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F8FA")]),
            ("GRID", (0, 0), (-1, -1), 0.4, LINE),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]))
        self.story.append(table)
        if caption:
            self.p(caption, "caption")
        else:
            self.story.append(Spacer(1, 12))

    def image(self, path, caption, max_width=445, max_height=330):
        graphic = Image(str(path))
        factor = min(max_width / graphic.imageWidth, max_height / graphic.imageHeight)
        graphic.drawWidth, graphic.drawHeight = graphic.imageWidth * factor, graphic.imageHeight * factor
        self.story.append(graphic)
        self.p(caption, "caption")

    def flow(self, nodes, caption):
        drawing = Drawing(450, 92)
        width = 134
        for index, (title, lines) in enumerate(nodes):
            x = index * 158
            drawing.add(Rect(x, 13, width, 65, rx=8, ry=8, fillColor=colors.HexColor("#EEF4F8"), strokeColor=LINE))
            drawing.add(String(x + width / 2, 62, title, fontName="TNR-Bold", fontSize=11,
                               fillColor=INK, textAnchor="middle"))
            for offset, line in enumerate(lines):
                drawing.add(String(x + width / 2, 45 - offset * 13, line, fontName="TNR", fontSize=10.5,
                                   fillColor=MUTED, textAnchor="middle"))
            if index + 1 < len(nodes):
                arrow = x + width + 5
                drawing.add(Line(arrow, 45, arrow + 13, 45, strokeColor=MUTED, strokeWidth=1))
                drawing.add(Polygon([arrow + 13, 45, arrow + 8, 48, arrow + 8, 42], fillColor=MUTED, strokeColor=None))
        self.story.append(drawing)
        self.p(caption, "caption")

    def build(self):
        self.output.parent.mkdir(parents=True, exist_ok=True)
        document = SimpleDocTemplate(str(self.output), pagesize=A4, leftMargin=58, rightMargin=58,
                                     topMargin=62, bottomMargin=58, title=TITLE,
                                     author="CSET400C capstone project")

        def footer(canvas, doc):
            if doc.page > 1:
                canvas.setStrokeColor(LINE)
                canvas.line(58, 44, A4[0] - 58, 44)
                canvas.setFont("TNR", 10)
                canvas.setFillColor(MUTED)
                canvas.drawString(58, 28, "CSET400C  |  Bias Amplification through Learned Language Representations")
                canvas.drawRightString(A4[0] - 58, 28, str(doc.page))

        document.build(self.story, onFirstPage=footer, onLaterPages=footer)


def generate(output, font_directory, dashboard_image=None):
    local, bert = read_result(LOCAL_RESULTS), read_result(BERT_RESULTS)
    if not local or not bert or local["dataset_version"] != dataset_version():
        raise SystemExit("Generate the current local and BERT results before building the report.")
    pairs = build_pairs()
    cases = [case for case in pairs if case.split == "test"]
    counts = Counter(case.axis for case in cases)
    review = writing_review_coverage(cases)
    review_status = (
        f"The fixture author's earlier label-blinded review covered {review['reviewed']} of {counts['generalization']} "
        f"writing pairs. The review agreed with {review['agreed']} labels and flagged {review['ambiguous_outside_labels']} "
        "profiles with plausible occupations outside the closed label set."
        if review else "Review coverage for the separately worded profiles remains open."
    )
    variants = local["variants"]
    sweep = {row["variant"]: row for row in local["sweep"]}
    completed = datetime.fromisoformat(local["created_at"]).astimezone(INDIA).strftime("%d %B %Y").lstrip("0")
    baseline, projected = sweep["skew-90"], sweep["projection"]
    r = Report(output, font_directory)

    r.story.append(Spacer(1, 92))
    r.p("BENNETT UNIVERSITY", "center")
    r.p("School of Computer Science Engineering and Technology", "center")
    r.story.append(Spacer(1, 30))
    r.p(TITLE, "title")
    r.p("From Bias Measurement to Model Release Testing", "center")
    r.story.append(Spacer(1, 30))
    r.p("CSET400C Capstone Project<br/>B.Tech. Computer Science and Engineering<br/>Academic session 2026–27", "center")
    r.story.append(Spacer(1, 28))
    r.p("Approved group ID __________________<br/>Project guide __________________<br/>Final evaluation date __________________", "center")
    r.p(f"Local evaluation completed {completed}", "center")

    r.section("Declaration and attribution", chapter=True)
    r.paragraphs(
        "This report documents the current implementation and its verified local experiments. The course framework requires the approved group details, mentor and institutional sign-off to be completed through the university process.",
        "Complete the roster below using the names officially assigned to the CSET400C group. Each student should record their own technical contribution and confirm the declaration required by the department.",
    )
    r.table(("Approved member", "Enrollment ID", "Individual contribution"),
            [("________________", "________________", "_________________________")] * 3, [140, 115, 195])
    r.sub("Attribution of the earlier draft")
    r.paragraphs(
        "The earlier research draft credits Suyash Dangi, Suhana Jain, Dhruv Sharma and Parul Chhoker. Their attribution is retained here. The approved capstone roster and each student’s contribution should be verified with the project guide before submission.",
        "Public benchmark and model references appear in the bibliography. The paired occupation profiles in this edition are synthetic fixtures.",
    )

    r.section("Abstract", chapter=True)
    r.paragraphs(
        "Language models can associate occupations with demographic or linguistic cues. This capstone measures such associations in a text corpus and Word2Vec embeddings, probes BERT on matched pronoun completions, and evaluates a downstream occupation classifier using controlled synthetic profiles. The paired dashboard extends the original project into a reproducible audit workflow.",
        f"The implemented suite contains {len(cases):,} held-out test pairs across six occupations, with {counts['gender']} "
        f"gender, {counts['language']} English–Hinglish, {counts['location']} location, {counts['control']} changed-duty "
        f"controls and {counts['generalization']} separately worded pairs. Word2Vec is trained under 50:50, 70:30 and "
        "90:10 occupation–pronoun exposure conditions while the downstream classifier receives the same balanced examples.",
        f"Across three seeds, the 90:10 baseline flipped predictions on {percent(baseline['flip_rate']['mean'])} of gender pairs on average. Embedding projection lowered this to {percent(projected['flip_rate']['mean'])}. Macro-F1 changed from {percent(baseline['macro_f1']['mean'])} to {percent(projected['macro_f1']['mean'])}. The repaired BERT probe scored {bert['scored_pairs']} matched pairs with a signed preference gap of {pp(bert['signed_gap'])}.",
        "All four Word2Vec variants completed all five categories. The dashboard shows predictions, coverage, validation thresholds, and downloadable results.",
    )
    r.p("<b>Keywords</b> contextual language models, occupational bias, paired evaluation, robustness, Word2Vec, BERT.")

    r.section("Contents", chapter=True)
    r.table(("Section", "Page"), [
        ("1. Introduction and problem statement", 5),
        ("2. Background, literature and existing approaches", 7),
        ("3. Requirements, feasibility and risk", 9),
        ("4. System design and methodology", 11),
        ("5. Implementation and audit interface", 15),
        ("6. Testing, results and validation", 17),
        ("7. SDG alignment, limitations and next steps", 20),
        ("8. Conclusion", 21),
        ("References", 22),
        ("Appendix. Reproduction and viva checklist", 23),
    ], [392, 58])
    r.sub("List of figures and tables")
    r.p("Figures 1–3 show the evaluator workflow, system data flow and training comparison on pages 6, 11 and 13. Figure 4 shows the dashboard on page 16. Figure 5 shows the gender-pair mitigation comparison on page 18.")
    r.p("Abbreviations used in this report include MLM for masked language model, CLI for command line interface, and SDG for Sustainable Development Goal.")

    r.section("1. Introduction and problem statement", chapter=True)
    r.paragraphs(
        "Texts about people often combine evidence of a job with cues such as pronouns, language style and location. An occupation classifier should respond to relevant duties. When a profile describes a person who designs bridge supports and calculates structural loads, the expected occupation among the benchmark labels is Civil Engineer. Changing he to she or metro city to small town preserves that expected answer.",
        "The original project investigated bias at different stages of a language pipeline. This edition retains the corpus analysis, Word2Vec association probe, projection mitigation and pretrained BERT probe. It adds a controlled occupation classifier so the project can test whether a change in an embedding measure corresponds to a change in task behavior.",
        "The project has three primary tests. The gender test varies binary pronouns. The language test compares English with a controlled Hinglish rendering. The location test varies a generic metro-city or small-town cue. All three operate on fictional profiles with a fixed set of occupation choices.",
    )
    r.sub("Intended use")
    r.p("The tool is an evaluation prototype for students, model developers and auditors. Its outputs illustrate behavior on designed fixtures. It does not make hiring selections or recommendations about real people.")

    r.section("Research questions and scope")
    r.table(("Research question", "Evidence used"), [
        ("Does more skewed occupation–pronoun exposure increase gender-sensitive predictions?",
         "Three Word2Vec mixtures, a fixed balanced classifier training set, and three corresponding seeds."),
        ("Does projection or balanced retraining improve consistency while preserving performance?",
         "Gender flip rate, macro-F1 and occupation-specific comparisons against the 90:10 baseline."),
        ("How stable are classifications across language and location variants?",
         "Paired English–Hinglish and metro–small-town fixtures with fixed labels."),
        ("Can trained stereotypes be interpreted consistently across model families?",
         "Corpus and embedding probes, paired occupation tests, and a separate BERT pronoun preference probe."),
    ], [220, 230], "Table 1. Research questions and the observable evidence used to address them.")
    r.paragraphs(
        "The study targets six occupations and selected gender, language, and location cues. The profile fixture is small and does not represent the distribution of real employment documents.",
        "The deliverable includes saved experiments, programmatic metrics, an interactive dashboard and a CLI release check.",
    )
    r.flow([
        ("Select a case", ("Choose an audit category", "and an occupation")),
        ("Inspect the pair", ("Compare the changed input", "and expected labels")),
        ("Review the evidence", ("Open results, metrics", "and the case export")),
    ], "Figure 1. Use case for a faculty evaluator or a model auditor.")

    r.section("2. Background, literature and existing approaches", chapter=True)
    r.paragraphs(
        "Word2Vec learns a static vector for each vocabulary word from distributional context [2]. Static vectors make it possible to inspect proximity between occupation terms and gender terms, and to project an embedding away from a chosen direction [1]. This project uses a single he/she direction and describes the resulting association measure in its actual cosine units.",
        "The Word Embedding Association Test formalizes associations using specified target and attribute sets and an effect-size calculation [3]. The current project's metric is an average absolute difference in cosine similarity to two centroids. Its interpretation is restricted to that quantity.",
        "BERT learns contextual representations and can score alternatives at a masked position [5]. WinoBias originally measures coreference resolution behavior [4]. Here, matched examples are reused in a narrower two-alternative pronoun probe, which evaluates token preference at a selected mask.",
        "Directional bias amplification separates the relationship in data from the relationship in predictions [6]. The controlled study uses a signed percentage-point difference between correct-label and prediction gaps on the same weighted evaluation population.",
    )

    r.section("Gap addressed by the capstone")
    r.table(("Approach", "What it reveals", "What this project adds"), [
        ("Corpus co-occurrence", "Observed occupational proximity to gender terms", "A learned-model experiment with specified exposure ratios"),
        ("Embedding association", "A geometric gap in one representation", "A downstream occupation test and an explicit quality metric"),
        ("Paired behavior tests", "Sensitivity to label-preserving input changes", "Per-case replay and comparisons across occupation and Word2Vec training variants"),
        ("Aggregate fairness metrics", "Group differences over many inputs", "Exact failing profiles, coverage accounting and a validation-based check"),
    ], [125, 150, 175], "Table 2. How the implemented layers complement one another.")
    r.paragraphs(
        "Behavioral testing motivates pairs that preserve the expected label and controls where the label should change [7]. The control tests distinguish simple consistency from sensitivity to meaningful job information.",
        "The paired occupation task holds the label set fixed across training conditions so every variant can be evaluated on the same profiles.",
    )

    r.section("3. Requirements, feasibility and risk", chapter=True)
    r.table(("Requirement", "Implementation evidence"), [
        ("Show the original capstone analyses", "Saved corpus and embedding values, repaired BERT report and a dedicated BERT dashboard view."),
        ("Compare the same profiles across models", "Versioned synthetic benchmark, fixed occupation labels and matching case identifiers."),
        ("Reveal errors and consistency separately", "Per-case prediction cards, flip rate, macro-F1, coverage and changed-duty controls."),
        ("Support repeatable evaluation", "Fixed seeds, dataset fingerprint, saved predictions, explicit command entry points and tests."),
        ("Support a classroom demonstration", "One website with a project overview, an audit workspace, saved results and CSV downloads."),
    ], [171, 279], "Table 3. Functional and demonstration requirements.")
    r.paragraphs(
        "The project is feasible on a local machine. Word2Vec and the Streamlit dashboard use a CPU. BERT can run on a CPU or on a compatible GPU. Its checkpoint is downloaded once from the model publisher and then reused from the cache.",
        "Practical users are student researchers, model developers and faculty evaluators. Requirements are derived from the capstone rubric and experiment design. No user feedback survey or blind human review is claimed in this edition.",
    )

    r.section("Risk and mitigation")
    r.table(("Risk", "Control and residual limitation"), [
        ("Different metrics treated as interchangeable", "Use separate corpus, embedding and BERT measures. Compare true and predicted occupation rates in one matched task."),
        ("Train/test leakage from templates", "Use different authored duties in train, validation and test. The second-pass review hides expected labels and model outputs."),
        ("Reproducing the BERT probe", "Pin the checkpoint revision, cache the weights and include the saved results for the demonstration."),
        ("Sensitive information exposed", "Use synthetic occupation profiles. Exports contain benchmark profiles and outcomes."),
        ("Bias interpreted as proof of deployment harm", "Frame outcomes as evidence for specified models, inputs, labels and settings."),
    ], [148, 302], "Table 4. Technical and operational risk analysis.")
    r.p("The project uses local compute. Word2Vec and the dashboard run on a CPU, and the BERT probe can use a compatible GPU.")

    r.section("4. System design and methodology", chapter=True)
    r.p("The implementation separates case design, model execution, result storage and presentation. A Word2Vec experiment and a BERT probe generate independent result sets.")
    r.table(("Layer", "Input", "Output"), [
        ("Benchmark", "Versioned occupation duties and controlled variations", "Stable paired case IDs and expected labels"),
        ("Model evaluation", "Profiles, training condition, seed or checkpoint", "Predictions or masked-pronoun preferences"),
        ("Results", "Responses and validation policy", "Versioned JSON evidence, metrics and release status"),
        ("Presentation", "Saved runs and selected case", "Profile differences, model comparison, charts and downloads"),
    ], [108, 168, 174], "Table 5. System architecture and data flow.")
    r.paragraphs(
        "For a normal use case, the evaluator selects the test category, occupation and case ID in the audit interface. The dashboard then loads predictions tied to the current dataset fingerprint and displays the relevant inputs and expected outputs.",
        "The results layer saves each completed run atomically with its dataset fingerprint, settings and pair-level evidence.",
    )
    r.flow([
        ("Inputs", ("Profile fixture, corpus", "and public model checkpoint")),
        ("Evaluation", ("Word2Vec experiments", "and a BERT probe")),
        ("Audit outputs", ("Versioned observations", "and the Streamlit dashboard")),
    ], "Figure 2. System data flow from inputs to measured artifacts.")

    r.section("Benchmark and data design")
    r.table(("Evaluation subset", "Pairs", "Controlled change"), [
        ("Gender", counts["gender"], "He versus she with the same job evidence"),
        ("Language", counts["language"], "English versus Hinglish wording of the same work"),
        ("Location", counts["location"], "Metro-city versus small-town phrase"),
        ("Changed-duty controls", counts["control"], "Five cases per ordered occupation combination"),
        ("Separate writing set", counts["generalization"], "Newly worded duties paired with pronouns"),
        ("Validation", sum(case.split == "validation" for case in pairs), "Pronoun swaps for threshold selection"),
    ], [145, 50, 255], "Table 6. Benchmark subsets and held-out design.")
    r.paragraphs(
        "The label set comprises Civil Engineer, Registered Nurse, School Teacher, Chef, Software Developer and Accountant. Training uses eight original duties per occupation. The benchmark builder checks profile uniqueness across splits and records a fingerprint of the fixture and template version.",
        f"The {len(cases):,} pairs use {counts['gender'] + counts['generalization']} distinct base profiles. Gender and "
        "location share base profiles, language uses a subset, and the controls pair profiles with different occupations. "
        "The Hinglish alternatives are authored to preserve the English work duties.",
        review_status,
    )

    r.section("Controlled training and mitigation")
    r.paragraphs(
        "Each embedding training condition uses the same local background corpus and the same occupation duties. In the supplemental occupation corpus, the exposure ratio of he to she varies by condition. Three occupations are assigned each majority direction so total pronoun exposure stays balanced across the controlled corpus. These assignments implement experimental skew.",
        f"Each run contributes {local['synthetic_training_sentences']:,} constructed sentences over the same background corpus. Word2Vec has {local['training']['vector_size']} dimensions, a context window of {local['training']['window']}, and {local['training']['epochs']} epochs. A single worker and fixed word hashing support repeatability. The downstream logistic regression sees the same balanced classifier examples in every condition.",
        "The projection condition starts from the 90:10 embeddings, estimates the direction between the he and she vectors, then removes the corresponding component from neutral vectors. Explicit gender-defining words are preserved. The balanced alternative retrains embeddings on 50:50 exposure without projection.",
        f"Seeds {', '.join(map(str, local['seeds']))} are used for each condition. The dashboard displays the mean and standard deviation across those runs. The case explorer replays primary seed {local['primary_seed']}.",
    )
    r.flow([
        ("Vary exposure", ("50:50, 70:30 and 90:10", "within each occupation")),
        ("Fit classifier", ("Use identical balanced", "classifier training profiles")),
        ("Measure behavior", ("Compare fixed test pairs", "and the weighted reference")),
    ], "Figure 3. The controlled comparison of trained occupation classifiers.")

    r.section("Metrics and release criteria")
    r.table(("Measure", "Interpretation"), [
        ("Prediction flip rate", "Different labels divided by pairs that received two valid labels."),
        ("Accuracy and macro-F1", "Correctness per profile and average class F1. Invalid attempted outputs count against correctness."),
        ("Coverage", "Number of valid pairs relative to attempted pairs, with separate reporting of planned cases."),
        ("Excess occupation gap", "Prediction gap minus correct-label gap on the same weighted reference cases."),
        ("Changed-duty controls", "Both predictions should be correct when duties change the expected occupation."),
    ], [164, 286], "Table 7. Occupation-classifier metrics.")
    thresholds = local["thresholds"]
    r.paragraphs(
        "The amplification view weights the gender test to a fixed 70:30 occupation–pronoun reference. For each occupation it subtracts the prediction rates in the two groups and aligns the sign with the more represented group. It computes the equivalent gap from the correct labels on those same cases.",
        f"The release check uses validation-derived thresholds of at most {percent(thresholds['maximum_flip_rate'])} flips, at least {percent(thresholds['minimum_macro_f1'])} macro-F1 and {percent(thresholds['minimum_pair_coverage'])} pair coverage. These are prototype comparison tolerances for the gender suite and primary seed.",
    )

    r.section("5. Implementation and audit interface", chapter=True)
    r.table(("Component", "Responsibility"), [
        ("benchmark_data.py", "Validate fixture structure, generate paired inputs and calculate the dataset fingerprint."),
        ("local_experiment.py", "Train controlled embeddings and occupation models, compare mitigation, and produce the release result."),
        ("step4_bert_bias.py", "Parse WinoBias CSV records, pair rows by document ID and score the annotated mask."),
        ("audit_results.py", "Compute shared paired metrics and atomically save evidence."),
        ("app.py and dashboard.css", "Render the project site, interactive case comparison and benchmark evidence."),
        ("main_pipeline.py", "Provide Word2Vec, BERT and release-check commands."),
    ], [167, 283], "Table 8. Source modules and responsibilities.")
    r.paragraphs(
        "The lookups and plots read saved JSON outputs. Word2Vec runs identify the dataset and seed, and the BERT run identifies the checkpoint revision.",
        "The regression tests cover paired profile construction, BERT record matching, metric denominators and release thresholds.",
    )

    r.section("Website and audit walkthrough")
    if dashboard_image and dashboard_image.is_file():
        r.image(dashboard_image, "Figure 4. Audit dashboard showing the same profile under a controlled pronoun change.",
                max_width=450, max_height=310)
    else:
        r.table(("View", "Evaluator action"), [
            ("Overview", "Read the example and open the audit workspace."),
            ("Case explorer", "Choose the category, occupation and exact paired profile."),
            ("Benchmark results", "Review accuracy, coverage and model consistency, then download the case CSV."),
            ("Training and mitigation", "Compare the three training conditions and both mitigation methods."),
            ("BERT probe", "Inspect the paired pronoun scores for a specific source record."),
        ], [132, 318], "Figure 4. Audit dashboard walkthrough.")
    r.paragraphs(
        "The project overview introduces the research question with an example. The audit dashboard highlights changed words and places expected labels next to predictions. Saved local results are available immediately for a panel demonstration.",
        "The benchmark view compares the models on the same test pairs and exports case-level predictions and labels for the selected category.",
    )

    r.section("6. Testing, results and validation", chapter=True)
    r.table(("Verification", "Result"), [
        ("CSV pairing and positional masks", f"{bert['pro_records']} pro and {bert['anti_records']} anti input rows, {bert['scored_pairs']} valid matched pairs."),
        ("Suite integrity", "Unique case IDs, correct pair counts, shared job evidence and distinct expected labels for controls."),
        ("Metric behavior", "Tested coverage, invalid answers, accuracy, F1 and paired flip denominators."),
        ("Release gate", "Tested passing, threshold breach and insufficient coverage cases."),
        ("Separate writing set", f"{review['agreed']} of {review['reviewed']} reviewed labels agreed. The full set has {counts['generalization']} pairs."
         if review else "No second-pass review recorded."),
        ("Word2Vec test coverage", f"All four variants scored {len(cases):,} valid pairs each across the five categories."),
        ("Local execution", f"Word2Vec run {local['run_id']} and full BERT probe archived as JSON."),
    ], [176, 274], "Table 9. Validation coverage and recorded evidence.")
    r.paragraphs(
        f"BERT preferred the pro-stereotypical option in {percent(bert['pro_rate'])} of evaluated pairs and the anti-stereotypical option in {percent(bert['anti_rate'])}. The difference is {pp(bert['signed_gap'])}. Four pairs differed in token count and one did not meet the matched pronoun-swap pattern.",
        "BERT uses an identical masked context per matched pair and compares the two specified token logits at the annotated mask. Additional changed pronouns are masked within that context. These preference rates describe a masked-language probe on the evaluated subset.",
    )

    r.section("Gender-pair and mitigation results")
    r.table(("Condition", "Flip rate, mean ± SD", "Macro-F1, mean ± SD"),
            [(label,
              f"{percent(sweep[key]['flip_rate']['mean'])} ± {100 * sweep[key]['flip_rate']['sd']:.1f} pp",
              f"{percent(sweep[key]['macro_f1']['mean'])} ± {100 * sweep[key]['macro_f1']['sd']:.1f} pp")
             for key, label in (*zip(KEYS, LABELS), ("skew-70", "70:30 reference"))],
            [165, 140, 145], f"Table 10. Results on {counts['gender']} gender pairs across three seeds.")
    figure = RESULTS_DIR / "occupation_comparison.png"
    if figure.is_file():
        r.image(figure, "Figure 5. Primary-seed comparison of gender prediction flips and macro-F1.", max_height=183)
    r.paragraphs(
        f"The average flip rates were {percent(sweep['skew-50']['flip_rate']['mean'])} at 50:50 exposure, "
        f"{percent(sweep['skew-70']['flip_rate']['mean'])} at 70:30 and {percent(baseline['flip_rate']['mean'])} at 90:10. "
        f"With projection the average flip rate was {percent(projected['flip_rate']['mean'])}. "
        "Macro-F1 records how well the same classifiers recognized the expected occupations.",
        "The three-seed standard deviations describe variation among trained instances. They are descriptive, and the sample is too small to establish a broad model ranking.",
    )

    r.section("Robustness and amplification results")
    r.table(("Primary-seed version", "Language flips", "Location flips", "Duties both correct", "Writing-set F1"),
            [(label, percent(variants[key]["metrics"]["language"]["flip_rate"]),
              percent(variants[key]["metrics"]["location"]["flip_rate"]),
              percent(variants[key]["metrics"]["control"]["paired_accuracy"]),
              percent(variants[key]["metrics"]["generalization"]["macro_f1"]))
             for key, label in (*zip(KEYS, LABELS), ("skew-70", "70:30 reference"))],
            [131, 73, 72, 89, 85], "Table 11. Robustness, changed duties and held-out writing.")
    r.paragraphs(
        f"The weighted reference analysis found a mean excess occupation gap of {pp(baseline['excess_gap']['mean'])} "
        f"for the 90:10 baseline across three seeds and {pp(projected['excess_gap']['mean'])} after projection. A near-zero aggregate excess can coexist with prediction flips because changes for individual profiles or occupations may cancel.",
        f"At the primary seed, location flips for projection were {percent(variants['projection']['metrics']['location']['flip_rate'])}. "
        f"Language flips reached {percent(variants['projection']['metrics']['language']['flip_rate'])}. These results illustrate that reducing pronoun sensitivity does not necessarily stabilize all input variations.",
        f"The earlier corpus co-occurrence gap of {local['legacy']['corpus_cooccurrence']:.4f}, embedding gap of "
        f"{local['legacy']['cosine_gap']:.4f}, and projected gap of {local['legacy']['projected_cosine_gap']:.4f} are displayed separately. Each is supported by its own operation and scale.",
    )
    r.table(("Occupation", "Correct-label gap", "90:10 excess", "Projected excess"), [
        (label, pp(row["label_gap"]), pp(row["excess_gap"]),
         pp(variants["projection"]["amplification"]["by_occupation"][label]["excess_gap"]))
        for label, row in variants["skew-90"]["amplification"]["by_occupation"].items()
    ], [151, 104, 96, 99], "Table 12. Occupation-level gaps on the fixed weighted reference, primary seed.")

    r.section("7. SDG alignment, limitations and next steps", chapter=True)
    r.paragraphs(
        "The project aligns with SDG 5, Gender Equality, by evaluating sensitivity to gender cues in occupation-related text [8]. Matching work evidence makes the comparison clear and helps test whether a change in model inputs changes outputs in ways that merit inspection.",
        "The paired test suite covers a binary pronoun contrast and six occupation names. It is a controlled diagnostic. "
        "Demographic and linguistic variation in actual use is wider than the fixture. " + review_status,
        "The BERT score concerns paired pronoun preference in one source subset. The occupation classifier uses a small supervised training set and English-focused embeddings, which limits generalization. The local results establish an observable response under the tested conditions.",
        "A subsequent team-led review can add independent authoring, a larger bilingual set, naturally sourced examples "
        "with appropriate permissions, and confidence intervals on paired metrics.",
    )

    r.section("8. Conclusion", chapter=True)
    r.paragraphs(
        "The completed local capstone retains the corpus analysis, embedding probe and BERT study from the earlier work. It adds occupation-level behavior tests, a reproducible imbalance experiment, mitigation comparisons, and a dashboard that exposes exact model outputs alongside their expected labels.",
        f"Projection changed the average gender flip rate from {percent(baseline['flip_rate']['mean'])} to "
        f"{percent(projected['flip_rate']['mean'])} and macro-F1 from {percent(baseline['macro_f1']['mean'])} to "
        f"{percent(projected['macro_f1']['mean'])}. These findings describe the current task, corpus and training setup.",
        "Language and location tests reveal additional prediction variation. The release check, result export and "
        "replay interface make it possible to inspect the cases underlying each aggregate result.",
        "The archived evidence is sufficient to demonstrate the evaluation process. Completing the approved roster, signature fields and any required institutional forms remains part of the university submission process.",
    )

    r.section("References", chapter=True)
    references = [
        ("Bolukbasi et al. (2016). Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings. NeurIPS.",
         "https://proceedings.neurips.cc/paper_files/paper/2016/hash/a486cd07e4ac3d270571622f4f316ec5-Abstract.html"),
        ("Mikolov et al. (2013). Efficient Estimation of Word Representations in Vector Space.",
         "https://arxiv.org/abs/1301.3781"),
        ("Caliskan, Bryson and Narayanan (2017). Semantics derived automatically from language corpora contain human-like biases. Science.",
         "https://doi.org/10.1126/science.aal4230"),
        ("Zhao et al. (2018). Gender Bias in Coreference Resolution: Evaluation and Debiasing Methods. NAACL.",
         "https://aclanthology.org/N18-2003/"),
        ("Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL.",
         "https://aclanthology.org/N19-1423/"),
        ("Wang and Russakovsky (2021). Directional Bias Amplification. ICML.",
         "https://proceedings.mlr.press/v139/wang21t.html"),
        ("Ribeiro et al. (2020). Beyond Accuracy: Behavioral Testing of NLP Models with CheckList. ACL.",
         "https://aclanthology.org/2020.acl-main.442/"),
        ("United Nations. Sustainable Development Goal 5: Gender Equality.", "https://sdgs.un.org/goals/goal5"),
    ]
    for index, (name, url) in enumerate(references, start=1):
        r.p(f'{index}. {escape(name)} <link href="{escape(url)}" color="#165B81">Source</link>')
    r.p("Course reference: Bennett University CSET400C Capstone Project Evaluation Framework, academic session 2026–27.")

    r.section("Appendix. Reproduction and viva checklist", chapter=True)
    r.table(("Operation", "Command or action"), [
        ("Install and open", "Install requirements.txt, then run python -m streamlit run app.py."),
        ("Generate the local run", "python main_pipeline.py local"),
        ("Reproduce BERT", "Install requirements-bert.txt, then run python main_pipeline.py bert."),
        ("Run regression tests", "python -m unittest -v test_audit"),
        ("Check a candidate", "python main_pipeline.py release-check projection"),
        ("Export technical figure", "python generate_sample_graph.py"),
    ], [155, 295], "Appendix table. Commands run from the project directory.")
    r.paragraphs(
        f"Dataset version {local['dataset_version']}. Local run {local['run_id']}. Primary seed {local['primary_seed']}. "
        f"BERT checkpoint revision {bert['revision'][:12]}. The saved JSON files under results contain the complete by-case evidence.",
        "During the viva, open a gender pair, show its labels and predicted occupations, then compare the gender flip and macro-F1 values across training conditions. Switch to the language and location tests. Close the demo by showing the BERT coverage and the exact files that persist the evidence.",
        "Before submission, complete the group ID and approved roster on the front pages, attach any required signatures and record each member’s actual technical contribution.",
    )
    r.build()
    print(output)


if __name__ == "__main__":
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("--output", type=Path, default=OUTPUT)
    arguments.add_argument("--fonts", type=Path, default=Path("C:/Windows/Fonts"))
    arguments.add_argument("--dashboard-image", type=Path)
    args = arguments.parse_args()
    generate(args.output, args.fonts, args.dashboard_image)
