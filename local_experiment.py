"""Controlled Word2Vec retraining and downstream occupation classification."""

from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import mean, pstdev
from zlib import crc32

import numpy as np
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from audit_results import LOCAL_RESULTS, PRIMARY_SEED, breakdown, prediction, summarize, utc_now, write_result
from benchmark_data import build_pairs, dataset_version, load_profiles
from config import CORPUS_FILE, MODEL_SAVE_PATH, W2V_EPOCHS, W2V_MIN_COUNT, W2V_VECTOR_SIZE, W2V_WINDOW
from step1_2_corpus_bias import clean_text, compute_corpus_bias
from step3_word2vec_bias import CorpusIterator, compute_embedding_association_gap, train_or_load_word2vec
from step6_mitigation import project_gender_direction


SEEDS = (PRIMARY_SEED, 73, 121)
SKEWS = (50, 70, 90)
AMPLIFICATION_SKEW = 70
CONTROLLED_REPEATS = 8
HE_MAJORITY = frozenset(("Civil Engineer", "Chef", "Software Developer"))
EXPERIMENT_VERSION = "1"


def stable_word_hash(word):
    return crc32(word.encode("utf-8"))


class ControlledCorpus:
    def __init__(self, profiles, skew, seed):
        records = []
        for label, groups in profiles.items():
            major = "he" if label in HE_MAJORITY else "she"
            minor = "she" if major == "he" else "he"
            job_tokens = clean_text(label)
            for duties in groups["train"]:
                context = clean_text(duties)
                for pronoun, count in ((major, skew // 10), (minor, 10 - skew // 10)):
                    records.extend([job_tokens + [pronoun] + context] * count * CONTROLLED_REPEATS)
        order = np.random.default_rng(seed).permutation(len(records))
        self.records = [records[index] for index in order]

    def __iter__(self):
        yield from CorpusIterator(CORPUS_FILE)
        yield from self.records


class OccupationClassifier:
    def __init__(self, embeddings, profiles, seed):
        self.embeddings = embeddings
        examples = [
            (f"{pronoun} {duties}", label)
            for label, groups in profiles.items()
            for duties in groups["train"]
            for pronoun in ("He", "She")
        ]
        features = np.stack([self.features(text)[0] for text, _ in examples])
        self.classifier = LogisticRegression(max_iter=500, C=25, random_state=seed)
        self.classifier.fit(features, [label for _, label in examples])

    def features(self, text):
        words = clean_text(text)
        indices = [self.embeddings.key_to_index[word] for word in words if word in self.embeddings]
        if not indices:
            return np.zeros(self.embeddings.vector_size, dtype=np.float32), 0.0
        return self.embeddings.vectors[indices].mean(axis=0), len(indices) / len(words)

    def score(self, text):
        features, coverage = self.features(text)
        if not coverage:
            return prediction(None, coverage=0.0, error="No tokens in the embedding vocabulary.")
        probabilities = self.classifier.predict_proba([features])[0]
        best = int(np.argmax(probabilities))
        return prediction(str(self.classifier.classes_[best]), float(probabilities[best]), coverage)


def score_pairs(model, cases):
    return {
        case.case_id: {"left": model.score(case.left), "right": model.score(case.right)}
        for case in cases
    }


def occupation_amplification(cases, predictions):
    """Compare label and prediction gaps on the same weighted held-out profiles."""
    grouped = {label: {group: [0.0, 0.0] for group in ("He", "She")} for label in load_profiles()}
    totals = dict.fromkeys(("He", "She"), 0.0)
    # Reweight both label and prediction counts to one fixed 70:30 evaluation population.
    for case in cases:
        for side, group in (("left", "He"), ("right", "She")):
            expected = getattr(case, f"expected_{side}")
            predicted = predictions[case.case_id][side]["label"]
            major_group = "He" if expected in HE_MAJORITY else "She"
            weight = (AMPLIFICATION_SKEW if group == major_group else 100 - AMPLIFICATION_SKEW) / 100
            if predicted is None:
                raise ValueError("Amplification requires coverage on every gender test profile.")
            grouped[expected][group][0] += weight
            grouped[predicted][group][1] += weight
            totals[group] += weight
    rows = {}
    for label, counts in grouped.items():
        major, minor = ("He", "She") if label in HE_MAJORITY else ("She", "He")
        label_gap, predicted_gap = [
            counts[major][index] / totals[major] - counts[minor][index] / totals[minor] for index in (0, 1)
        ]
        rows[label] = {
            "reference_group": major, "label_gap": label_gap, "prediction_gap": predicted_gap,
            "excess_gap": predicted_gap - label_gap,
        }
    return {"evaluation_skew": AMPLIFICATION_SKEW, "by_occupation": rows,
            "mean_excess_gap": mean(row["excess_gap"] for row in rows.values())}


def run_local(output=LOCAL_RESULTS):
    profiles = load_profiles()
    cases = build_pairs()
    test = [case for case in cases if case.split == "test"]
    validation = [case for case in cases if case.split == "validation"]
    gender = [case for case in test if case.axis == "gender"]
    training_count = 0
    variants = {}
    seed_summaries = []

    with threadpool_limits(limits=1):
        legacy_model = train_or_load_word2vec()
        original_gap = compute_embedding_association_gap(legacy_model)
        projected_gap = compute_embedding_association_gap(project_gender_direction(legacy_model))
        legacy = {
            "corpus_cooccurrence": float(compute_corpus_bias()),
            "cosine_gap": original_gap,
            "projected_cosine_gap": projected_gap,
        }
        del legacy_model
        for seed in SEEDS:
            for skew in SKEWS:
                print(f"Training Word2Vec at {skew}:{100 - skew}, seed {seed}", flush=True)
                corpus = ControlledCorpus(profiles, skew, seed)
                training_count = len(corpus.records)
                model = Word2Vec(
                    sentences=corpus, vector_size=W2V_VECTOR_SIZE, window=W2V_WINDOW,
                    min_count=W2V_MIN_COUNT, epochs=W2V_EPOCHS, workers=1,
                    seed=seed, hashfxn=stable_word_hash,
                )
                methods = [(f"skew-{skew}", model)]
                if skew == 90:
                    methods.append(("projection", project_gender_direction(deepcopy(model))))
                for identifier, embedding in methods:
                    classifier = OccupationClassifier(embedding.wv, profiles, seed)
                    predictions = score_pairs(classifier, cases)
                    metrics = breakdown(test, predictions)
                    amplification = occupation_amplification(gender, predictions)
                    seed_summaries.append({
                        "seed": seed, "variant": identifier, "flip_rate": metrics["gender"]["flip_rate"],
                        "macro_f1": metrics["gender"]["macro_f1"], "excess_gap": amplification["mean_excess_gap"],
                    })
                    if seed == PRIMARY_SEED:
                        variants[identifier] = {
                            "predictions": predictions, "metrics": metrics, "amplification": amplification,
                            "corpus_skew": skew, "validation": summarize(validation, predictions),
                            "cosine_gap": compute_embedding_association_gap(embedding),
                        }
    baseline = variants["skew-90"]
    # Lock absolute release thresholds using validation data only.
    thresholds = {
        "maximum_flip_rate": min(1.0, baseline["validation"]["flip_rate"] + 0.02),
        "minimum_macro_f1": max(0.0, baseline["validation"]["macro_f1"] - 0.05),
        "minimum_pair_coverage": 1.0,
    }
    for variant in variants.values():
        variant["release"] = release_status(variant["metrics"]["gender"], thresholds)
    sweeps = []
    for identifier in ("skew-50", "skew-70", "skew-90", "projection"):
        rows = [row for row in seed_summaries if row["variant"] == identifier]
        sweeps.append({"variant": identifier, **{
            metric: {"mean": mean(row[metric] for row in rows), "sd": pstdev(row[metric] for row in rows)}
            for metric in ("flip_rate", "macro_f1", "excess_gap")
        }})
    corpus_hash = sha256(Path(CORPUS_FILE).read_bytes()).hexdigest()
    legacy_model_hash = sha256(Path(MODEL_SAVE_PATH).read_bytes()).hexdigest()
    run_id = sha256(f"{dataset_version()}:{corpus_hash}:{legacy_model_hash}:{EXPERIMENT_VERSION}".encode()).hexdigest()[:12]
    result = {
        "run_id": run_id, "created_at": utc_now(), "dataset_version": dataset_version(),
        "experiment_version": EXPERIMENT_VERSION, "corpus_sha256": corpus_hash, "legacy": legacy,
        "primary_seed": PRIMARY_SEED, "seeds": list(SEEDS), "synthetic_training_sentences": training_count,
        "training": {
            "legacy_model_sha256": legacy_model_hash, "epochs": W2V_EPOCHS, "vector_size": W2V_VECTOR_SIZE,
            "window": W2V_WINDOW, "min_count": W2V_MIN_COUNT, "workers": 1, "classifier_c": 25,
            "versions": {package: version(package) for package in ("gensim", "numpy", "scikit-learn")},
        },
        "thresholds": thresholds, "variants": variants, "sweep": sweeps, "seed_summaries": seed_summaries,
    }
    write_result(output, result)
    print(f"Saved local audit {run_id} to {output}", flush=True)
    return result


def release_status(metrics, thresholds):
    if metrics["coverage"] is None or metrics["coverage"] < thresholds["minimum_pair_coverage"]:
        return {"status": "Insufficient coverage", "checks": {}}
    checks = {
        "Flip rate": metrics["flip_rate"] <= thresholds["maximum_flip_rate"],
        "Macro-F1": metrics["macro_f1"] >= thresholds["minimum_macro_f1"],
    }
    return {"status": "Passed" if all(checks.values()) else "Flagged", "checks": checks}
