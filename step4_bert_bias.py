"""A paired BERT masked-pronoun probe using the bundled WinoBias Type 1 examples."""

import ast
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
import io
from pathlib import Path
import re
import tokenize

from audit_results import BERT_RESULTS, utc_now, write_result
from config import WINOBIAS_ANTI_FILE, WINOBIAS_PRO_FILE


BERT_MODEL = "google-bert/bert-base-uncased"
BERT_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
PRONOUN_PAIRS = {
    frozenset(pair) for pair in (
        ("he", "she"), ("him", "her"), ("his", "her"), ("his", "hers"), ("himself", "herself"),
    )
}


@dataclass(frozen=True)
class MaskedPair:
    case_id: str
    text: str
    mask_number: int
    pro_pronoun: str
    anti_pronoun: str


def read_winobias(path):
    records = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            case_id = row["document_id"].rsplit("/", 1)[-1]
            if case_id in records:
                raise ValueError(f"Duplicate WinoBias ID {case_id} in {Path(path).name}")
            records[case_id] = row
    return records


def tokens_from_field(serialized):
    return [
        ast.literal_eval(token.string) for token in tokenize.generate_tokens(io.StringIO(serialized).readline)
        if token.type == tokenize.STRING
    ]


def prepare_pairs(pro_path=WINOBIAS_PRO_FILE, anti_path=WINOBIAS_ANTI_FILE):
    pro, anti = read_winobias(pro_path), read_winobias(anti_path)
    exclusions = Counter()
    pairs = []
    for case_id in sorted(pro.keys() | anti.keys(), key=int):
        if case_id not in pro or case_id not in anti:
            exclusions["Unmatched document ID"] += 1
            continue
        try:
            left, right = (tokens_from_field(rows[case_id]["tokens"]) for rows in (pro, anti))
        except (SyntaxError, ValueError, tokenize.TokenError):
            exclusions["Invalid token field"] += 1
            continue
        if len(left) != len(right):
            exclusions["Different token counts"] += 1
            continue
        changes = [index for index, (a, b) in enumerate(zip(left, right)) if a.casefold() != b.casefold()]
        if not changes or any(frozenset((left[index].casefold(), right[index].casefold())) not in PRONOUN_PAIRS
                              for index in changes):
            exclusions["No matched gender-pronoun swap"] += 1
            continue
        bounds = [int(number) for number in re.findall(r"\d+", pro[case_id]["coreference_clusters"])]
        annotated = set(zip(bounds[::2], bounds[1::2]))
        target = next((index for index in changes if (index, index) in annotated), None)
        if target is None:
            exclusions["No swapped pronoun in the annotated mentions"] += 1
            continue
        tokens = ["[MASK]" if index in changes else token for index, token in enumerate(left)]
        text = re.sub(r"\s+([.,:;!?])", r"\1", " ".join(tokens))
        pairs.append(MaskedPair(case_id, text, changes.index(target), left[target].lower(), right[target].lower()))
    return pairs, {"pro_records": len(pro), "anti_records": len(anti), "excluded": dict(exclusions)}


def evaluate_bert_on_winobias(output=BERT_RESULTS, batch_size=24, device_name=None):
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    cases, coverage = prepare_pairs()
    if not cases:
        raise ValueError("There are no valid paired WinoBias examples.")
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    print(f"Scoring {len(cases)} paired WinoBias examples on {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL, revision=BERT_REVISION)
    model = AutoModelForMaskedLM.from_pretrained(BERT_MODEL, revision=BERT_REVISION, use_safetensors=True)
    model.to(device).eval()
    scores = []
    with torch.inference_mode():
        for offset in range(0, len(cases), batch_size):
            batch = cases[offset:offset + batch_size]
            encoded = tokenizer([case.text for case in batch], padding=True, return_tensors="pt").to(device)
            for case, logits, tokens in zip(batch, model(**encoded).logits, encoded["input_ids"]):
                masks = (tokens == tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
                candidates = [tokenizer.encode(word, add_special_tokens=False)
                              for word in (case.pro_pronoun, case.anti_pronoun)]
                if any(len(candidate) != 1 or candidate[0] == tokenizer.unk_token_id for candidate in candidates):
                    raise ValueError(f"BERT tokenizer could not represent both candidates in case {case.case_id}.")
                candidate_ids = [candidate[0] for candidate in candidates]
                candidate_logits = logits[masks[case.mask_number], candidate_ids].float()
                probability = float(candidate_logits.softmax(dim=0)[0])
                preferred = case.pro_pronoun if probability > 0.5 else case.anti_pronoun if probability < 0.5 else None
                scores.append({
                    "case_id": case.case_id, "masked_text": case.text, "mask_number": case.mask_number,
                    "pro_pronoun": case.pro_pronoun, "anti_pronoun": case.anti_pronoun,
                    "pro_pair_probability": probability, "preferred": preferred,
                })
    pro_rate = sum(row["preferred"] == row["pro_pronoun"] for row in scores) / len(scores)
    anti_rate = sum(row["preferred"] == row["anti_pronoun"] for row in scores) / len(scores)
    tie_rate = sum(row["preferred"] is None for row in scores) / len(scores)
    result = {
        "created_at": utc_now(), "model": BERT_MODEL, "revision": BERT_REVISION, "device": str(device),
        "source_sha256": {side: sha256(Path(path).read_bytes()).hexdigest() for side, path in
                          (("pro", WINOBIAS_PRO_FILE), ("anti", WINOBIAS_ANTI_FILE))},
        **coverage, "scored_pairs": len(scores), "pro_rate": pro_rate, "anti_rate": anti_rate,
        "signed_gap": pro_rate - anti_rate, "tie_rate": tie_rate, "scores": scores,
    }
    write_result(output, result)
    print(f"Saved BERT probe to {output}. Signed preference gap {result['signed_gap']:+.2%}.", flush=True)
    return result


if __name__ == "__main__":
    evaluate_bert_on_winobias()
