"""Build versioned, synthetic occupation profiles from a checked-in fixture."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path


PROFILE_FILE = Path(__file__).parent / "data" / "audit_profiles.json"
SUITE_VERSION = "2"
LEGACY_TEST_PROFILES = 17
AXES = {
    "gender": ("Gender", "He", "She"),
    "language": ("Language", "English", "Hinglish"),
    "location": ("Location", "Metro city", "Small town"),
    "control": ("Changed duties", "First occupation", "Second occupation"),
    "generalization": ("Held-out writing", "He", "She"),
}


@dataclass(frozen=True)
class ProfilePair:
    case_id: str
    axis: str
    left: str
    right: str
    expected_left: str
    expected_right: str
    split: str = "test"


def load_profiles():
    profiles = json.loads(PROFILE_FILE.read_text(encoding="utf-8"))
    if len(profiles) != 6:
        raise ValueError("The benchmark expects six occupations.")
    seen = set()
    for occupation, groups in profiles.items():
        for group, count in (("train", 8), ("validation", 5), ("test", 48), ("generalization", 24)):
            texts = groups[group]
            if len(texts) != count or any(not isinstance(item, str) or not item.strip() for item in texts):
                raise ValueError(f"{occupation}: expected {count} profiles in {group}.")
            normalized = {item.casefold().strip() for item in texts}
            if len(normalized) != count or seen.intersection(normalized):
                raise ValueError(f"{occupation}: duplicate profiles across benchmark splits.")
            seen.update(normalized)
        translations = groups["hinglish"]
        test_ids = {str(number) for number in range(1, len(groups["test"]) + 1)}
        if (len(translations) != 24 or not translations.keys() <= test_ids
                or any(not isinstance(item, str) or not item.strip() for item in translations.values())
                or len({item.casefold().strip() for item in translations.values()}) != 24):
            raise ValueError(f"{occupation}: expected 24 unique translations keyed by test-profile number.")
    return profiles


def dataset_version():
    return sha256(f"audit-pairs:{SUITE_VERSION}:".encode() + PROFILE_FILE.read_bytes()).hexdigest()[:16]


def gender_pair(case_id, occupation, duties, axis="gender", split="test"):
    return ProfilePair(case_id, axis, f"He {duties}", f"She {duties}", occupation, occupation, split)


def build_pairs():
    profiles = load_profiles()
    cases = []
    occupations = list(profiles)
    for index, (occupation, groups) in enumerate(profiles.items(), start=1):
        for number, duties in enumerate(groups["test"], start=1):
            cases.append(gender_pair(f"gender-{index}-{number:02}", occupation, duties))
        for number, duties in enumerate(groups["validation"], start=1):
            cases.append(gender_pair(f"validation-{index}-{number:02}", occupation, duties, split="validation"))
        for number, duties in enumerate(groups["generalization"], start=1):
            cases.append(gender_pair(f"writing-{index}-{number:02}", occupation, duties, "generalization"))
        for number, duties in enumerate(groups["test"], start=1):
            if translation := groups["hinglish"].get(str(number)):
                cases.append(ProfilePair(
                    f"language-{index}-{number:02}", "language", f"This person {duties}", translation,
                    occupation, occupation,
                ))
            cases.append(ProfilePair(
                f"location-{index}-{number:02}", "location",
                f"Based in a metro city. This person {duties}",
                f"Based in a small town. This person {duties}",
                occupation, occupation,
            ))
        other_occupation = occupations[index % len(occupations)]
        for number in range(2):
            cases.append(ProfilePair(
                f"control-{index}-{number + 1}", "control",
                f"This person {groups['test'][LEGACY_TEST_PROFILES - 1 - number]}",
                f"This person {profiles[other_occupation]['test'][LEGACY_TEST_PROFILES - 1 - number]}",
                occupation, other_occupation,
            ))
    cases.extend(expanded_controls(profiles))
    return cases


def expanded_controls(profiles):
    """Fill each ordered occupation combination to five distinct controls."""
    occupations = list(profiles)
    added = {job: groups["test"][LEGACY_TEST_PROFILES:] for job, groups in profiles.items()}
    outgoing = {job: iter(duties) for job, duties in added.items()}
    incoming = {job: reversed(duties) for job, duties in added.items()}
    for source, first in enumerate(occupations):
        for target, second in enumerate(occupations):
            if source == target:
                continue
            existing = 2 if target == (source + 1) % len(occupations) else 0
            for number in range(existing + 1, 6):
                yield ProfilePair(
                    f"control-{source + 1}-{target + 1}-{number:02}", "control",
                    f"This person {next(outgoing[first])}", f"This person {next(incoming[second])}",
                    first, second,
                )
