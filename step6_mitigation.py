"""Post-training projection along the existing he/she embedding direction."""

import numpy as np

from config import FEMALE_WORDS, MALE_WORDS
from step3_word2vec_bias import compute_embedding_association_gap, train_or_load_word2vec


def project_gender_direction(model):
    vectors = model.wv
    direction = vectors["he"] - vectors["she"]
    norm = np.linalg.norm(direction)
    if not norm:
        raise ValueError("The he/she direction has zero length.")
    direction /= norm
    exempt = set(MALE_WORDS + FEMALE_WORDS) | {"himself", "herself"}
    indices = [index for word, index in vectors.key_to_index.items() if word not in exempt]
    original = vectors.vectors[indices]
    vectors.vectors[indices] = original - (original @ direction)[:, None] * direction
    vectors.norms = None
    return model


def hard_debias_word2vec():
    model = project_gender_direction(train_or_load_word2vec())
    return compute_embedding_association_gap(model)


if __name__ == "__main__":
    print(f"Projected Word2Vec association gap: {hard_debias_word2vec():.4f}")
