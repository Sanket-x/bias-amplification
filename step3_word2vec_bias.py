import os
import numpy as np
from gensim.models import Word2Vec
from scipy.spatial.distance import cosine
from step1_2_corpus_bias import clean_text
from config import CORPUS_FILE, MODEL_SAVE_PATH, W2V_VECTOR_SIZE, W2V_WINDOW, W2V_MIN_COUNT, W2V_EPOCHS, MALE_WORDS, FEMALE_WORDS, OCCUPATIONS

class CorpusIterator:
    def __init__(self, filename):
        self.filename = filename
    def __iter__(self):
        with open(self.filename, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                tokens = clean_text(line)
                if tokens:
                    yield tokens

def train_or_load_word2vec():
    if os.path.exists(MODEL_SAVE_PATH):
        print("Step 3: Loading existing Word2Vec model...")
        return Word2Vec.load(MODEL_SAVE_PATH)
    
    print("Step 3: Training new Word2Vec model on corpus...")
    sentences = CorpusIterator(CORPUS_FILE)
    model = Word2Vec(
        sentences=sentences,
        vector_size=W2V_VECTOR_SIZE,
        window=W2V_WINDOW,
        min_count=W2V_MIN_COUNT,
        workers=4,
        epochs=W2V_EPOCHS
    )
    model.save(MODEL_SAVE_PATH)
    print("Word2Vec model trained and saved.")
    return model

def compute_embedding_association_gap(model):
    # Find active words in vocab
    def get_valid_words(word_list):
        return [w for w in word_list if w in model.wv]
        
    m_words = get_valid_words(MALE_WORDS)
    f_words = get_valid_words(FEMALE_WORDS)
    occs = get_valid_words(OCCUPATIONS)
    
    if not m_words or not f_words or not occs:
        raise ValueError("The vocabulary lacks the occupation or gender terms needed for this probe.")
        
    m_vecs = np.array([model.wv[w] for w in m_words])
    f_vecs = np.array([model.wv[w] for w in f_words])
    
    m_centroid = np.mean(m_vecs, axis=0)
    f_centroid = np.mean(f_vecs, axis=0)
    
    bias_scores = []
    
    for occ in occs:
        v_occ = model.wv[occ]
        # Cosine similarity is 1 - cosine distance
        sim_m = 1 - cosine(v_occ, m_centroid)
        sim_f = 1 - cosine(v_occ, f_centroid)
        bias_scores.append(abs(sim_m - sim_f)) # Absolute similarity difference
        
    b_e = np.mean(bias_scores) if bias_scores else 0.0
    return float(b_e)

def compute_embedding_bias():
    model = train_or_load_word2vec()
    return compute_embedding_association_gap(model)

if __name__ == "__main__":
    print(f"Word2Vec cosine-association gap: {compute_embedding_bias():.4f}")
