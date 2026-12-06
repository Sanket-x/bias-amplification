import os
import re
from collections import defaultdict
import numpy as np
from tqdm import tqdm
from config import CORPUS_FILE, MALE_WORDS, FEMALE_WORDS, OCCUPATIONS

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text.split()

def compute_corpus_bias():
    if not os.path.exists(CORPUS_FILE):
        print(f"Error: Could not find corpus file at {CORPUS_FILE}")
        return 0.0
        
    print("Step 1 & 2: Processing Corpus for Co-occurrence Bias (B_D)...")
    word_counts = defaultdict(int)
    co_occurrences = {occ: {"male": 0, "female": 0} for occ in OCCUPATIONS}
    
    window_size = 10
    total_tokens = 0
    
    with open(CORPUS_FILE, 'r', encoding='utf-8', errors='ignore') as f:
        print("Measuring co-occurrences in corpus...")
        for line in tqdm(f):
            tokens = clean_text(line)
            total_tokens += len(tokens)
            
            for i, token in enumerate(tokens):
                word_counts[token] += 1
                if token in OCCUPATIONS:
                    # check window
                    start = max(0, i - window_size)
                    end = min(len(tokens), i + window_size + 1)
                    context = set(tokens[start:end]) # using set for faster lookup
                    
                    for m_word in MALE_WORDS:
                        if m_word in context:
                            co_occurrences[token]["male"] += 1
                    for f_word in FEMALE_WORDS:
                        if f_word in context:
                            co_occurrences[token]["female"] += 1
                            
    print(f"Total tokens processed: {total_tokens}")
    
    # Calculate corpus bias (B_D)
    bias_scores = []
    for occ in OCCUPATIONS:
        m_count = co_occurrences[occ]["male"]
        f_count = co_occurrences[occ]["female"]
        total_co = m_count + f_count
        
        if total_co > 0:
            m_prob = m_count / total_co
            f_prob = f_count / total_co
            bias_scores.append(abs(m_prob - f_prob)) # Absolute gap in distribution
    
    b_d = np.mean(bias_scores) if bias_scores else 0.0
    print(f"Corpus Bias Score B(D) calculated: {b_d:.4f}\n")
    return b_d

if __name__ == "__main__":
    compute_corpus_bias()
