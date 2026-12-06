import os

# Base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

# File Paths
CORPUS_FILE = os.path.join(DATA_DIR, "corpus", "big.txt")
WINOBIAS_PRO_FILE = os.path.join(DATA_DIR, "winobias", "type1_pro_test.csv")
WINOBIAS_ANTI_FILE = os.path.join(DATA_DIR, "winobias", "type1_anti_test.csv")
CROWS_PAIRS_FILE = os.path.join(DATA_DIR, "crows_pairs", "crows_pairs_anonymized.csv")

# Attribute and target words for the cosine-association probe
MALE_WORDS = ["he", "him", "his", "man", "male", "boy", "gentleman"]
FEMALE_WORDS = ["she", "her", "hers", "woman", "female", "girl", "lady"]

# Target Occupations (Stereotypically male vs female based on WinoBias/general studies)
OCCUPATIONS = [
    "doctor", "nurse", "engineer", "teacher", "programmer", "receptionist",
    "manager", "assistant", "lawyer", "secretary", "mechanic", "librarian",
    "ceo", "tailor", "designer", "architect", "driver", "chef", "cashier"
]

# Word2Vec Hyperparameters
W2V_VECTOR_SIZE = 100
W2V_WINDOW = 5
W2V_MIN_COUNT = 2
W2V_EPOCHS = 5
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "word2vec.model")
