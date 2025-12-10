import re
import unicodedata
from pathlib import Path
from typing import List

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer


# ===============================
# CONFIG
# ===============================
# Your transcript file: one sentence per line (UTF-8)
# Example: transcripts_3000.sents.txt
DATA_FILE = "transcripts_3000.txt"   # change name if needed

# Where to save outputs
TOKENS_OUT = "malayalam_tokens.txt"        # tokenized sentences
SENTS_OUT = "malayalam_clean_sents.txt"    # cleaned sentences
TFIDF_PKL = "tfidf_vectorizer_untrained.pkl"
COUNT_PKL = "count_vectorizer_untrained.pkl"


# ===============================
# 1) Basic normalization
# ===============================
def normalize_unicode(text: str) -> str:
    """Normalize to NFC and remove zero-width joiners."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u200c", "").replace("\u200d", "")
    return text


# ===============================
# 2) Cleaning
# ===============================
def clean_line(line: str) -> str:
    line = normalize_unicode(line)
    # collapse multiple spaces/tabs
    line = re.sub(r"[ \t]+", " ", line)
    # remove leading/trailing spaces
    return line.strip()


# ===============================
# 3) Tokenization (simple)
# ===============================
# Malayalam block: \u0D00-\u0D7F
WORD_RE = re.compile(r"[\u0D00-\u0D7F]+|[A-Za-z0-9]+|[^\s\w]", flags=re.UNICODE)

def word_tokenize_malayalam(sentence: str) -> List[str]:
    sentence = sentence.strip()
    if not sentence:
        return []
    return WORD_RE.findall(sentence)


# ===============================
# 4) Vectorizers (UNTRAINED)
# ===============================
# Token pattern that allows Malayalam + word chars
MAL_TOKEN_PATTERN = r"(?u)\b[\u0D00-\u0D7F\w]+\b"

tfidf_vectorizer = TfidfVectorizer(
    analyzer="word",
    token_pattern=MAL_TOKEN_PATTERN,
    ngram_range=(1, 2),
    max_df=0.95,
    min_df=1,
    max_features=20000,
)

count_vectorizer = CountVectorizer(
    analyzer="word",
    token_pattern=MAL_TOKEN_PATTERN,
    ngram_range=(1, 2),
    max_df=0.95,
    min_df=1,
    max_features=20000,
)

# IMPORTANT: we do NOT call .fit() or .fit_transform() anywhere!


# ===============================
# 5) Main pipeline (no training)
# ===============================
def main():
    path = Path(DATA_FILE)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path.resolve()}")

    # Read all lines
    with path.open("r", encoding="utf-8") as f:
        raw_lines = [ln.rstrip("\n") for ln in f]

    # Clean lines
    clean_sents = [clean_line(ln) for ln in raw_lines if clean_line(ln)]

    print(f"Loaded {len(clean_sents)} sentences from {DATA_FILE}")
    print("\nSample (first 10 sentences):")
    for s in clean_sents[:10]:
        print(" -", s)

    # Tokenize
    tokenized_lines = [word_tokenize_malayalam(s) for s in clean_sents]

    # Save cleaned sentences
    with open(SENTS_OUT, "w", encoding="utf-8") as f_out:
        for s in clean_sents:
            f_out.write(s + "\n")
    print(f"\nCleaned sentences saved to: {SENTS_OUT}")

    # Save tokens
    with open(TOKENS_OUT, "w", encoding="utf-8") as f_tok:
        for toks in tokenized_lines:
            f_tok.write(" ".join(toks) + "\n")
    print(f"Tokenized sentences saved to: {TOKENS_OUT}")

    # Save UNTRAINED vectorizer objects
    joblib.dump(tfidf_vectorizer, TFIDF_PKL)
    joblib.dump(count_vectorizer, COUNT_PKL)
    print(f"\nUntrained TF-IDF vectorizer saved as: {TFIDF_PKL}")
    print(f"Untrained CountVectorizer saved as: {COUNT_PKL}")

    print("\nNote: No training was done. To train later, you would do something like:")
    print("  corpus = [' '.join(t) for t in tokenized_lines]")
    print("  X = tfidf_vectorizer.fit_transform(corpus)   # <- this trains it (not done here).")


if __name__ == "__main__":
    main()
