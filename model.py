import re
import unicodedata
from typing import List
from pathlib import Path
import joblib

# Save vectorizer

from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer = TfidfVectorizer
joblib.dump(vectorizer,"vectorizer.pkl")
print("Vectorizer saved as vectorizer.pkl")


# Save model

from sklearn.feature_extraction.text import TfidfVectorizer
model = TfidfVectorizer
joblib.dump(model,"model.pkl")
print("Model saved as model.pkl")


# If you want to load .docx files: pip install python-docx
try:
    from docx import Document
    _HAS_DOCX = True
except Exception:
    _HAS_DOCX = False

# -------------------------
# 1) Load file functions
# -------------------------
def load_txt(path: str) -> str:
    """Load a plain text file (UTF-8)."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def load_docx_text(path: str) -> str:
    """Load paragraphs from a .docx file and return as single text (if python-docx installed)."""
    if not _HAS_DOCX:
        raise RuntimeError("python-docx not installed. Install with: pip install python-docx")
    doc = Document(path)
    paragraphs = [p.text for p in doc.paragraphs if p.text and p.text.strip()]
    return "\n".join(paragraphs)


# -------------------------
# 2) Malayalam-specific normalizer
# -------------------------
def normalize_unicode(text: str) -> str:
    """Unicode NFC normalization and strip zero-width joiners if present."""
    text = unicodedata.normalize("NFC", text)
    # optionally remove zero-width joiner/non-joiner
    text = text.replace("\u200c", "").replace("\u200d", "")
    return text


# -------------------------
# 3) Cleaning functions
# -------------------------
# Keep Malayalam letters (\u0D00-\u0D7F), ASCII digits, and common punctuation.
_MAL_PUNCT = ".,!?;:—–-…\"'”“’’·•()[]{}ഽ।؟"  # add any script-specific punctuation if needed

def clean_text(text: str, lower: bool = False) -> str:
    text = normalize_unicode(text)
    # collapse multiple newlines to a single newline
    text = re.sub(r"\n+", "\n", text)
    # collapse multiple spaces/tabs into a single space
    text = re.sub(r"[ \t]+", " ", text)
    if lower:
        # Malayalam has no case, but ASCII parts will be lowercased
        text = text.lower()
    text = text.strip()
    return text


# -----------------------------------------
# 4) Sentence splitting (simple rule-based)
# -----------------------------------------
# We include Malayalam block as sentences may end with newline or sentence-final punctuation.
SENT_END_RE = re.compile(r"([\.!\?।؟\n]+)")  # keep newlines as sentence boundaries

def sent_tokenize_malayalam(text: str) -> List[str]:
    """
    Simple rule-based sentence splitter for Malayalam:
    - splits on ., !, ?, danda (।), Arabic question mark (؟), and newlines
    - returns trimmed sentences (keeps the delimiting punctuation attached)
    """
    parts = SENT_END_RE.split(text)
    sents = []
    # combine chunk + delimiter
    for i in range(0, len(parts), 2):
        seg = parts[i].strip()
        delim = parts[i+1] if i+1 < len(parts) else ""
        if seg:
            sent = (seg + delim).strip()
            if sent:
                sents.append(sent)
    if not sents and text.strip():
        sents = [text.strip()]
    return sents


# -----------------------------------------
# 5) Word (token) tokenizer (simple)
# -----------------------------------------
# Token pattern: keep Malayalam characters and ASCII words/numbers as continuous tokens.
# Malayalam Unicode block: \u0D00 - \u0D7F
WORD_RE = re.compile(rf"[\u0D00-\u0D7F]+|[A-Za-z0-9]+|[^\s\w]", flags=re.UNICODE)

def word_tokenize_malayalam(sentence: str) -> List[str]:
    """
    Basic tokenization using a regex which:
    - extracts Malayalam character sequences as tokens
    - extracts ASCII words/numbers
    - keeps punctuation as separate tokens
    Note: this is a lightweight tokenizer — for morphological splitting use IndicNLP / stanza / etc.
    """
    sentence = sentence.strip()
    tokens = WORD_RE.findall(sentence)
    return tokens


# -------------------------------------------------
# 6) Preprocessing pipeline (load -> clean -> sents)
# -------------------------------------------------
def preprocess_text_file_to_sentences(path: str, is_docx: bool = False) -> List[str]:
    if is_docx:
        raw = load_docx_text(path)
    else:
        raw = load_txt(path)
    cleaned = clean_text(raw, lower=False)
    sents = sent_tokenize_malayalam(cleaned)
    # optional filtering: remove extremely short lines/blank
    sents = [s for s in sents if len(s.strip()) > 0]
    return sents


# -----------------------------------
# 7 Feature extractor setup (un-trained)
# -----------------------------------
# We create scikit-learn-style vectorizers but DO NOT call fit/fit_transform here.
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# token_pattern tailored to include Malayalam block; scikit-learn's token_pattern is applied to Unicode text strings.
mal_token_pattern = r"(?u)\b[\u0D00-\u0D7F\w]+\b"

tfidf_vectorizer = TfidfVectorizer(
    analyzer="word",
    token_pattern=mal_token_pattern,
    ngram_range=(1, 2),
    max_df=0.95,
    min_df=1,
    max_features=20000,
)

count_vectorizer = CountVectorizer(
    analyzer="word",
    token_pattern=mal_token_pattern,
    ngram_range=(1, 2),
    max_df=0.95,
    min_df=1,
    max_features=20000,
)

# Example usage (when ready):
# corpus = [" ".join(word_tokenize_malayalam(s)) for s in sentences]
# X_tfidf = tfidf_vectorizer.fit_transform(corpus)  # <-- THIS FITS the vectorizer (commented by design)


# ------------------------------------------------
# 8) Pretrained embedding extractor (commented)
# ------------------------------------------------
# If you want to compute sentence embeddings with sentence-transformers, uncomment/install below.
"""
# pip install -U sentence-transformers
from sentence_transformers import SentenceTransformer
model_name = "paraphrase-multilingual-MiniLM-L12-v2"
embedder = SentenceTransformer(model_name)
# embeddings = embedder.encode(sentences, show_progress_bar=True)
"""

# Alternative: HuggingFace transformers mean-pooling example (commented)
"""
from transformers import AutoTokenizer, AutoModel
import torch

model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

# encoded_input = tokenizer(sentences, padding=True, truncation=True, return_tensors='pt')
# with torch.no_grad():
#     model_output = model(**encoded_input)
# sentence_embeddings = mean_pooling(model_output, encoded_input['attention_mask'])
"""


# ------------------------------------------
# 9) Example "main" showing usage (no fit)
# ------------------------------------------
def main_example(txt_path: str, is_docx: bool = False):
    sentences = preprocess_text_file_to_sentences(txt_path, is_docx=is_docx)
    print(f"Loaded {len(sentences)} sentences. Sample (first 10):")
    for s in sentences[:10]:
        print(" -", s)

    tokenized = [word_tokenize_malayalam(s) for s in sentences]
    # write tokens out for inspection
    out_token_file = Path(txt_path).with_suffix(".tokens.txt")
    with open(out_token_file, "w", encoding="utf-8") as f:
        for toks in tokenized:
            f.write(" ".join(toks) + "\n")
    print(f"Tokenized output written to: {out_token_file}")

    # Save preprocessed sentences for later
    out_sent_file = Path(txt_path).with_suffix(".sents.txt")
    with open(out_sent_file, "w", encoding="utf-8") as f:
        for s in sentences:
            f.write(s + "\n")
    print(f"Preprocessed sentences saved to: {out_sent_file}")

    # Example (commented) showing vectorizer usage:
    # corpus = [" ".join(toks) for toks in tokenized]
    # X = tfidf_vectorizer.fit_transform(corpus)  # <-- fit_transform commented on purpose


if __name__ == "__main__":
    # Adjust path to your uploaded file
    # Example path to uploaded dataset:
    TXT_PATH ="transcripts_3000.txt"
    main_example(TXT_PATH, is_docx=False)