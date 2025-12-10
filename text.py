import re
import unicodedata

import speech_recognition as sr


# ============================
# 1) TEXT CLEANING & TOKENIZING
# ============================

def normalize_unicode(text: str) -> str:
    """Normalize Malayalam text to NFC and remove zero-width joiners."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u200c", "").replace("\u200d", "")
    return text


def clean_line(line: str) -> str:
    line = normalize_unicode(line)
    line = re.sub(r"[ \t]+", " ", line)
    return line.strip()


# Malayalam block: \u0D00-\u0D7F
MAL_WORD_RE = re.compile(r"[\u0D00-\u0D7F]+|[A-Za-z0-9]+|[^\s\w]", flags=re.UNICODE)
ENG_WORD_RE = re.compile(r"[A-Za-z']+")


def word_tokenize_malayalam(sentence: str):
    sentence = sentence.strip()
    if not sentence:
        return []
    return MAL_WORD_RE.findall(sentence)


def word_tokenize_english(sentence: str):
    sentence = sentence.lower()
    return ENG_WORD_RE.findall(sentence)


def is_malayalam(text: str) -> bool:
    """Rough check: does the text contain any Malayalam characters?"""
    return any("\u0D00" <= ch <= "\u0D7F" for ch in text)


# ============================
# 2) SIMPLE SENTIMENT LEXICONS
# ============================

MAL_POSITIVE_WORDS = {
    "സന്തോഷം", "ശരി", "നല്ല", "ഉത്തമം", "സൂപ്പർ",
    "ഇഷ്ടം", "സുഖം", "മനോഹരം", "അത്ഭുതം", "ഭംഗി",
    "ഗംഭീരം", "ഹാപ്പി", "സന്തോഷകരം"
}

MAL_NEGATIVE_WORDS = {
    "ദുഃഖം", "വേദന", "വൈഷമ്യം", "കുറവ്", "ചീത്ത",
    "കഷ്ടം", "കോപം", "ഇഷ്ടമില്ല", "വെറുപ്പ്", "തെറ്റ്",
    "ഭയം", "അസന്തോഷം", "ക്ഷോഭം"
}

ENG_POSITIVE_WORDS = {
    "good", "nice", "happy", "great", "awesome", "love",
    "wonderful", "excellent", "amazing", "fantastic", "super"
}

ENG_NEGATIVE_WORDS = {
    "bad", "sad", "angry", "terrible", "hate", "awful",
    "worst", "horrible", "disgusting", "upset", "pain"
}


def simple_sentiment(tokens, pos_set, neg_set):
    """
    Rule-based sentiment:
      - count words in POSITIVE vs NEGATIVE sets
      - return label + counts
    """
    pos = sum(1 for t in tokens if t in pos_set)
    neg = sum(1 for t in tokens if t in neg_set)

    if pos > neg:
        label = "positive"
    elif neg > pos:
        label = "negative"
    else:
        label = "neutral"

    return label, pos, neg


def analyze_text(text: str):
    """Detect language (rough), tokenize and compute sentiment."""
    cleaned = clean_line(text)
    if not cleaned:
        print("No text given.")
        return

    if is_malayalam(cleaned):
        tokens = word_tokenize_malayalam(cleaned)
        label, pos_count, neg_count = simple_sentiment(
            tokens, MAL_POSITIVE_WORDS, MAL_NEGATIVE_WORDS
        )
        lang = "Malayalam"
    else:
        tokens = word_tokenize_english(cleaned)
        label, pos_count, neg_count = simple_sentiment(
            tokens, ENG_POSITIVE_WORDS, ENG_NEGATIVE_WORDS
        )
        lang = "English"

    print("\n--- Analysis ---")
    print(f"Detected language : {lang}")
    print(f"Cleaned text      : {cleaned}")
    print(f"Tokens            : {tokens}")
    print(f"Sentiment label   : {label}")
    print(f"Positive words    : {pos_count}")
    print(f"Negative words    : {neg_count}")
    print("-----------------\n")


# ============================
# 3) SPEECH → TEXT (MICROPHONE)
# ============================

def record_and_transcribe():
    """
    Record audio from microphone and transcribe using Google Speech.
    You can choose 'ml-IN' or 'en-IN' for language code.
    """
    r = sr.Recognizer()

    # Choose language
    print("Choose language for speech recognition:")
    print("  1. Malayalam (ml-IN)")
    print("  2. English   (en-IN)")
    choice = input("Enter 1 or 2 (default 1): ").strip()
    if choice == "2":
        language = "en-IN"
    else:
        language = "ml-IN"

    try:
        with sr.Microphone() as source:
            print("\nSpeak now... (recording for ~5 seconds)")
            r.adjust_for_ambient_noise(source, duration=0.5)
            audio_data = r.listen(source, phrase_time_limit=5)

        print("Processing...")
        text = r.recognize_google(audio_data, language=language)
        print("\nRecognized text:")
        print(text)
        analyze_text(text)

    except sr.UnknownValueError:
        print("Sorry, could not understand the audio.")
    except sr.RequestError as e:
        print(f"API error while contacting Google: {e}")
    except Exception as e:
        print(f"Microphone/recording error: {e}")


# ============================
# 4) MAIN MENU
# ============================

def main():
    while True:
        print("=== Sentiment Demo ===")
        print("1. Record audio now (real time) and get sentiment")
        print("2. Type/paste text (Malayalam or English) and get sentiment")
        print("3. Exit")
        choice = input("Enter your choice (1/2/3): ").strip()

        if choice == "1":
            record_and_transcribe()
        elif choice == "2":
            user_text = input("\nEnter your text: ")
            analyze_text(user_text)
        elif choice == "3":
            print("Bye 👋")
            break
        else:
            print("Invalid choice. Please enter 1, 2, or 3.\n")


if __name__ == "__main__":
    main()
