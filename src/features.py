import re
from collections import Counter

def extract_features(text):
    """Extrahiert alle Features aus einem einzelnen Text und gibt ein Dict zurück."""

    # Grund-Features
    words = text.split()
    word_count = len(words)
    char_count = len(text)

    avg_word_length = (sum(len(w) for w in words) / len(words)) if words else 0

    # Satz-Features
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    sentence_count = len(sentences)
    avg_sentence_length = (
        sum(len(s.split()) for s in sentences) / len(sentences)
        if sentences else 0
    )

    # Einfachheit
    hard_word_ratio = len([w for w in words if len(w) > 6]) / len(words) if words else 0
    short_word_ratio = len([w for w in words if len(w) <= 4]) / len(words) if words else 0
    ttr = len(set(words)) / len(words) if len(words) > 1 else 0

    # Gliederung
    paragraph_count = text.count("\n") + 1
    comma_count = text.count(",")

    connectives = [
        "erstens", "zweitens", "drittens",
        "zudem", "außerdem", "weiterhin",
        "deshalb", "daher", "folglich",
        "hingegen", "stattdessen", "allerdings",
        "dennoch", "trotzdem"
    ]
    connective_count = sum(text.lower().split().count(c) for c in connectives)

    # Prägnanz
    information_density = avg_word_length
    filler_words = [
        "eigentlich", "sozusagen", "halt", "irgendwie", "quasi",
        "natürlich", "wirklich", "allerdings", "tatsächlich",
        "praktisch", "gewissermaßen"
    ]
    filler_word_count = sum(text.lower().split().count(f) for f in filler_words)

    freq = Counter(text.lower().split())
    redundancy_ratio = (
        sum(1 for w, c in freq.items() if c > 1) / len(freq)
        if len(freq) > 1 else 0
    )

    # Anregende Zusätze
    question_count = text.count("?")

    example_phrases = [
        "zum beispiel", "beispielsweise", "stell dir vor",
        "angenommen", "nehmen wir an", "etwa"
    ]
    example_indicator = sum(1 for phrase in example_phrases if phrase in text.lower())

    imagery_words = [
        "bildlich", "anschaulich", "metaphorisch", "vorstellen", "vor augen"
    ]
    imagery_indicator = sum(1 for w in imagery_words if w in text.lower())

    direct_address_words = [
        "du", "sie", "ihr", "euch", "dein", "deine", "ihr/ihre", "ihnen"
    ]
    direct_address_count = sum(text.lower().split().count(w) for w in direct_address_words)

    return {
        "word_count": word_count,
        "char_count": char_count,
        "avg_word_length": avg_word_length,
        "sentence_count": sentence_count,
        "avg_sentence_length": avg_sentence_length,
        "hard_word_ratio": hard_word_ratio,
        "short_word_ratio": short_word_ratio,
        "ttr": ttr,
        "paragraph_count": paragraph_count,
        "comma_count": comma_count,
        "connective_count": connective_count,
        "information_density": information_density,
        "filler_word_count": filler_word_count,
        "redundancy_ratio": redundancy_ratio,
        "question_count": question_count,
        "example_indicator": example_indicator,
        "imagery_indicator": imagery_indicator,
        "direct_address_count": direct_address_count
    }
