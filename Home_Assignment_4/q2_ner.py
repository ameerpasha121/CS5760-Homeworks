"""CS5760 Homework 4, Part II Q2: named entity recognition with spaCy."""
import spacy

def extract_entities(sentence):
    """Print entity text, label, and [start, end) character offsets."""
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError as exc:
        raise RuntimeError("Install model with: python -m spacy download en_core_web_sm") from exc
    doc = nlp(sentence)
    for entity in doc.ents:
        print(f"{entity.text!r}: {entity.label_}, start={entity.start_char}, end={entity.end_char}")
    return [(e.text, e.label_, e.start_char, e.end_char) for e in doc.ents]

if __name__ == "__main__":
    extract_entities(" LeBron James as the NBA player of the United States in Laker and won the NBA Final MVP in 2020.")
