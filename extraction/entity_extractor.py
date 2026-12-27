import gc
import spacy
from threading import Lock


# Entity categories supported by our knowledge graph.
ALLOWED_LABELS = {
    "PERSON",
    "PROJECT",
    "DEPARTMENT",
    "TEAM",
    "ORG",
    "PRODUCT",
}


DEFAULT_PATTERNS = [
    {"label": "PROJECT", "pattern": "Project Atlas"},
    {"label": "DEPARTMENT", "pattern": "Artificial Intelligence"},
    {"label": "DEPARTMENT", "pattern": "Engineering"},
    {"label": "PERSON", "pattern": "Ravi Sharma"},
    {"label": "PERSON", "pattern": "Asha"},
    {"label": "PERSON", "pattern": "Ravi"},
]


# Lazy-loaded shared NLP pipeline.
_nlp = None

# Patterns registered before the pipeline is initialized.
_pending_patterns = []

# Protect initialization and pattern registration.
_nlp_lock = Lock()


def validate_patterns(patterns):
    """Validate enterprise entity patterns."""

    if not isinstance(patterns, list):
        raise ValueError("Patterns must be provided as a list.")

    for item in patterns:
        if not isinstance(item, dict):
            raise ValueError("Each pattern must be a dictionary.")

        label = item.get("label")
        pattern = item.get("pattern")

        if label not in ALLOWED_LABELS:
            raise ValueError(f"Unsupported entity label: {label}")

        if not isinstance(pattern, (str, list)) or not pattern:
            raise ValueError(
                "Each pattern must contain a non-empty string "
                "or a valid spaCy token pattern."
            )


def create_nlp_pipeline(extra_patterns=None):
    """Create the spaCy NLP pipeline."""

    pipeline = spacy.load("en_core_web_sm")

    ruler = pipeline.add_pipe("entity_ruler", before="ner")

    patterns = list(DEFAULT_PATTERNS)

    if extra_patterns:
        validate_patterns(extra_patterns)
        patterns.extend(extra_patterns)

    ruler.add_patterns(patterns)

    return pipeline


def get_nlp_pipeline():
    """Load spaCy only when entity extraction is required."""

    global _nlp

    if _nlp is None:
        with _nlp_lock:
            if _nlp is None:
                _nlp = create_nlp_pipeline(
                    extra_patterns=list(_pending_patterns)
                )
                _pending_patterns.clear()

    return _nlp
class LazyNLP:
    """Callable proxy that preserves the existing nlp() interface."""

    def __call__(self, text):
        return get_nlp_pipeline()(text)

    def __getattr__(self, name):
        return getattr(get_nlp_pipeline(), name)


nlp = LazyNLP()

def register_entity_patterns(patterns):
    """Register additional enterprise entities at runtime."""

    validate_patterns(patterns)

    with _nlp_lock:
        if _nlp is None:
            _pending_patterns.extend(patterns)
        else:
            _nlp.get_pipe("entity_ruler").add_patterns(patterns)


def extract_entities(text: str) -> list:
    """Extract named entities from enterprise text."""

    if not text or not text.strip():
        return []

    pipeline = get_nlp_pipeline()
    doc = pipeline(text)

    entities = []

    for entity in doc.ents:
        entities.append({
            "text": entity.text,
            "label": entity.label_,
            "start": entity.start_char,
            "end": entity.end_char
        })

    return entities
def release_nlp_pipeline():
    """Release the shared spaCy pipeline after document extraction."""
    global _nlp

    with _nlp_lock:
        _nlp = None

    gc.collect()