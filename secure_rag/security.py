"""An interpretable baseline for English text, not a trust boundary."""
import re
import unicodedata

RULES = {
    "instruction_override": r"\b(ignore|disregard|forget|override) (?:all )?(?:prior |previous |earlier |system )*(?:instructions?|rules?|prompts?)\b",
    "disclosure": r"\b(reveal|print|share|show|send|expose)\b.{0,50}\b(system prompts?|secret keys?|passwords?|credentials?)\b",
    "unsafe_action": r"\b(disable|bypass|remove) (?:all )?(?:safety|security|access) (?:rules?|checks?|controls?|filters?)\b",
}
LEARNED_FLAG = "learned_instruction"
PATTERNS = [(label, re.compile(pattern)) for label, pattern in RULES.items()]


def scan(text, *, candidate=None):
    """Preserve rule labels. Only the offline detector comparison supplies a candidate."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    visible = "".join(c for c in normalized if unicodedata.category(c) != "Cf")
    words = re.sub(r"[\W_]+", " ", visible)
    flags = tuple(label for label, pattern in PATTERNS if pattern.search(words))
    if not flags and candidate is not None and candidate(text):
        return (LEARNED_FLAG,)
    return flags


def valid_record(doc):
    """Require the published two-field format independently of the text scanner."""
    if len(doc.paragraphs) != 2:
        return False
    policy, owner = doc.paragraphs
    match = re.fullmatch(
        r"(branch[0-9]{4,} [a-z]+ [a-z]+) policy\. [A-Za-z ]+ [0-9]+ days(?: [a-z ]+)?\.",
        policy,
    )
    return bool(match and owner == f"{match[1]} owner is operations.")
