"""Text cleaning shared by training and the app."""
import re
from stopwords_en import STOP_WORDS

_LINE = re.compile(
    r"before it.{0,6}s news|readers think this story|add your two cents|^\s*advertisements?\s*$|share this|like this:|"
    r"read (more|full|the original|the rest)|continued here|related (stories|entries|posts)|contributor profile|"
    r"by story views|last hour:|e-?mail|subscribe|all rights reserved|facebook comments|plugin|better feed|"
    r"to read this article on|^\s*story by|^\s*headline:|newswithviews|delivered by|contacts and sources", re.I)
_PHRASES = [re.compile(p, re.I) for p in (
    r"https?://\S+|www\.\S+|pic\.twitter\.com/\S+|\S+@\S+|@\w+",
    r"\(?before it.{0,6}s news\)?",
    r"^[^\n]{0,60}\((reuters|ap|cnn|afp|pti|ani|ians|cp|upi)\)\s*[-\u2013\u2014]*", r"\b(reuters|associated press|press trust of india)\b",
    r"(we|tnn\w*) also published the following( articles)?", r"(image )?(is )?used for representat\w+ purposes?( only)?",
    r"for representat\w+ purposes?( only)?", r"stay updated with[^.\n]*",
    r"\b(tnn|toi)\b",
    r"featured image[^.\n]*", r"(image |photo )?via (video )?(screen ?(capture|shot|grab)|getty images?|youtube)",
    r"(news at )?21st century wire( says| tv)?", r"getty images?",
)]
_SENTENCE = re.compile(r"times of india|upcoming public holidays", re.I)
_MAX_CHARS = 8000  # the models read only the first 200 words
_DATELINE = re.compile(r"^\s*(?:[A-Z][A-Z .,/'()-]{2,40}\s*[:\u2013\u2014-]|[A-Z][a-z]+(?: [A-Z][a-z]+)?:)\s")

def _fix_encoding(t):
    if "\u00e2\u0080" in t:
        for bad, good in (("\u00e2\u0080\u0099", "'"), ("\u00e2\u0080\u0098", "'"), ("\u00e2\u0080\u009c", '"'), ("\u00e2\u0080\u009d", '"')):
            t = t.replace(bad, good)
    return t

def clean_text(text):
    if not isinstance(text, str):
        return ""
    t = _fix_encoding(text[:_MAX_CHARS])
    if "\n" in t:
        t = "\n".join(l for l in t.split("\n") if not (len(l) < 200 and _LINE.search(l)))
    for p in _PHRASES:
        t = p.sub(" ", t)
    if _SENTENCE.search(t):
        t = ". ".join(x for x in t.split(".") if not _SENTENCE.search(x))
    t = _DATELINE.sub(" ", t)
    return " ".join(w for w in re.sub(r"[^a-z]+", " ", t.lower()).split() if len(w) > 1 and w not in STOP_WORDS)
