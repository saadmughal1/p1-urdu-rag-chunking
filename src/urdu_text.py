"""Urdu text utilities: normalisation and sentence splitting."""
import re
import unicodedata

# Urdu full stop (U+06D4), Arabic question mark (U+061F), '!' and '?'.
# '.' only counts as a sentence end when followed by a space and not part of a number/abbreviation.
_SENT_END = re.compile(
    r"(?<=[۔؟!?])\s+"          # Urdu/Arabic sentence marks followed by whitespace
    r"|(?<=[^\d\s.]{2}\.)\s+(?=[^\da-z])"  # '.' after >=2 non-digit chars, next token not digit/lowercase latin
)
_WS = re.compile(r"\s+")
ANSWER_MARK = "••"


def normalise(text: str) -> str:
    """NFC-normalise, remove answer markers, collapse whitespace, fix space before Urdu full stop."""
    text = unicodedata.normalize("NFC", str(text)).replace(ANSWER_MARK, "")
    text = _WS.sub(" ", text).strip()
    text = re.sub(r"\s+([۔؟،؛])", r"\1", text)  # "کیا ۔" -> "کیا۔"
    return text


def split_sentences(text: str) -> list[str]:
    """Split one paragraph of Urdu text into sentences."""
    parts = [p.strip() for p in _SENT_END.split(text.strip())]
    out: list[str] = []
    for p in parts:
        if not p:
            continue
        # fragments like "]" or "[k]" (citation leftovers) are glued to the previous sentence
        if out and sum(ch.isalpha() for ch in p) < 3:
            out[-1] = f"{out[-1]} {p}"
        else:
            out.append(p)
    return out


def naive_split(text: str) -> list[str]:
    """Baseline splitter an English pipeline would use: split on '.', '?', '!' only (ignores '۔')."""
    parts = [p.strip() for p in re.split(r"(?<=[.?!])\s+", text.strip())]
    return [p for p in parts if p]
