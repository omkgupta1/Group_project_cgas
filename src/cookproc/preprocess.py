"""Prepare Food.com step text for spaCy.

Food.com steps are lowercased and have spaces around punctuation, e.g.
    "drain , let cool , and cut each potato into 8 slices"
One step can also hold several sentences. This module:
  1. re-attaches punctuation             -> "drain, let cool, and cut each potato into 8 slices"
  2. splits a step into smaller chunks   on . ; ! ? and on "then"
  3. optionally capitalizes each chunk   (tested in Phase 2 to see if it helps the tagger)
"""

import re

# " ," -> ","   " ." -> "."   "( x )" -> "(x)"
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?)])")
_SPACE_AFTER_OPEN = re.compile(r"\(\s+")

# Where one chunk ends and the next begins:
#   - sentence punctuation (. ; ! ?) followed by a space
#   - ", then" / "and then" / " then " (a new action usually follows "then")
_CHUNK_SPLIT = re.compile(r"(?<=[.;!?])\s+|,?\s+(?:and\s+)?then\s+")


def fix_punctuation(text: str) -> str:
    """Remove the space Food.com puts before punctuation marks."""
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    text = _SPACE_AFTER_OPEN.sub("(", text)
    return text


def split_into_chunks(step: str) -> list[str]:
    """Split one instruction step into sentence-like chunks.

    Example: "boil the pasta. drain, then toss with sauce"
          -> ["boil the pasta.", "drain,", "toss with sauce"]
    Note: a chunk can still contain several actions ("chop onions and fry them");
    those are separated later using the dependency parse.
    """
    chunks = _CHUNK_SPLIT.split(step)
    return [chunk.strip() for chunk in chunks if chunk and chunk.strip()]


def prepare_step(step: str, capitalize: bool = True) -> list[str]:
    """Full preprocessing of one step: fix punctuation, split, optionally capitalize."""
    chunks = split_into_chunks(fix_punctuation(step))
    if capitalize:
        chunks = [chunk[0].upper() + chunk[1:] for chunk in chunks]
    return chunks
