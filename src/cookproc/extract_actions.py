"""Deliverable 1: extract cooking actions from recipe instructions.

    "Chop the onions and fry them in oil. Add tomatoes and simmer for 10 minutes."
        -> CHOP -> FRY -> ADD -> SIMMER

Three methods are implemented so they can be compared on the gold set:

  first_word   Baseline, no NLP. Split each step into chunks, take the FIRST word of each chunk,
               and look it up in the lexicon.
  spacy_dep    Pure spaCy. Every token that spaCy tags as a VERB, whose lemma is in the lexicon,
               and that is an imperative main verb (ROOT or coordinated `conj`, base form, no subject).
  spacy_rules  spaCy + rules (the final method):
                 1. ignore list      "reduce heat", "brown sugar" -> never an action
                 2. fixed phrases    "deep fry" -> DEEP_FRY, "stir-fry" -> STIR_FRY
                 3. gapped phrases   "bring the water to a boil" -> BOIL, "let it cool" -> COOL
                 4. single words, accepted if ANY of these holds:
                    A. the word starts a clause (start of chunk, or after "," / "and" / "then", ignoring
                       adverbs like "gently"). This fixes spaCy tagging imperatives as nouns
                       ("brown/NOUN the beef", "season/NOUN with salt").
                    B. spaCy says it is an imperative verb (same test as spacy_dep).
                    C. it is a gerund that describes an accompanying action ("simmer, stirring often").

Words are mapped to canonical actions with resources/cooking_actions.yaml.
"""

import spacy
import yaml
from spacy.matcher import PhraseMatcher

from cookproc.preprocess import prepare_step

METHODS = ["first_word", "spacy_dep", "spacy_rules"]

# Tokens that separate clauses inside one chunk.
CLAUSE_BOUNDARIES = {",", ";", ":", "-", "--", "(", "and", "or", "&", "then", "/", "+"}
# Words that may come before an imperative verb without starting a new clause ("gently fold").
# ("and" / "then" are NOT here: they are boundaries, so the word right after them starts a clause.)
SKIPPABLE_WORDS = {"also", "now", "just", "again", "first", "next", "finally", "meanwhile",
                   "immediately", "quickly", "slowly", "gently", "carefully", "lightly", "well"}
# A gerund after these words is a time reference, not an action ("before serving").
NOT_ACTION_BEFORE_GERUND = {"before", "after", "while", "when", "without", "for", "from", "until", "of"}


# ------------------------------------------------------------------ lexicon

def load_lexicon(path) -> dict:
    """Read cooking_actions.yaml into simple lookup tables.

    Returns a dict with:
        word_to_action   {"chop": "CHOP", "cube": "DICE", ...}
        action_to_family {"CHOP": "PREP", ...}
        phrases          {"deep fry": "DEEP_FRY", ...}
        gapped           {"bring": [("boil", "BOIL"), ("simmer", "SIMMER")], ...}
        gapped_max_gap   5
        ignore           ["reduce heat", ...]
    """
    with open(path) as f:
        raw = yaml.safe_load(f)

    word_to_action = {}
    action_to_family = {}
    for action, info in raw["actions"].items():
        action_to_family[action] = info["family"]
        for word in info["words"]:
            word_to_action[word] = action

    gapped = {}
    for rule in raw["gapped"]:
        gapped.setdefault(rule["first"], []).append((rule["last"], rule["action"]))

    return {
        "word_to_action": word_to_action,
        "action_to_family": action_to_family,
        "families": list(raw["families"]),
        "phrases": raw["phrases"],
        "gapped": gapped,
        "gapped_max_gap": raw["gapped_max_gap"],
        "ignore": raw["ignore"],
    }


# ------------------------------------------------------------------ helper rules on spaCy tokens

def has_subject(token, allowed_subject_index: int | None = None) -> bool:
    """True if the verb has a subject ("the sauce thickens"). Imperatives have no subject.

    `allowed_subject_index` is used by the "You ..." prefix trick: the added "You" is not a real subject.
    """
    for child in token.children:
        if child.dep_ in ("nsubj", "nsubjpass") and child.i != allowed_subject_index:
            return True
    return False


def is_imperative_verb(token, allowed_subject_index: int | None = None) -> bool:
    """Rule B: spaCy thinks this is an imperative main verb (base form, main or coordinated, no subject)."""
    return (token.pos_ == "VERB"
            and token.tag_ in ("VB", "VBP")
            and token.dep_ in ("ROOT", "conj")
            and not has_subject(token, allowed_subject_index))


def is_at_clause_start(token, first_index: int) -> bool:
    """Rule A: the token begins a clause (only adverbs between it and the previous boundary)."""
    doc = token.doc
    j = token.i - 1
    while j >= first_index and (doc[j].pos_ == "ADV" or doc[j].lower_ in SKIPPABLE_WORDS):
        j -= 1
    return j < first_index or doc[j].lower_ in CLAUSE_BOUNDARIES


# Lexicon words that are often nouns in recipes ("cream", "top", "juice", "steam" ...).
OFTEN_NOUNS = {"cream", "top", "line", "rest", "dust", "juice", "seed", "stem", "core", "pit", "quarter",
               "bread", "process", "steam", "smoke", "season", "brown", "cool", "roll", "press", "fill",
               "form", "mill", "glaze", "brine", "marinade", "pipe", "plate", "spray", "dot", "zest",
               "crumble", "puree", "purée", "shell", "stack", "layer", "wrap", "dip", "rub", "drizzle"}


def is_noun_in_a_list(token) -> bool:
    """'add the cheese and cream.' -> 'cream' is a noun in a list, not the verb 'to cream'.

    Only checked for words that are often nouns (OFTEN_NOUNS). True when the word is coordinated
    with a noun AND is not followed by something that usually follows a verb
    (a preposition, determiner or pronoun: "and top WITH cheese").
    """
    if token.lower_ not in OFTEN_NOUNS:
        return False
    if token.dep_ != "conj" or token.head.pos_ not in ("NOUN", "PROPN"):
        return False
    next_token = token.nbor(1) if token.i + 1 < len(token.doc) else None
    return next_token is None or next_token.pos_ not in ("ADP", "DET", "PRON")


def is_subject_noun(token) -> bool:
    """'... and top is golden' -> 'top' is followed by a verb like "is", so it is a noun here."""
    next_token = token.nbor(1) if token.i + 1 < len(token.doc) else None
    return next_token is not None and next_token.pos_ == "AUX"


def is_accompanying_gerund(token) -> bool:
    """Rule C: 'simmer, stirring occasionally' -> 'stirring' is an action; 'before serving' is not."""
    if token.tag_ != "VBG" or token.dep_ not in ("advcl", "acl", "conj"):
        return False
    previous = token.nbor(-1).lower_ if token.i > 0 else ""
    return previous not in NOT_ACTION_BEFORE_GERUND


# ------------------------------------------------------------------ the extractor

class ActionExtractor:
    """Turns recipe steps into an ordered list of cooking actions.

    Example:
        extractor = ActionExtractor("resources/cooking_actions.yaml")
        extractor.extract_sequence(["Chop the onions and fry them in oil.",
                                    "Add tomatoes and simmer for 10 minutes."])
        -> ["CHOP", "FRY", "ADD", "SIMMER"]
    """

    def __init__(self, lexicon_path, method: str = "spacy_rules",
                 capitalize: bool = True, prefix_you: bool = False):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        self.lexicon = load_lexicon(lexicon_path)
        self.method = method
        self.capitalize = capitalize
        self.prefix_you = prefix_you

        self.nlp = None
        if method != "first_word":
            # NER is not needed and is the slowest part, so it is switched off.
            self.nlp = spacy.load("en_core_web_sm", disable=["ner"])
            self.phrase_matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
            for phrase, action in self.lexicon["phrases"].items():
                self.phrase_matcher.add(action, [self.nlp.make_doc(phrase)])
            self.ignore_matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
            self.ignore_matcher.add("IGNORE", [self.nlp.make_doc(p) for p in self.lexicon["ignore"]])

    # ---------------------------------------------------------- public API

    def extract_sequence(self, steps: list[str]) -> list[str]:
        """Ordered list of canonical actions for one recipe."""
        return [a["action"] for a in self.extract_details(steps)]

    def extract_details(self, steps: list[str]) -> list[dict]:
        """Like extract_sequence, but each action also has its step, chunk, matched text and family."""
        return self.extract_many([steps])[0]

    def extract_many(self, recipes: list[list[str]], n_process: int = 1,
                     batch_size: int = 1000, show_progress: bool = False) -> list[list[dict]]:
        """Extract actions for many recipes at once (fast: spaCy processes all chunks in batches).

        `recipes` is a list of recipes, each a list of steps. Returns one list of action dicts per recipe.
        """
        # 1. flatten every recipe into chunks, remembering where each chunk came from
        chunk_texts, chunk_origin = [], []
        for recipe_pos, steps in enumerate(recipes):
            for step_idx, step in enumerate(steps):
                for chunk_idx, chunk in enumerate(prepare_step(step, capitalize=self.capitalize)):
                    chunk_texts.append(chunk)
                    chunk_origin.append((recipe_pos, step_idx, chunk_idx))

        # 2. find actions chunk by chunk
        results = [[] for _ in recipes]
        if self.method == "first_word":
            chunk_actions = (self._first_word_actions(text) for text in chunk_texts)
        else:
            texts_to_parse = [self._add_prefix(text) for text in chunk_texts]
            docs = self.nlp.pipe(texts_to_parse, batch_size=batch_size, n_process=n_process)
            if show_progress:
                from tqdm import tqdm
                docs = tqdm(docs, total=len(texts_to_parse), desc="parsing chunks")
            chunk_actions = (self._doc_actions(doc) for doc in docs)

        # 3. put the actions back into their recipes, in text order
        for (recipe_pos, step_idx, chunk_idx), actions in zip(chunk_origin, chunk_actions):
            for action in actions:
                action["step_idx"] = step_idx
                action["chunk_idx"] = chunk_idx
                results[recipe_pos].append(action)
        return results

    # ---------------------------------------------------------- method 1: first word

    def _first_word_actions(self, chunk: str) -> list[dict]:
        words = [w.strip(".,;:!?()").lower() for w in chunk.split()]
        words = [w for w in words if w.isalpha()]
        if words and words[0] in self.lexicon["word_to_action"]:
            return [self._make_action(self.lexicon["word_to_action"][words[0]], words[0], 0, len(words[0]))]
        return []

    # ---------------------------------------------------------- methods 2 and 3: spaCy

    def _add_prefix(self, text: str) -> str:
        """Optional trick: 'You chop the onions' makes the imperative look like a normal sentence."""
        if not self.prefix_you:
            return text
        return "You " + text[0].lower() + text[1:]

    def _doc_actions(self, doc) -> list[dict]:
        first_index = 1 if self.prefix_you else 0
        you_index = 0 if self.prefix_you else None
        prefix_chars = 4 if self.prefix_you else 0
        found = []          # (start_token, end_token, action)
        used = set()        # token positions already used by a phrase

        if self.method == "spacy_rules":
            # 1. ignore list: these tokens can never be actions
            for _, start, end in self.ignore_matcher(doc):
                used.update(range(start, end))

            # 2. fixed phrases ("deep fry")
            for match_id, start, end in self.phrase_matcher(doc):
                if not used.intersection(range(start, end)):
                    found.append((start, end, self.nlp.vocab.strings[match_id]))
                    used.update(range(start, end))

            # 3. gapped phrases ("bring ... boil", "let ... cool")
            max_gap = self.lexicon["gapped_max_gap"]
            for token in doc:
                rules = self.lexicon["gapped"].get(token.lower_) or self.lexicon["gapped"].get(token.lemma_.lower())
                if token.i in used or not rules:
                    continue
                for j in range(token.i + 1, min(token.i + 2 + max_gap, len(doc))):
                    other = doc[j]
                    action = next((a for last, a in rules if other.lower_ == last or other.lemma_.lower() == last), None)
                    if action and j not in used:
                        found.append((token.i, j + 1, action))
                        used.update((token.i, j))
                        break

        # 4. single words
        for token in doc[first_index:]:
            if token.i in used:
                continue
            action = self._single_word_action(token, first_index, you_index)
            if action:
                found.append((token.i, token.i + 1, action))

        found.sort()
        actions = []
        for start, end, action in found:
            span = doc[start:end]
            actions.append(self._make_action(action, span.text,
                                             span.start_char - prefix_chars, span.end_char - prefix_chars))
        return actions

    def _single_word_action(self, token, first_index: int, you_index: int | None) -> str | None:
        word_to_action = self.lexicon["word_to_action"]
        lemma = token.lemma_.lower()

        if self.method == "spacy_dep":
            if lemma in word_to_action and is_imperative_verb(token, you_index):
                return word_to_action[lemma]
            return None

        # spacy_rules
        # Rule A: exact base-form word at the start of a clause (catches mis-tagged imperatives)
        if token.lower_ in word_to_action and is_at_clause_start(token, first_index) \
                and not is_noun_in_a_list(token) and not is_subject_noun(token):
            return word_to_action[token.lower_]
        if lemma in word_to_action:
            # Rule B: spaCy's own verb analysis
            if is_imperative_verb(token, you_index):
                return word_to_action[lemma]
            # Rule C: accompanying gerund
            if is_accompanying_gerund(token):
                return word_to_action[lemma]
        return None

    def _make_action(self, action: str, text: str, start_char: int, end_char: int) -> dict:
        return {"action": action,
                "family": self.lexicon["action_to_family"].get(action),
                "text": text,
                "start_char": start_char,
                "end_char": end_char}


# ------------------------------------------------------------------ small sequence helpers

def collapse_repeats(sequence: list[str]) -> list[str]:
    """Merge consecutive duplicates: STIR -> STIR -> ADD -> STIR  becomes  STIR -> ADD -> STIR."""
    collapsed = []
    for item in sequence:
        if not collapsed or collapsed[-1] != item:
            collapsed.append(item)
    return collapsed
