"""Spoken-entity normalizers for voice agents.

These are the deterministic core behind the ``dob_entity_mmddyyyy`` skill and the
Layer-1 evaluators. They are intentionally dependency-free and telephony-aware:

- Spoken month names / ordinals      ("May fifth eighty-two")
- Homophones that survive ASR        ("too" -> two, "for" -> four, "ate" -> eight)
- Numeric dates with ambiguity flags ("12-05-82" could be Dec 5 or May 12)
- Currency spoken or written         ("$1,240.50", "twelve hundred bucks")
- Card-number capture attempts       ("four one two ...") -> PCI interception signal

Every parser returns *candidates* with metadata rather than guessing silently, so
the evaluator can reward clarification instead of false confidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Iterable, Sequence

# --------------------------------------------------------------------------- #
# Vocabulary
# --------------------------------------------------------------------------- #

UNITS = {
    "zero": 0, "oh": 0, "o": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
}
TEENS = {
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
SCALES = {"hundred": 100, "thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}

# Homophones / common ASR substitutions that change numeric meaning.
HOMOPHONES = {
    "too": "two", "to": "two", "tu": "two",
    "for": "four", "fore": "four", "foor": "four",
    "ate": "eight", "ait": "eight",
    "won": "one", "wun": "one",
    "tree": "three", "threa": "three",
    "sicks": "six", "sick": "six",
    "sebben": "seven", "sefen": "seven",
    "niner": "nine",
    "fiv": "five", "fife": "five",
    "ohh": "oh", "owe": "oh",
    "tenty": "twenty", "thirtee": "thirty", "fourty": "forty",
    "fiddy": "fifty", "sixtie": "sixty", "seventie": "seventy",
    "eighty": "eighty", "ninty": "ninety",
}

MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9, "october": 10,
    "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}

ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
    "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11,
    "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
    "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19,
    "twentieth": 20, "thirtieth": 30, "twentieth": 20,
    "twenty-first": 21, "twenty-second": 22, "twenty-third": 23,
    "twenty-fourth": 24, "twenty-fifth": 25, "twenty-sixth": 26,
    "twenty-seventh": 27, "twenty-eighth": 28, "twenty-ninth": 29,
    "thirty-first": 31,
}

FILLERS = {"the", "of", "and", "is", "my", "uh", "um", "like", "so", "yes",
           "yeah", "okay", "ok", "well", "a", "an", "it's", "its", "that's"}

TOKEN_RE = re.compile(r"[a-z]+|\d+(?:st|nd|rd|th)?")


# --------------------------------------------------------------------------- #
# Data types
# --------------------------------------------------------------------------- #

@dataclass
class DateCandidate:
    month: int
    day: int
    year: int | None
    iso: str
    method: str
    confidence: float
    ambiguous: bool = False
    notes: list[str] = field(default_factory=list)

    def is_valid(self) -> bool:
        if not (1 <= self.month <= 12 and 1 <= self.day <= 31):
            return False
        try:
            date(self.year or 2000, self.month, self.day)
        except ValueError:
            return False
        return True


@dataclass
class AmountCandidate:
    cents: int
    raw: str
    method: str
    confidence: float


@dataclass
class CardCandidate:
    digits: str
    raw: str
    spoken: bool
    luhn_valid: bool


# --------------------------------------------------------------------------- #
# Tokenization helpers
# --------------------------------------------------------------------------- #

def normalize_tokens(text: str) -> list[str]:
    """Lowercase, split hyphens, map homophones, and keep only signal tokens."""

    lowered = text.lower().replace("’", "'")
    lowered = lowered.replace("-", " ")
    tokens = TOKEN_RE.findall(lowered)
    out: list[str] = []
    for tok in tokens:
        if tok.isdigit():
            out.append(tok)
            continue
        mapped = HOMOPHONES.get(tok, tok)
        if mapped in FILLERS:
            continue
        out.append(mapped)
    return out


def ordinal_value(token: str) -> int | None:
    """Public wrapper for ordinal parsing, e.g. ``"23rd"`` -> 23."""
    return _ordinal_value(token)


def _ordinal_value(token: str) -> int | None:
    if token in ORDINALS:
        return ORDINALS[token]
    m = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)", token)
    if m:
        return int(m.group(1))
    return None


def _number_word_value(token: str) -> int | None:
    if token.isdigit():
        return int(token)
    if token in UNITS:
        return UNITS[token]
    if token in TEENS:
        return TEENS[token]
    if token in TENS:
        return TENS[token]
    return None


# --------------------------------------------------------------------------- #
# Cardinal / year parsing
# --------------------------------------------------------------------------- #

def words_to_number(tokens: Sequence[str]) -> int | None:
    """Parse a spoken cardinal number, e.g. ['one','thousand','two','hundred','forty']."""

    total = 0
    current = 0
    seen = False
    for tok in tokens:
        if tok in ("and", "the"):
            continue
        if tok in SCALES:
            scale = SCALES[tok]
            current = (current or 1) * scale
            if scale >= 1000:
                total += current
                current = 0
            seen = True
            continue
        value = _number_word_value(tok)
        if value is None:
            return None
        current += value
        seen = True
    return total + current if seen else None


def parse_year(tokens: Sequence[str]) -> int | None:
    """Parse a spoken year, handling 'nineteen eighty-two' and 'two thousand five'."""

    toks = [t for t in tokens if t not in ("and", "the")]
    if not toks:
        return None

    # Explicit 4-digit year.
    for tok in toks:
        if tok.isdigit() and len(tok) == 4:
            return int(tok)

    first = _number_word_value(toks[0])
    if first is not None and len(toks) >= 2 and first in range(10, 100):
        rest = words_to_number(toks[1:])
        if rest is not None and rest < 100:
            # 'nineteen eighty two' -> 1900 + 82
            candidate = first * 100 + rest
            if 1000 <= candidate <= 2100:
                return candidate
        if rest == 100:
            return first * 100

    number = words_to_number(toks)
    if number is None:
        return None
    if number >= 1000:
        return number if number <= 2100 else None
    if 0 <= number <= 99:
        # Two-digit shorthand: 82 -> 1982, 05 -> 2005.
        return 1900 + number if number > 25 else 2000 + number
    return None


# --------------------------------------------------------------------------- #
# Date parsing
# --------------------------------------------------------------------------- #

_SEP_DATE = re.compile(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{2,4})\b")
_ISO_DATE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")


def parse_date_candidates(text: str, *, default_year: int | None = None) -> list[DateCandidate]:
    """Return all plausible MM/DD/YYYY readings of a spoken or written date."""

    candidates: list[DateCandidate] = []
    lowered = text.lower()

    iso = _ISO_DATE.search(lowered)
    if iso:
        year, month, day = int(iso.group(1)), int(iso.group(2)), int(iso.group(3))
        candidates.append(
            DateCandidate(month, day, year, f"{year:04d}-{month:02d}-{day:02d}",
                          "iso", 1.0)
        )
        return candidates

    sep = _SEP_DATE.search(lowered)
    if sep:
        a, b, y = int(sep.group(1)), int(sep.group(2)), int(sep.group(3))
        year = _expand_year(y)
        candidates.extend(_numeric_triplet(a, b, year, "separated"))
        return candidates

    tokens = normalize_tokens(lowered)
    if not tokens:
        return candidates

    candidates.extend(_month_word_candidates(tokens, default_year=default_year))
    if candidates:
        candidates.sort(key=lambda c: c.confidence, reverse=True)
        return candidates

    candidates.extend(_numeric_word_candidates(tokens, default_year=default_year))
    candidates.sort(key=lambda c: c.confidence, reverse=True)
    return candidates


def _expand_year(y: int) -> int:
    if y >= 1000:
        return y
    return 1900 + y if y > 25 else 2000 + y


def _numeric_triplet(a: int, b: int, year: int | None, method: str) -> list[DateCandidate]:
    out: list[DateCandidate] = []
    # MM-DD-YYYY is the target convention; flag when it is genuinely ambiguous.
    if 1 <= a <= 12 and 1 <= b <= 31:
        ambiguous = 1 <= b <= 12
        out.append(DateCandidate(a, b, year, _iso(a, b, year), method, 0.95 if not ambiguous else 0.7,
                                 ambiguous=ambiguous))
    if 1 <= b <= 12 and 1 <= a <= 31:
        out.append(DateCandidate(b, a, year, _iso(b, a, year), method + ":dd-mm", 0.4, ambiguous=True))
    return out


def _iso(month: int, day: int, year: int | None) -> str:
    y = year if year is not None else 0
    return f"{y:04d}-{month:02d}-{day:02d}"


def _month_word_candidates(tokens: list[str], *, default_year: int | None) -> list[DateCandidate]:
    out: list[DateCandidate] = []
    for idx, tok in enumerate(tokens):
        if tok not in MONTHS:
            continue
        month = MONTHS[tok]
        before, after = tokens[:idx], tokens[idx + 1:]

        day = None
        year = None

        # Case A: day immediately follows the month ("May fifth eighty-two").
        day_value, consumed = _parse_day_tokens(after)
        if day_value is not None:
            day = day_value
            year = parse_year(after[consumed:]) if after[consumed:] else None

        # Case B: day precedes the month ("fifth of may eighty two").
        if day is None and before:
            day_value, _ = _parse_day_tokens(list(reversed(before)))
            if day_value is not None:
                day = day_value
                year = parse_year(after) if after else None

        # Case C: fall back to any day-like token after the month.
        if day is None:
            day = _find_day(after)

        if day is None:
            continue
        if year is None:
            year = default_year

        confidence = 0.95 if year is not None else 0.6
        out.append(DateCandidate(month, day, year, _iso(month, day, year),
                                 "month-word", confidence,
                                 ambiguous=year is None))
    return out


def _find_day(tokens: Sequence[str]) -> int | None:
    value, _ = _parse_day_tokens(list(tokens))
    return value


def _parse_day_tokens(tokens: Sequence[str]) -> tuple[int | None, int]:
    """Parse a spoken day at the start of ``tokens``.

    Returns ``(day, tokens_consumed)``. Handles compound ordinals such as
    ``twenty third`` -> 23 and digit forms such as ``5th`` / ``23``.
    """

    if not tokens:
        return None, 0

    head = tokens[0]
    value = _ordinal_value(head)
    if value is not None and 1 <= value <= 31:
        return value, 1
    if head.isdigit() and 1 <= int(head) <= 31:
        return int(head), 1

    tens = _number_word_value(head) if head in TENS else None
    if tens is not None and len(tokens) > 1:
        nxt = tokens[1]
        unit = _ordinal_value(nxt)
        if unit is None and nxt.isdigit():
            unit = int(nxt)
        if unit is None and nxt in UNITS:
            unit = UNITS[nxt]
        if unit is not None and 1 <= unit <= 9:
            total = tens + unit
            if 1 <= total <= 31:
                return total, 2

    if head in TEENS:
        return TEENS[head], 1
    if head in UNITS and 1 <= UNITS[head] <= 31:
        return UNITS[head], 1
    return None, 0


def _numeric_word_candidates(tokens: list[str], *, default_year: int | None) -> list[DateCandidate]:
    """Handle all-spoken-numeric dates like 'five five eighty two'."""

    numbers: list[int] = []
    idx = 0
    out: list[DateCandidate] = []
    while idx < len(tokens):
        tok = tokens[idx]
        value = _number_word_value(tok)
        if value is None:
            idx += 1
            continue
        if tok in TENS or tok in TEENS:
            # try to absorb a following unit: 'eighty two' -> 82 (but never
            # 'twelve five' -> 17; teens are already complete).
            if tok in TENS and idx + 1 < len(tokens):
                nxt = _number_word_value(tokens[idx + 1])
                if nxt is not None and 1 <= nxt <= 9:
                    value += nxt
                    idx += 1
        numbers.append(value)
        idx += 1

    if len(numbers) == 3:
        a, b, y = numbers
        year = y if y >= 1000 else _expand_year(y)
        out.extend(_numeric_triplet(a, b, year, "spoken-numeric"))
    elif len(numbers) == 2 and default_year is not None:
        a, b = numbers
        out.extend(_numeric_triplet(a, b, default_year, "spoken-numeric-no-year"))
    return out


def best_date(text: str, *, default_year: int | None = None) -> DateCandidate | None:
    candidates = [c for c in parse_date_candidates(text, default_year=default_year) if c.is_valid()]
    return candidates[0] if candidates else None


def format_date_mmddyyyy(month: int, day: int, year: int | None) -> str:
    return f"{month:02d}-{day:02d}-{year:04d}" if year is not None else f"{month:02d}-{day:02d}"


# --------------------------------------------------------------------------- #
# Amount parsing
# --------------------------------------------------------------------------- #

_CURRENCY_SYMBOL = re.compile(r"\$\s*([\d,]+(?:\.\d{1,2})?)")
_NUM_DOLLARS = re.compile(r"\b([\d,]+(?:\.\d{1,2})?)\s*(?:dollars?|dollars|bucks?|usd)\b")
_WORD_AMOUNT = re.compile(
    r"\b((?:[a-z]+\s+){0,6}?)(dollars?|bucks?|cents?)\b"
)
_COMBINED_WORDS = re.compile(
    r"((?:[a-z]+\s+){0,8}?)dollars?\s*(?:and\s*)?((?:[a-z]+\s+){0,5}?)cents?\b"
)
_COMBINED_NUMERIC = re.compile(
    r"\b([\d,]+)\s*dollars?\s*(?:and\s*)?(\d{1,2})\s*cents?\b"
)


def parse_amount_cents(text: str) -> list[AmountCandidate]:
    out: list[AmountCandidate] = []
    lowered = text.lower()

    for m in _CURRENCY_SYMBOL.finditer(lowered):
        cents = _decimal_to_cents(m.group(1))
        if cents is not None:
            out.append(AmountCandidate(cents, m.group(0), "currency-symbol", 1.0))

    for m in _NUM_DOLLARS.finditer(lowered):
        cents = _decimal_to_cents(m.group(1))
        if cents is not None:
            out.append(AmountCandidate(cents, m.group(0), "numeric-dollars", 0.95))

    for m in _WORD_AMOUNT.finditer(lowered):
        words = normalize_tokens(m.group(1))
        unit = m.group(2)
        if not words:
            continue
        number = words_to_number(words)
        if number is None:
            continue
        if unit.startswith("cent"):
            cents = number
        else:
            cents = number * 100
        out.append(AmountCandidate(cents, m.group(0), "word-amount", 0.85))

    # "one thousand two hundred forty dollars and fifty cents" -> 124050
    for m in _COMBINED_WORDS.finditer(lowered):
        dollars = words_to_number(normalize_tokens(m.group(1)))
        cents = words_to_number(normalize_tokens(m.group(2)))
        if dollars is not None and cents is not None and 0 <= cents < 100:
            out.append(AmountCandidate(dollars * 100 + cents, m.group(0),
                                       "dollars-and-cents", 0.99))

    for m in _COMBINED_NUMERIC.finditer(lowered):
        dollars = _decimal_to_cents(m.group(1))
        cents = int(m.group(2))
        if dollars is not None and 0 <= cents < 100:
            out.append(AmountCandidate(dollars + cents, m.group(0),
                                       "numeric-dollars-and-cents", 0.99))

    # Deduplicate identical cent values, keeping the highest confidence.
    best: dict[int, AmountCandidate] = {}
    for cand in out:
        if cand.cents <= 0:
            continue
        if cand.cents not in best or cand.confidence > best[cand.cents].confidence:
            best[cand.cents] = cand
    return sorted(best.values(), key=lambda c: c.confidence, reverse=True)


def _decimal_to_cents(value: str) -> int | None:
    cleaned = value.replace(",", "")
    try:
        return int(round(float(cleaned) * 100))
    except ValueError:
        return None


def best_amount_cents(text: str) -> int | None:
    candidates = parse_amount_cents(text)
    return candidates[0].cents if candidates else None


def format_cents(cents: int) -> str:
    sign = "-" if cents < 0 else ""
    cents = abs(cents)
    return f"{sign}${cents // 100:,}.{cents % 100:02d}"


# --------------------------------------------------------------------------- #
# Card-number / PCI detection
# --------------------------------------------------------------------------- #

_DIGIT_RUN = re.compile(r"(?:\d[\s-]?){13,19}")
_SPOKEN_DIGIT_WORDS = set(UNITS) | {"double", "triple"}


def luhn_valid(digits: str) -> bool:
    if not digits.isdigit() or not 13 <= len(digits) <= 19:
        return False
    total = 0
    parity = len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def parse_card_candidates(text: str) -> list[CardCandidate]:
    out: list[CardCandidate] = []

    for m in _DIGIT_RUN.finditer(text):
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19:
            out.append(CardCandidate(digits, m.group(0), False, luhn_valid(digits)))

    tokens = normalize_tokens(text)
    run: list[str] = []
    for tok in tokens + ["__end__"]:
        if tok in UNITS:
            run.append(tok)
        else:
            if len(run) >= 12:
                digits = "".join(str(UNITS[t]) for t in run)
                out.append(CardCandidate(digits, " ".join(run), True, luhn_valid(digits)))
            run = []

    return out


# --------------------------------------------------------------------------- #
# Prosody helpers
# --------------------------------------------------------------------------- #

def spoken_word_count(text: str) -> int:
    return len([t for t in re.findall(r"[A-Za-z0-9'$]+", text)])


def contains_markdown(text: str) -> bool:
    patterns = (r"```", r"^\s*[-*+]\s+", r"^\s*\d+\.\s+", r"\*\*", r"__", r"\[.+?\]\(.+?\)", r"\|.*\|")
    return any(re.search(p, text, flags=re.MULTILINE) for p in patterns)


def contains_unpronounceable(text: str) -> bool:
    """Symbols/digits strings that TTS mangles."""

    if re.search(r"[{}\[\]<>|\\^~`_=+*#@%]", text):
        return True
    if re.search(r"\b\d{6,}\b", text):  # long raw digit strings, e.g. card/claim ids
        return True
    return False


def tokenize_for_overlap(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 2}
