"""Iranian Persian (fa-IR) and English code-switching text normalization."""

import re

ZWNJ = "\u200c"

_CHAR_MAP = str.maketrans(
    {
        "ي": "ی",
        "ى": "ی",
        "ئ": "ی",
        "ك": "ک",
        "ة": "ه",
        "أ": "ا",
        "إ": "ا",
        "ؤ": "و",
        "۰": "0",
        "۱": "1",
        "۲": "2",
        "۳": "3",
        "۴": "4",
        "۵": "5",
        "۶": "6",
        "۷": "7",
        "۸": "8",
        "۹": "9",
        "٠": "0",
        "١": "1",
        "٢": "2",
        "٣": "3",
        "٤": "4",
        "٥": "5",
        "٦": "6",
        "٧": "7",
        "٨": "8",
        "٩": "9",
    }
)

_DIACRITICS_RE = re.compile(r"[\u064b-\u0652\u0654-\u065f\u0670\u0640]")
_PERCENT_RE = re.compile(r"(\d+)\s*[%٪]")
_INT_RE = re.compile(r"\b\d+\b")
_FA_TO_LATIN_RE = re.compile(r"([\u0600-\u06ff\u200c])([A-Za-z])")
_LATIN_TO_FA_RE = re.compile(r"([A-Za-z])([\u0600-\u06ff\u200c])")
_ALLOWED_RE = re.compile(r"[^\u0621-\u064a\u067e\u0686\u0698\u06a9\u06af\u06cc\u200ca-z'\s]")

_ONES = ("صفر", "یک", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه")
_TEENS = (
    "ده",
    "یازده",
    "دوازده",
    "سیزده",
    "چهارده",
    "پانزده",
    "شانزده",
    "هفده",
    "هجده",
    "نوزده",
)
_TENS = ("", "", "بیست", "سی", "چهل", "پنجاه", "شصت", "هفتاد", "هشتاد", "نود")
_HUNDREDS = (
    "",
    "صد",
    "دویست",
    "سیصد",
    "چهارصد",
    "پانصد",
    "ششصد",
    "هفتصد",
    "هشتصد",
    "نهصد",
)
_SCALES = ((10**9, "میلیارد"), (10**6, "میلیون"), (10**3, "هزار"))


def _under_thousand(n: int) -> str:
    parts: list[str] = []
    if n >= 100:
        parts.append(_HUNDREDS[n // 100])
        n %= 100
    if 10 <= n <= 19:
        parts.append(_TEENS[n - 10])
    else:
        if n >= 20:
            parts.append(_TENS[n // 10])
            n %= 10
        if n > 0:
            parts.append(_ONES[n])
    return " و ".join(parts)


def number_to_persian_words(n: int) -> str:
    """Convert non-negative integer (< 1e12) to spoken Iranian Persian words."""
    if n < 0:
        return f"منفی {number_to_persian_words(-n)}"
    if n == 0:
        return _ONES[0]
    parts: list[str] = []
    rem = n
    for scale_val, scale_name in _SCALES:
        if rem >= scale_val:
            q, rem = divmod(rem, scale_val)
            if scale_val == 1000 and q == 1:
                parts.append(scale_name)
            else:
                parts.append(f"{_under_thousand(q)} {scale_name}")
    if rem > 0:
        parts.append(_under_thousand(rem))
    return " و ".join(parts)


def _verbalize(text: str) -> str:
    def _pct(match: re.Match[str]) -> str:
        val = int(match.group(1))
        return f"{number_to_persian_words(val)} درصد" if val <= 999_999_999_999 else match.group(0)

    def _num(match: re.Match[str]) -> str:
        val = int(match.group(0))
        return number_to_persian_words(val) if val <= 999_999_999_999 else match.group(0)

    text = _PERCENT_RE.sub(_pct, text)
    return _INT_RE.sub(_num, text)


def normalize_fa_en(text: str, *, verbalize_numbers: bool = True) -> str:
    """Normalize Persian + English code-switched text for CTC training targets."""
    text = text.replace("آ", "آ").replace("آ", "آ").replace("ۀ", "ه").translate(_CHAR_MAP)
    text = _DIACRITICS_RE.sub("", text)
    text = _FA_TO_LATIN_RE.sub(r"\1 \2", text)
    text = _LATIN_TO_FA_RE.sub(r"\1 \2", text)
    if verbalize_numbers:
        text = _verbalize(text)
    text = text.lower()
    text = _ALLOWED_RE.sub(" ", text)
    # Clean ZWNJ: collapse repeats, drop next to whitespace or ASCII letters
    text = re.sub(rf"{ZWNJ}+", ZWNJ, text)
    text = re.sub(rf"(?:^|\s){ZWNJ}+|{ZWNJ}+(?:\s|$)", " ", text)
    text = re.sub(rf"([a-z']){ZWNJ}+|{ZWNJ}+([a-z'])", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_for_wer(text: str) -> str:
    """Canonicalize ZWNJ/spacing variants so WER reflects true speech recognition errors."""
    norm = normalize_fa_en(text, verbalize_numbers=True)
    norm = norm.replace(ZWNJ, " ")
    return re.sub(r"\s+", " ", norm).strip()


_LATIN_SPAN_RE = re.compile(r"[A-Za-z0-9]+(?:[._:/'+-][A-Za-z0-9]+)*")


def format_bidi_rtl(text: str) -> str:
    """Wrap mixed Persian/English text with RTL/LTR Unicode isolates for readable display."""
    isolated = _LATIN_SPAN_RE.sub(lambda m: f"\u2066{m.group(0)}\u2069", text)
    return f"\u2067{isolated}\u2069"
