"""Make the English translations of the YouTube passages free of Vietnamese text.

* glosses in parentheses that contain Vietnamese words, e.g. "Central Highlands (Tây Nguyên)",
  "fruit-bud knotting ('gút nụ')", are removed (the English meaning is already in the sentence);
* "[unclear: 'bây giờ' repeated ...]" becomes "[unclear]";
* the remaining Vietnamese diacritics (person, place, company and product names) are removed, as usual
  in English texts: "Lộc Trời" -> "Loc Troi", "Đắk Lắk" -> "Dak Lak".
"""
from __future__ import annotations

import re
import unicodedata

_VI = "àáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệđìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ"
_RE_VI = re.compile(f"[{_VI}{_VI.upper()}]")
_RE_PAREN = re.compile(r"\s*\(([^()]{1,80})\)")
_RE_UNCLEAR = re.compile(r"\[unclear[^\]]*\]", re.I)


def strip_diacritics(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def to_english(text) -> str:
    if text is None or (isinstance(text, float) and text != text):
        return ""
    s = str(text)
    s = _RE_UNCLEAR.sub("[unclear]", s)
    s = _RE_PAREN.sub(lambda m: "" if _RE_VI.search(m.group(1)) else m.group(0), s)
    s = strip_diacritics(s)
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    return re.sub(r"[ \t]{2,}", " ", s).strip()


def has_vietnamese(text) -> bool:
    return bool(_RE_VI.search(str(text or "")))
