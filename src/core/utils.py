import logging

logger = logging.getLogger("starfarm.utils")


def get_device():
    """Detect the best available compute device: CUDA > MPS > CPU.

    torch is imported lazily: it is only installed with the optional ``ner`` extra.
    """
    import torch
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Using Apple MPS (Metal Performance Shaders) device.")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU device.")
    return device


# Color classes matching ner.html CSS
NER_TAG_CLASSES = [
    "ner-tag-0", "ner-tag-1", "ner-tag-2", "ner-tag-3",
    "ner-tag-4", "ner-tag-5", "ner-tag-6", "ner-tag-7",
]

def build_highlighted_html(text: str, entities_by_label: dict, labels: list[str]) -> str:
    """Build HTML string with inline entity highlights using direct spans."""
    import re
    from markupsafe import escape, Markup
    
    spans = []
    label_index = {label: i for i, label in enumerate(labels)}
    for label, entities in entities_by_label.items():
        idx = label_index.get(label, 0) % 8
        for entity in entities:
            if isinstance(entity, dict):
                start = entity.get("start")
                end = entity.get("end")
                matched = entity.get("text")
                if start is not None and end is not None and matched is not None:
                    spans.append((start, end, matched, label, idx))
            elif isinstance(entity, str):
                # Fallback in case a raw string is passed
                pattern = re.compile(re.escape(entity), re.IGNORECASE)
                for m in pattern.finditer(text):
                    spans.append((m.start(), m.end(), m.group(), label, idx))

    if not spans:
        return str(escape(text))

    # Sort by start position, longer spans first for overlaps
    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))

    # Remove overlapping spans (keep the first/longest)
    filtered = []
    last_end = -1
    for span in spans:
        if span[0] >= last_end:
            filtered.append(span)
            last_end = span[1]

    # Build HTML
    parts = []
    cursor = 0
    for start, end, matched, label, idx in filtered:
        if start > cursor:
            parts.append(str(escape(text[cursor:start])))
        tag_class = NER_TAG_CLASSES[idx]
        parts.append(
            f'<span class="ner-entity {tag_class}">'
            f'{escape(matched)}'
            f'<span class="ner-label">{escape(label)}</span>'
            f'</span>'
        )
        cursor = end
    if cursor < len(text):
        parts.append(str(escape(text[cursor:])))

    return Markup(''.join(parts))



_SCRIPTS = (            # (language code, Unicode ranges) for scripts AgriSignal cannot read
    ("km", ((0x1780, 0x17FF), (0x19E0, 0x19FF))),            # Khmer (Battambang, Cambodia)
    ("th", ((0x0E00, 0x0E7F),)),                             # Thai
    ("lo", ((0x0E80, 0x0EFF),)),                             # Lao
    ("my", ((0x1000, 0x109F),)),                             # Myanmar
    ("zh", ((0x4E00, 0x9FFF), (0x3400, 0x4DBF))),            # CJK ideographs
    ("ja", ((0x3040, 0x30FF),)),                             # kana
    ("ko", ((0xAC00, 0xD7AF),)),                             # Hangul
)
ANALYSABLE_LANGUAGES = ("vi", "en")    # languages the AgriSignal lexicon and cues cover


def detect_text_language(text: str) -> str:
    """Primary language of a text: 'vi', 'en', or the script's language code
    ('km', 'th', 'lo', 'my', 'zh', 'ja', 'ko').

    Starfarm 1.9.1: the old version returned 'vi' for anything that was not
    clearly English, so Khmer, Thai or Chinese text was reported as Vietnamese
    and the pipeline skipped its translation ("already in vi"). Non-Latin
    scripts are now recognised by their Unicode block, and Latin text without
    Vietnamese diacritics defaults to English.
    """
    if not text:
        return "vi"
    import re
    letters = [ch for ch in text if ch.isalpha()]
    if letters:
        counts = {code: 0 for code, _ in _SCRIPTS}
        for ch in letters:
            o = ord(ch)
            for code, ranges in _SCRIPTS:
                if any(a <= o <= b for a, b in ranges):
                    counts[code] += 1
                    break
        if counts["ja"]:                       # Japanese mixes kana with CJK ideographs
            counts["ja"] += counts.pop("zh")
        code, n = max(counts.items(), key=lambda kv: kv[1])
        if n >= 0.3 * len(letters):
            return code
    vi_accent_pattern = re.compile(r'[àáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệđìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÈÉẺẼẸÊẾỀỂỄỆĐÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ]')
    vi_matches = len(vi_accent_pattern.findall(text))
    # Vietnamese prose has a diacritic on 1 letter in 4 or 5 (still ~15% when it is full of
    # English terms: "Mô hình IoT và drone tại HTX"); an English sentence that names
    # "Cần Thơ" and "Đồng Tháp" has ~7%. 12% of letters separates the two.
    if vi_matches >= 2 and vi_matches >= 0.12 * max(len(letters), 1):
        return "vi"
    if not re.search(r'[a-zA-Z]', text):
        return "vi" if vi_matches else "en"
    return "en"
