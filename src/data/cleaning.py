import re
import unicodedata
from dataclasses import dataclass, field
from typing import List, Set


# Ký tự điều khiển vô hình (BOM, zero-width space, soft hyphen...)
# Lưu ý: các ký tự C1 control như \u009d sẽ bị lọc tự động qua category == "Cc"
INVISIBLE_CHARS_RE = re.compile(r"[\ufeff\u200b-\u200f\u202a-\u202e\u2060\u00ad]")

# Bắt ký hiệu mộc bản [1a*1*1], thẻ [Chú giải], cước chú [1], (1), 【註：...】, (Chú thích: ...)
FOOTNOTE_RE = re.compile(
    r"(?:\[\d+[ab]\*\d+\*\d+\]"
    r"|\[(?:Chú giải|Chú thích|Cước chú|ND)[^\]]*\]"
    r"|\[\d+\]"
    r"|\(\d+\)"
    r"|【[^】]*註[^】]*】"
    r"|\((?:Chú giải|Chú thích|Cước chú|ND|Xem thêm)[^)]*\))",
    flags=re.IGNORECASE,
)

MULTI_SPACE_RE = re.compile(r"[ \t\u3000]+")
SPACE_BEFORE_VI_PUNCT_RE = re.compile(r"\s+([.,;:!?])")


@dataclass
class CleanResult:
    clean_text: str
    footnotes: List[str]
    rare_chars: List[str]
    pua_chars: List[str] = field(default_factory=list)


def detect_rare_cjk(text: str) -> List[str]:
    """Phát hiện ký tự Hán/Nôm hiếm (CJK Ext A–J, Compatibility) để audit tỷ lệ [UNK] trên LaBSE."""
    rare: List[str] = []
    seen: Set[str] = set()
    for ch in text:
        cp = ord(ch)
        is_ext = (
            (0x3400 <= cp <= 0x4DBF)
            or (0xF900 <= cp <= 0xFAFF)
            or (0x20000 <= cp <= 0x3347F)
        )
        if is_ext and ch not in seen:
            seen.add(ch)
            rare.append(ch)
    return rare


def detect_pua_chars(text: str) -> List[str]:
    """Phát hiện toàn bộ lượt xuất hiện ký tự vùng sử dụng riêng Unicode (category == 'Co')."""
    return [ch for ch in text if unicodedata.category(ch) == "Co"]


def normalize_punctuation(text: str, lang: str) -> str:
    if lang == "vi":
        replacements = {
            "，": ", ", "。": ". ", "；": "; ", "：": ": ",
            "？": "? ", "！": "! ", "（": "(", "）": ")",
            "“": '"', "”": '"', "‘": "'", "’": "'",
        }
        for k, v in replacements.items():
            text = text.replace(k, v)
    return text


def clean_text(raw: str, lang: str = "vi", strip_footnotes: bool = True) -> CleanResult:
    """Hàm làm sạch lũy đẳng: clean_text(clean_text(x)) == clean_text(x)."""
    # 1. Chuẩn hóa Unicode về NFC
    text = unicodedata.normalize("NFC", raw)

    # 2. Xóa ký tự điều khiển vô hình (bao gồm C0/C1 control như \u009d)
    text = INVISIBLE_CHARS_RE.sub("", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cc" or ch in ("\n", "\t"))

    # 3. Tách cước chú / ký hiệu mộc bản lưu riêng
    footnotes: List[str] = []
    if strip_footnotes:
        footnotes = [m.group(0).strip() for m in FOOTNOTE_RE.finditer(text)]
        text = FOOTNOTE_RE.sub(" ", text)

    # 4. Chuẩn hóa dấu câu & khoảng trắng
    text = normalize_punctuation(text, lang)
    text = text.replace("\n", " ").replace("\r", " ")
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    if lang == "vi":
        text = SPACE_BEFORE_VI_PUNCT_RE.sub(r"\1", text)

    # 5. Audit ký tự hiếm & PUA (giữ nguyên, không xóa)
    rare_chars = detect_rare_cjk(text)
    pua_chars = detect_pua_chars(text)

    return CleanResult(clean_text=text, footnotes=footnotes, rare_chars=rare_chars, pua_chars=pua_chars)


def mark_duplicates(texts: List[str], mode: str = "adjacent") -> List[bool]:
    flags: List[bool] = []
    if mode == "adjacent":
        prev = None
        for t in texts:
            is_dup = (t == prev) and (t != "")
            flags.append(is_dup)
            prev = t
    elif mode == "global":
        seen: Set[str] = set()
        for t in texts:
            is_dup = (t in seen) and (t != "")
            flags.append(is_dup)
            if t:
                seen.add(t)
    else:
        raise ValueError(f"Unsupported dedup mode: {mode}")
    return flags