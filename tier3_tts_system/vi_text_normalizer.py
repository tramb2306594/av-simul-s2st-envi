"""Bộ chuẩn hóa văn bản nói tiếng Việt (Vietnamese Spoken Text Normalizer) của SV3."""
import re

_DIGITS_VI = {
    "0": "không", "1": "một", "2": "hai", "3": "ba", "4": "bốn",
    "5": "năm", "6": "sáu", "7": "bảy", "8": "tám", "9": "chín",
}

_ABBREV_VI = {
    r"\bAI\b": "ây ai",
    r"\bGPU\b": "gi pi iu",
    r"\bCPU\b": "xi pi iu",
    r"\bdB\b": "đê xi ben",
    r"\bms\b": "mi li giây",
}


def _read_two_digits(n: int) -> str:
    if n < 10:
        return _DIGITS_VI[str(n)]
    tens, ones = divmod(n, 10)
    t_str = "mười" if tens == 1 else f"{_DIGITS_VI[str(tens)]} mươi"
    if ones == 0:
        return t_str
    if ones == 1 and tens > 1:
        return f"{t_str} mốt"
    if ones == 5:
        return f"{t_str} lăm"
    return f"{t_str} {_DIGITS_VI[str(ones)]}"


def _read_small_int(n: int) -> str:
    if n < 100:
        return _read_two_digits(n)
    if n < 1000:
        h, rem = divmod(n, 100)
        if rem == 0:
            return f"{_DIGITS_VI[str(h)]} trăm"
        if rem < 10:
            return f"{_DIGITS_VI[str(h)]} trăm lẻ {_DIGITS_VI[str(rem)]}"
        return f"{_DIGITS_VI[str(h)]} trăm {_read_two_digits(rem)}"
    if n < 10000:
        th, rem = divmod(n, 1000)
        if rem == 0:
            return f"{_DIGITS_VI[str(th)]} nghìn"
        h = rem // 100
        r2 = rem % 100
        h_part = f"{_DIGITS_VI[str(h)]} trăm"
        if r2 == 0:
            return f"{_DIGITS_VI[str(th)]} nghìn {h_part}"
        if r2 < 10:
            return f"{_DIGITS_VI[str(th)]} nghìn {h_part} lẻ {_DIGITS_VI[str(r2)]}"
        return f"{_DIGITS_VI[str(th)]} nghìn {h_part} {_read_two_digits(r2)}"
    return " ".join(_DIGITS_VI[d] for d in str(n))


def normalize_vietnamese_spoken_text(text: str) -> str:
    """Chuyển đổi ký hiệu %, viết tắt và số nguyên (0..9999) sang chữ đọc tiếng Việt chuẩn."""
    t = text.replace("%", " phần trăm ")
    for pat, rep in _ABBREV_VI.items():
        t = re.sub(pat, rep, t)

    def _replace_int(match: re.Match) -> str:
        val = int(match.group(0))
        return _read_small_int(val)

    t = re.sub(r"\b\d+\b", _replace_int, t)
    return re.sub(r"\s+", " ", t).strip()
