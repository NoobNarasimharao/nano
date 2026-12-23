import unicodedata


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = text.replace("\ufeff", "")

    return text