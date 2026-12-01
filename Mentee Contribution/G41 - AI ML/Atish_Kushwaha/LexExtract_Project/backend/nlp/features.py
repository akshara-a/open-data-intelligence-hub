"""Feature extraction for the linear-chain CRF entity model."""
from .common import tokenize_with_offsets


def _word_shape(word: str) -> str:
    chars = []
    for char in word:
        value = "A" if char.isupper() else "a" if char.islower() else "0" if char.isdigit() else char
        if not chars or chars[-1] != value:
            chars.append(value)
    return "".join(chars)[:12]


def sentence_to_features(sentence: str):
    tokens = tokenize_with_offsets(sentence)
    words = [item["text"] for item in tokens]
    features = []
    for index, word in enumerate(words):
        lower = word.lower()
        item = {
            "bias": 1.0,
            "word.lower": lower,
            "word[-3:]": lower[-3:],
            "word[-2:]": lower[-2:],
            "word.isupper": word.isupper(),
            "word.istitle": word.istitle(),
            "word.isdigit": word.isdigit(),
            "word.shape": _word_shape(word),
            "word.has_digit": any(char.isdigit() for char in word),
        }
        if index > 0:
            item.update({"-1:word.lower": words[index - 1].lower(), "-1:word.istitle": words[index - 1].istitle()})
        else:
            item["BOS"] = True
        if index < len(words) - 1:
            item.update({"+1:word.lower": words[index + 1].lower(), "+1:word.istitle": words[index + 1].istitle()})
        else:
            item["EOS"] = True
        features.append(item)
    return features
