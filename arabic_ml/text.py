"""Conservative normalization for search; original passages remain untouched."""
import re
import unicodedata
from collections import Counter


def normalize(text):
    text = unicodedata.normalize('NFKC', text).lower()
    text = re.sub(r'[\u064b-\u065f\u0670\u0640]', '', text)
    return text.translate(str.maketrans('أإآى', 'اااي'))


def tokens(text):
    return re.findall(r'[^\W_]+', normalize(text), flags=re.UNICODE)


def token_f1(prediction, reference):
    p, r = tokens(prediction), tokens(reference)
    overlap = sum((Counter(p) & Counter(r)).values())
    return 2 * overlap / (len(p) + len(r)) if p or r else 1.0


def rouge_l(prediction, reference):
    p, r = tokens(prediction), tokens(reference)
    row = [0] * (len(r) + 1)
    for a in p:
        next_row = [0]
        for j, b in enumerate(r):
            next_row.append(row[j] + 1 if a == b else max(row[j + 1], next_row[-1]))
        row = next_row
    return 2 * row[-1] / (len(p) + len(r)) if p or r else 1.0


def domain_coverage(text, terms):
    """Match normalized phrases, not individual tokens against whole phrases."""
    haystack = ' ' + ' '.join(tokens(text)) + ' '
    phrases = {' '.join(tokens(term)) for term in terms} - {''}
    return sum(' ' + term + ' ' in haystack for term in phrases) / len(phrases) if phrases else None
