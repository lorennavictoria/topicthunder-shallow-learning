import re
from typing import List
from nltk.tokenize import TweetTokenizer

URL_RE = re.compile(r'https?://\S+|www\.\S+', re.IGNORECASE)
USER_RE = re.compile(r'@\w+', re.IGNORECASE)
MULTISPACE_RE = re.compile(r'\s+')

_tknzr = TweetTokenizer(strip_handles=False, reduce_len=True, preserve_case=False)

def normalize_tweet(text: str) -> str:

    if text is None: return ''

    text = URL_RE.sub('<URL>', text)
    text = USER_RE.sub('<USER>', text)
    text = text.replace('&amp;','&').replace('&lt;','<').replace('&gt;','>')
    text = MULTISPACE_RE.sub(' ', text).strip()

    return text


def tokenize_tweet(text: str) -> List[str]:
    text = normalize_tweet(text); return _tknzr.tokenize(text)
