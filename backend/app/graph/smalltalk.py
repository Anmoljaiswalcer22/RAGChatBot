"""Instant small-talk detector: no LLM call, no vector search.

Messages like "hi", "how are you?", "thanks!", "who are you" are answered directly,
skipping retrieval AND the grader calls. Only short messages that consist entirely of
small talk match; "hi, what is FAISS?" still goes through the normal pipeline.
"""
from __future__ import annotations

import re

_NAME = r"(?:\s+(?:there|bro|buddy|dude|man|friend|ragnarok|bot|again|everyone|all))?"

_PATTERNS = [
    rf"(?:hi+|hey+|hello+|hii+|heya|yo|hola|namaste|sup|wassup|what'?s up){_NAME}",
    rf"good\s+(?:morning|afternoon|evening|night|day){_NAME}",
    r"how\s+(?:are|r)\s+(?:you|u)(?:\s+doing)?(?:\s+today)?",
    r"how(?:'s| is)\s+it\s+going",
    r"how\s+have\s+you\s+been",
    r"(?:i'?m|i am)\s+(?:good|fine|great|ok|okay|well)(?:\s+(?:thanks|thank you))?",
    rf"(?:thanks|thank\s+you|thx|ty|thank\s+u)(?:\s+(?:so\s+much|a\s+lot|very\s+much))?{_NAME}",
    r"(?:ok|okay|k|cool|nice|great|awesome|perfect|got it|alright|sure|lol|haha+|wow)",
    rf"(?:bye|goodbye|see\s+you|see\s+ya|cya|good\s+night|take\s+care){_NAME}",
    r"who\s+(?:are|r)\s+(?:you|u)",
    r"what(?:'s| is)\s+your\s+name",
    r"what\s+can\s+you\s+do",
    r"(?:are\s+you\s+there|you\s+there)",
]
_SMALL_TALK = re.compile(r"^(?:" + "|".join(_PATTERNS) + r")$")

MAX_WORDS = 7


def is_small_talk(message: str) -> bool:
    text = message.lower().strip()
    text = re.sub(r"[^\w\s']", " ", text)        # drop punctuation and emoji
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return True                                # only emoji / punctuation
    if len(text.split()) > MAX_WORDS:
        return False
    return bool(_SMALL_TALK.match(text))