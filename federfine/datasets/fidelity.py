"""Flag common meaning changes before publishing reviewed cleanup pairs."""

from collections import Counter
import re

PROTECTED = set(
    """
like just well actually basically kind only almost maybe perhaps probably really
never not don't can't won't shouldn't wouldn't couldn't didn't without
halt mal ja doch eigentlich wohl nur schon noch quasi sozusagen lieber
fast vielleicht vermutlich eher gar kaum sehr nicht nie kein keine keinen
keiner keinem keines ohne erst ungefähr etwa irgendwie
""".split()
)
DAYS = set(
    """
montag dienstag mittwoch donnerstag freitag samstag sonntag heute morgen übermorgen
monday tuesday wednesday thursday friday saturday sunday today tomorrow
""".split()
)


def words(text):
    return re.findall(r"[\w]+(?:'[\w]+)*", text.lower().replace("’", "'"))


def check_pair(raw, target):
    source, clean = words(raw), words(target)
    if not source or not clean:
        raise ValueError("Empty text")
    before = Counter(source)
    after = Counter(clean)
    if any(before[w] != after[w] for w in PROTECTED):
        raise ValueError("Changed a protected qualifier, negation or emphasis")
    if re.search(
        r"\b(?:nee|nein ich meine|no i mean|no sorry|wait no)\b", " ".join(source)
    ):
        days = [w for w in source if w in DAYS]
        if len(days) >= 2 and days[-1] not in clean:
            raise ValueError("Missing final day after a self-correction")
    if re.search(r",\s*([^,.!?]{14,}),\s*\1[.!?]?$", target, re.I):
        raise ValueError("Repeated trailing clause")


def check_public(rows):
    seen = set()
    for i, row in enumerate(rows, 1):
        try:
            check_pair(row["raw"], row["target"])
            keys = {tuple(words(row[k])) for k in ("raw", "target")}
            if seen & keys:
                raise ValueError("Repeated transcript or target")
            seen.update(keys)
        except ValueError as exc:
            raise ValueError(f"Row {i}: {exc}") from exc
