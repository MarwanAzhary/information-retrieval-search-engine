import re
from pipeline import phrase_match, term_match


def split_query(query):
    q = re.sub(r"\s+", " ", query.strip())
    q = re.sub(r"(?i)\s+AND\s+NOT\s+", " AND NOT ", q)
    q = re.sub(r"(?i)\s+AND\s+", " AND ", q)
    if " AND NOT " in q:
        left, right = q.split(" AND NOT ", 1)
        return "AND_NOT", [left, right]
    if " AND " in q:
        left, right = q.split(" AND ", 1)
        return "AND", [left, right]
    return "SINGLE", [q]


def component(part):
    words = part.strip().strip('"').lower().split()
    return ("phrase" if len(words) > 1 else "term"), words


def resolve(query, index):
    op, parts = split_query(query)
    items = [component(part) for part in parts]
    matches = []
    for kind, words in items:
        if not words:
            matches.append({})
        elif kind == "phrase":
            matches.append(phrase_match(" ".join(words), index))
        else:
            matches.append(term_match(words[0], index))
    if op == "AND":
        first, second = matches
        matched = [doc for doc in first if doc in second]
        terms = list(dict.fromkeys(w for _, words in items for w in words))
    elif op == "AND_NOT":
        first, second = matches
        matched = [doc for doc in first if doc not in second]
        terms = list(dict.fromkeys(items[0][1]))
    else:
        matched = list(matches[0])
        terms = list(dict.fromkeys(items[0][1]))
    return op, items, matches, matched, terms
