import math
import os
import re
from collections import defaultdict

DOCS = [f"d{i}" for i in range(1, 11)]


def doc_key(name):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", name)]


def find_data_dir(start="."):
    candidates = []
    for root, _dirs, files in os.walk(start):
        if ".venv" in root or "site-packages" in root:
            continue
        txt = [f for f in files if f.lower().endswith(".txt")]
        if txt:
            candidates.append((os.path.basename(root).lower() == "data", len(txt), root))
    if not candidates:
        raise FileNotFoundError("No folder containing .txt files was found under " + os.path.abspath(start))
    return max(candidates)[2]


def read_docs(folder=None):
    folder = folder or find_data_dir()
    pairs = sorted(
        ((f[:-4], f) for f in os.listdir(folder) if f.lower().endswith(".txt")),
        key=lambda pair: doc_key(pair[0]),
    )
    DOCS[:] = [doc for doc, _ in pairs]
    return {
        doc: open(os.path.join(folder, filename), encoding="utf-8").read().strip().lower().split()
        for doc, filename in pairs
    }


def build_index(tokens):
    idx = defaultdict(lambda: defaultdict(list))
    for doc, toks in tokens.items():
        for pos, term in enumerate(toks, 1):
            idx[term][doc].append(pos)
    return {term: {doc: idx[term][doc] for doc in DOCS if doc in idx[term]} for term in sorted(idx)}


def raw_tf(index):
    return {term: {doc: len(index[term].get(doc, [])) for doc in DOCS} for term in index}


def weighted_tf(tf):
    return {
        term: {doc: (1 + math.log10(v) if v > 0 else 0.0) for doc, v in row.items()}
        for term, row in tf.items()
    }


def df_idf(tf):
    n = len(next(iter(tf.values())))
    out = {}
    for term, row in tf.items():
        df = sum(1 for v in row.values() if v > 0)
        out[term] = (df, math.log10(n / df))
    return out


def tfidf(wtf, dfi):
    return {term: {doc: wtf[term][doc] * dfi[term][1] for doc in DOCS} for term in wtf}


def doc_lengths(tfidf_m):
    return {doc: math.sqrt(sum(tfidf_m[term][doc] ** 2 for term in tfidf_m)) for doc in DOCS}


def normalize(tfidf_m, lengths):
    return {term: {doc: tfidf_m[term][doc] / lengths[doc] for doc in DOCS} for term in tfidf_m}


def query_vector(terms, dfi):
    weights = {term: dfi[term][1] for term in terms if term in dfi}
    length = math.sqrt(sum(v * v for v in weights.values())) or 1.0
    return {term: v / length for term, v in weights.items()}, length


def term_match(term, index):
    postings = index.get(term.lower(), {})
    return {doc: list(postings[doc]) for doc in DOCS if doc in postings}


def phrase_match(phrase, index):
    words = phrase.lower().split()
    if not words or any(w not in index for w in words):
        return {}
    res = {}
    for doc in index[words[0]]:
        starts = [
            p for p in index[words[0]][doc]
            if all((p + i) in index[w].get(doc, []) for i, w in enumerate(words) if i)
        ]
        if starts:
            res[doc] = starts
    return dict(sorted(res.items(), key=lambda kv: doc_key(kv[0])))


def rank(matched, qvec, norm):
    sims = {doc: sum(w * norm[term][doc] for term, w in qvec.items()) for doc in matched}
    return sorted(sims.items(), key=lambda kv: -kv[1])
