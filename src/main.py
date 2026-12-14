import contextlib
import csv
import io
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

from pipeline import *
from parse_query import resolve


def spark_index(folder=None):
    folder = folder or find_data_dir()
    from pyspark.sql import SparkSession
    spark = SparkSession.builder.master("local[*]").appName("PositionalIndex").getOrCreate()
    path = os.path.abspath(folder).replace("\\", "/") + "/*.txt"
    rdd = spark.sparkContext.wholeTextFiles(path)

    def rec(pair):
        path, text = pair
        doc = os.path.basename(path).rsplit(".", 1)[0]
        for pos, tok in enumerate(text.strip().lower().split(), 1):
            yield (tok, (doc, pos))

    grouped = rdd.flatMap(rec).groupByKey().mapValues(sorted).collect()
    spark.stop()
    out = {}
    for term, pairs in sorted(grouped):
        per = {}
        for doc, pos in pairs:
            per.setdefault(doc, []).append(pos)
        out[term] = dict(sorted(per.items(), key=lambda kv: doc_key(kv[0])))
    return out


def table(title, terms, cols, cell, width=9):
    print(f"\n{title}")
    print(f"{'Term':<14}" + "".join(f"{c:>{width}}" for c in cols))
    for term in terms:
        print(f"{term:<14}" + "".join(f"{cell(term, c):>{width}}" for c in cols))


def run(folder=None):
    tokens = read_docs(folder)
    index = build_index(tokens)
    engine = "sequential Python"
    try:
        sidx = spark_index(folder or find_data_dir())
        assert sidx == index, "Spark index differs from sequential index!"
        index, engine = sidx, "Apache Spark (local mode)"
    except AssertionError:
        raise
    except Exception as e:
        print(f"[Spark not available: {type(e).__name__}: {str(e)[:120]}]  -> using sequential index")
    print(f"Positional index built with: {engine}")

    terms = list(index)
    tf = raw_tf(index)
    wtf = weighted_tf(tf)
    dfi = df_idf(tf)
    tw = tfidf(wtf, dfi)
    lens = doc_lengths(tw)
    norm = normalize(tw, lens)
    f4 = lambda x: "0" if x == 0 else f"{x:.4f}"

    print(f"\nDataset: {len(DOCS)} documents, {sum(len(v) for v in tokens.values())} tokens, {len(terms)} terms")
    print("\nPOSITIONAL INDEX (term -> doc: positions, 1-based)")
    for term in terms:
        print(f"{term:<13}" + "; ".join(f"{d}: {', '.join(map(str, p))}" for d, p in index[term].items()))
    table("RAW TF", terms, DOCS, lambda t, d: str(tf[t][d]))
    table("WEIGHTED TF = 1 + log10(TF)", terms, DOCS, lambda t, d: f4(wtf[t][d]))
    print(f"\nDF and IDF = log10({len(DOCS)}/DF)")
    print(f"{'Term':<14}{'DF':>4}{'IDF':>9}")
    for term in terms:
        print(f"{term:<14}{dfi[term][0]:>4}{dfi[term][1]:>9.4f}")
    table("TF-IDF MATRIX", terms, DOCS, lambda t, d: f4(tw[t][d]))
    print("\nDOCUMENT VECTOR LENGTHS")
    for doc in DOCS:
        print(f"{doc:<5}{lens[doc]:.4f}")
    table("NORMALIZED TF-IDF MATRIX", terms, DOCS, lambda t, d: f4(norm[t][d]))
    print("\nself-test (normalized column lengths):",
          {d: round(math.sqrt(sum(norm[t][d] ** 2 for t in terms)), 6) for d in DOCS})

    p1, p2 = "machine learning", "data science"
    results, qv_rows, rows, phrases = {}, [], [], {}
    if all(w in dfi for w in p1.split() + p2.split()):
        m1, m2 = phrase_match(p1, index), phrase_match(p2, index)
        phrases = {p1: m1, p2: m2}
        n1, n2 = len(p1.split()), len(p2.split())

        def show_phrase(name, m, n):
            print(f"\nPhrase query: \"{name}\"")
            print(f"{'Matched doc':<13}{'Start positions':<18}Token ranges")
            for doc, starts in m.items():
                print(f"{doc:<13}{', '.join(map(str, starts)):<18}{', '.join(f'{s}-{s+n-1}' for s in starts)}")

        show_phrase(p1, m1, n1)
        show_phrase(p2, m2, n2)
        both = [d for d in m1 if d in m2]
        notb = [d for d in m1 if d not in m2]
        print(f"\nBoolean AND     \"{p1} AND {p2}\"      -> {', '.join(both)}")
        print(f"Boolean AND NOT \"{p1} AND NOT {p2}\"  -> {', '.join(notb)}")

        queries = {
            p1: (list(m1), p1.split()),
            p2: (list(m2), p2.split()),
            f"{p1} AND {p2}": (both, p1.split() + p2.split()),
            f"{p1} AND NOT {p2}": (notb, p1.split()),
        }
        for name, (matched, qt) in queries.items():
            qv, ql = query_vector(qt, dfi)
            ranked = rank(matched, qv, norm)
            results[name] = (qv, ql, ranked)
            print(f"\nSimilarity for query: \"{name}\"\nQuery vector length = {ql:.6f}")
            print(f"{'Query term':<12}{'WeightedTF':>11}{'Query TF-IDF':>14}{'Normalized':>12}")
            for term in qt:
                print(f"{term:<12}{1.0:>11.4f}{dfi[term][1]:>14.4f}{qv[term]:>12.4f}")
            print(f"{'Matched doc':<13}Similarity")
            for doc in sorted(matched, key=doc_key):
                print(f"{doc:<13}{dict(ranked)[doc]:.4f}")
            print("Ranking (highest first): " + " > ".join(d for d, _ in ranked))
            qv_rows.append([name, f"{ql:.6f}"] + [f"{t}={qv[t]:.4f}" for t in qt])
            rows += [[name, i, doc, f"{s:.4f}"] for i, (doc, s) in enumerate(ranked, 1)]

    return dict(index=index, tf=tf, wtf=wtf, dfi=dfi, tw=tw, lens=lens, norm=norm,
                phrases=phrases, results=results, qv_rows=qv_rows, rows=rows,
                terms=terms, tokens=tokens)


def show_custom(query, res):
    op, items, matches, matched, terms = resolve(query, res["index"])
    qv, ql = query_vector(terms, res["dfi"])
    ranked = rank(matched, qv, res["norm"])
    print(f"\nUSER QUERY: {query}")
    print(f"Mode: {op}")
    for (kind, words), m in zip(items, matches):
        print(f"{kind}: {' '.join(words)} -> {', '.join(m) if m else '(none)'}")
        for doc, starts in m.items():
            print(f"  {doc}: {', '.join(map(str, starts))}")
    if op in ("AND", "AND_NOT"):
        print(f"{op} result: {', '.join(matched) if matched else '(none)'}")
    print(f"Query vector length = {ql:.6f}")
    print(f"{'Query term':<12}{'Normalized':>12}")
    for term in terms:
        print(f"{term:<12}{qv[term]:>12.4f}")
    print(f"{'Matched doc':<13}Similarity")
    for doc in sorted(matched, key=doc_key):
        print(f"{doc:<13}{dict(ranked)[doc]:.4f}")
    print("Ranking (highest first): " + (" > ".join(d for d, _ in ranked) if ranked else "(none)"))


def save_files(r):
    os.makedirs("contracts", exist_ok=True)

    def save(name, header, rows):
        with open(f"contracts/{name}", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

    terms, f4 = r["terms"], lambda x: f"{x:.4f}"
    json.dump(r["index"], open("contracts/positional_index.json", "w", encoding="utf-8"), indent=1)
    save("raw_tf.csv", ["term"] + DOCS, [[x] + [r["tf"][x][d] for d in DOCS] for x in terms])
    save("weighted_tf.csv", ["term"] + DOCS, [[x] + [f4(r["wtf"][x][d]) for d in DOCS] for x in terms])
    save("df_idf.csv", ["term", "df", "idf"], [[x, r["dfi"][x][0], f4(r["dfi"][x][1])] for x in terms])
    save("tfidf.csv", ["term"] + DOCS, [[x] + [f4(r["tw"][x][d]) for d in DOCS] for x in terms])
    save("doc_lengths.csv", ["doc", "length"], [[d, f4(r["lens"][d])] for d in DOCS])
    save("normalized_tfidf.csv", ["term"] + DOCS, [[x] + [f4(r["norm"][x][d]) for d in DOCS] for x in terms])
    save("query_vectors.csv", ["query", "length", "weights..."], r["qv_rows"])
    save("results.csv", ["query", "rank", "doc", "similarity"], r["rows"])
    json.dump(r["phrases"], open("contracts/phrase_matches.json", "w", encoding="utf-8"), indent=1)


def arg_value(flag, args):
    return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None


if __name__ == "__main__":
    args = sys.argv[1:]
    folder = arg_value("--data", args)
    query = arg_value("--q", args)
    interactive = "--interactive" in args

    buf = io.StringIO()

    class Tee:
        def write(self, s):
            sys.__stdout__.write(s)
            buf.write(s)

        def flush(self):
            sys.__stdout__.flush()

    sys.stdout = Tee()
    res = run(folder)
    sys.stdout = sys.__stdout__

    os.makedirs("outputs", exist_ok=True)
    if folder:
        open(f"outputs/{os.path.basename(os.path.normpath(folder))}_output.txt", "w", encoding="utf-8").write(buf.getvalue())
    else:
        save_files(res)
        open("outputs/full_output.txt", "w", encoding="utf-8").write(buf.getvalue())

    if query:
        show_custom(query, res)
    if interactive:
        while True:
            text = input("Query (blank to exit): ").strip()
            if not text:
                break
            show_custom(text, res)
