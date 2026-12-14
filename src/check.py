import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from main import *


def sections(path="reference/reference_technology.txt"):
    out, cur = {}, None
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("## "):
            cur = line[3:]
            out[cur] = []
        elif line.strip():
            out[cur].append(line)
    return out


def matrix(lines):
    m = {}
    for line in lines:
        p = line.split()
        m[p[0]] = [float(x) for x in p[1:]]
    return m


TOL = 0.00015


def maxdiff(ours, ref, key_rows):
    return max(abs(ours[t][i] - ref[t][i]) for t in key_rows for i in range(len(ours[t])))


if __name__ == "__main__":
    with contextlib.redirect_stdout(io.StringIO()):
        r = run()
    ref = sections()
    ok_all = True

    def report(name, ok, extra=""):
        global ok_all
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'}  {name} {extra}")

    terms = r["terms"]
    ref_idx = {l.split()[0]: l.split(" ", 1)[1] for l in ref["INDEX"]}
    ours_idx = {t: "; ".join(f"{d}: {', '.join(map(str, p))}" for d, p in r["index"][t].items()) for t in terms}
    report("positional index", ours_idx == ref_idx, f"({len(terms)} terms)")

    d = max(max(abs(r["dfi"][l.split()[0]][1] - float(l.split()[2])) for l in ref["DFIDF"]), 0)
    dfok = all(r["dfi"][l.split()[0]][0] == int(l.split()[1]) for l in ref["DFIDF"])
    report("DF / IDF", dfok and d < TOL, f"max diff {d:.6f}")

    rt = matrix(ref["TFIDF"])
    ot = {t: [r["tw"][t][x] for x in DOCS] for t in terms}
    d = maxdiff(ot, rt, terms)
    report("TF-IDF matrix", d < TOL, f"max diff {d:.6f}")

    d = max(abs(r["lens"][l.split()[0]] - float(l.split()[1])) for l in ref["LENGTHS"])
    report("document vector lengths", d < TOL, f"max diff {d:.6f}")

    rn = matrix(ref["NORM"])
    on = {t: [r["norm"][t][x] for x in DOCS] for t in terms}
    d = maxdiff(on, rn, terms)
    report("normalized TF-IDF matrix", d < TOL, f"max diff {d:.6f}")

    ql = {l.rsplit(" ", 1)[0]: float(l.rsplit(" ", 1)[1]) for l in ref["QUERYLEN"]}
    d = max(abs(r["results"][q][1] - v) for q, v in ql.items())
    report("query vector lengths", d < 0.00001, f"max diff {d:.8f}")

    d, rk_ok, ph_ok = 0, True, True
    for line in ref["SIM"]:
        q, rest = line.split("|", 1)
        sims = dict(r["results"][q][2])
        refs = {x.split()[0]: float(x.split()[1]) for x in rest.split("|")}
        rk_ok &= set(sims) == set(refs)
        d = max(d, max(abs(sims[k] - v) for k, v in refs.items()))
    report("similarity scores", rk_ok and d < TOL, f"max diff {d:.6f}")

    for line in ref["RANK"]:
        q, rest = line.split("|")
        rk_ok &= [x for x, _ in r["results"][q][2]] == rest.split()
    report("rankings", rk_ok)

    for line in ref["PHRASE"]:
        q, rest = line.split("|")
        ours = "; ".join(f"{k}: {', '.join(map(str, v))}" for k, v in r["phrases"][q].items())
        ph_ok &= ours == rest
    report("phrase matches (start positions)", ph_ok)

    print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECKS FAILED")
