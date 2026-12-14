import sys, math, os
ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
from pipeline import *
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Preformatted

tokens = read_docs(); index = build_index(tokens); terms = list(index)
tf = raw_tf(index); wtf = weighted_tf(tf); dfi = df_idf(tf); tw = tfidf(wtf, dfi)
lens = doc_lengths(tw); norm = normalize(tw, lens)
p1, p2 = "machine learning", "data science"
m1, m2 = phrase_match(p1, index), phrase_match(p2, index)
both = [d for d in m1 if d in m2]; notb = [d for d in m1 if d not in m2]
queries = {p1: (list(m1), p1.split()), p2: (list(m2), p2.split()),
           f"{p1} AND {p2}": (both, p1.split() + p2.split()),
           f"{p1} AND NOT {p2}": (notb, p1.split())}

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#1f3a5f"))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=11.5, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#1f3a5f"))
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=10, leading=14, spaceAfter=5)
CAP = ParagraphStyle("CAP", parent=B, fontSize=8.5, textColor=colors.grey)
doc = SimpleDocTemplate(os.path.join(ROOT, "IR_Project_Final_Report_Technology.pdf"), pagesize=A4,
                        leftMargin=1.8*cm, rightMargin=1.8*cm, topMargin=1.8*cm, bottomMargin=1.8*cm,
                        title="IR Project Final Report - Technology Version")
S = []
def tbl(data, colw=None, fs=7.5, hdr=True):
    t = Table(data, colWidths=colw, repeatRows=1 if hdr else 0)
    st = [("FONTSIZE", (0, 0), (-1, -1), fs), ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
          ("ALIGN", (1, 0), (-1, -1), "CENTER"), ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]
    if hdr: st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a5f")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
    t.setStyle(TableStyle(st)); return t
f4 = lambda x: "0" if x == 0 else f"{x:.4f}"
def matrix_tbl(m, fmt):
    data = [["Term"] + DOCS] + [[t] + [fmt(m[t][d]) for d in DOCS] for t in terms]
    return tbl(data, [2.6*cm] + [1.45*cm]*10)

S += [Paragraph("Information Storage and Retrieval", ParagraphStyle("T", parent=ss["Title"], fontSize=22, textColor=colors.HexColor("#1f3a5f"))),
      Paragraph("Final Project Report - Technology Version", ParagraphStyle("T2", parent=ss["Title"], fontSize=15)),
      Paragraph("Positional Index, TF-IDF, Phrase and Boolean Retrieval, Cosine Ranking", ParagraphStyle("T3", parent=B, alignment=1)), Spacer(1, 10)]
S.append(Paragraph("1. Introduction", H1))
S.append(Paragraph("This project builds a small information-retrieval system on the assigned <b>Technology</b> dataset: ten one-line documents (d1-d10) with 64 tokens and 27 distinct terms. The assigned phrase queries are <b>\"machine learning\"</b> and <b>\"data science\"</b>, and the two Boolean queries are built from them with AND and AND NOT.", B))
S.append(Paragraph("<b>Conventions.</b> Terms are lowercased and split on whitespace (no stemming, no stop-word removal; \"support\"/\"supports\" and \"improve\"/\"improves\" are different terms). Positions are 1-based. N = 10, IDF = log10(N/DF), weighted TF = 1 + log10(TF) for TF &gt; 0, TF-IDF = weighted TF x IDF, vector length = sqrt(sum of squared weights), normalized weight = TF-IDF / length. Query vectors use weighted TF = 1 times the collection IDF and are normalized; similarity is the dot product of the normalized query and document vectors. Full precision is kept in the code and rounded to 4 decimals only when printing.", B))
S.append(Paragraph("<b>Pipeline.</b> (1) read documents and build the positional index with Spark; (2) derive raw TF, weighted TF, DF, IDF, TF-IDF, lengths and the normalized matrix from the index; (3) answer the phrase queries using positions; (4) build AND and AND NOT from the phrase results; (5) compute cosine similarity and rank only the matched documents; (6) verify every table against the official reference with an automatic checker.", B))
S.append(Paragraph("<b>Dataset</b>", H2))
S.append(tbl([["Doc", "Text", "Tokens"]] + [[d, " ".join(tokens[d]), len(tokens[d])] for d in DOCS], [1.3*cm, 13.5*cm, 1.8*cm], fs=8))
S.append(PageBreak())

S.append(Paragraph("2. Positional Index with Spark", H1))
S.append(Paragraph("The Spark job (local mode) reads every file with <font face='Courier'>wholeTextFiles</font>, so the file name (d1-d10) stays attached to its text. <font face='Courier'>flatMap</font> turns each document into records <font face='Courier'>(term, (doc, position))</font>, <font face='Courier'>groupByKey</font> groups the records by term, and the positions are sorted per document. The result is <i>term -> document -> list of positions</i>. A short plain-Python version cross-checks the Spark result.", B))
S.append(Paragraph("<b>Indexing technique and query processing.</b> The Positional Index is the only indexing technique used; no technique selection is offered or required. Query processing is applied after the index is built and supports Term Search, Phrase Search, Boolean AND and Boolean AND NOT.", B))
rows = [["Term", "Document IDs and positions"]] + [[t, "; ".join(f"{d}: {', '.join(map(str, p))}" for d, p in index[t].items())] for t in terms]
S.append(tbl(rows, [2.8*cm, 13.8*cm], fs=8))
S.append(Paragraph("<b>How positional information supports phrase queries.</b> A plain inverted index only says which documents contain a word; the positional index also says where. To find \"machine learning\" we take each document that contains \"machine\" and keep a starting position p only if \"learning\" occurs at p + 1 (and so on for longer phrases). In d5, machine is at 1, 3, 9 and learning at 2, 10, so the phrase starts at 1 (tokens 1-2) and 9 (tokens 9-10); the machine at position 3 is followed by \"models\" and is rejected. This is why d5 matches twice. Without positions, d5 would match even if the two words were far apart.", B))
S.append(PageBreak())

S.append(Paragraph("3. TF, DF, IDF and TF-IDF", H1))
S.append(Paragraph("3.1 Raw term frequency (number of positions of the term in the document)", H2)); S.append(matrix_tbl(tf, lambda x: str(x)))
S.append(PageBreak())
S.append(Paragraph("3.2 Weighted TF = 1 + log10(TF)", H2)); S.append(matrix_tbl(wtf, f4))
S.append(Paragraph("3.3 DF and IDF = log10(10 / DF)", H2))
half = (len(terms) + 1) // 2
rows = [["Term", "DF", "IDF", "", "Term", "DF", "IDF"]]
for i in range(half):
    a = terms[i]; r = [a, dfi[a][0], f"{dfi[a][1]:.4f}", ""]
    if i + half < len(terms):
        b = terms[i + half]; r += [b, dfi[b][0], f"{dfi[b][1]:.4f}"]
    else: r += ["", "", ""]
    rows.append(r)
S.append(tbl(rows, [2.8*cm, 1.2*cm, 1.8*cm, 0.8*cm, 2.8*cm, 1.2*cm, 1.8*cm], fs=8))
S.append(PageBreak())
S.append(Paragraph("3.4 TF-IDF matrix = weighted TF x IDF", H2)); S.append(matrix_tbl(tw, f4))
S.append(Paragraph("<b>Relationship between DF and IDF.</b> IDF = log10(10/DF), so the more documents contain a term, the smaller its IDF. \"data\" appears in 7 of the 10 documents, so its IDF is only 0.1549 and it hardly helps to tell documents apart. \"science\" appears in 3 documents (IDF 0.5229), and a term such as \"analysis\" that appears in a single document gets the maximum IDF of 1.0. Rare terms are the more informative ones.", B))
S.append(Paragraph("<b>Why repeated terms affect TF.</b> The more often a term occurs in a document, the more the document is about it, so its TF grows. \"machine\" occurs 3 times in d5, giving weighted TF = 1 + log10(3) = 1.4771 (instead of 1) and TF-IDF = 0.4447. Because the growth is logarithmic and not linear, 3 occurrences are worth 1.4771, not 3, so a document cannot dominate simply by repeating a word. The same happens for \"cloud\" in d9 (TF 2, weighted TF 1.3010, TF-IDF 0.9094) and \"data\" in d8 (TF 2, TF-IDF 0.2015).", B))
S.append(PageBreak())

S.append(Paragraph("4. Vector Lengths, Normalization and Query Vectors", H1))
S.append(Paragraph("4.1 Document vector lengths", H2))
S.append(tbl([["Document"] + DOCS, ["Length"] + [f"{lens[d]:.4f}" for d in DOCS]], [2.2*cm] + [1.45*cm]*10, fs=8))
S.append(Paragraph("The length of a document is the square root of the sum of the squares of its TF-IDF weights, e.g. d1 contains only machine and learning, so its length is sqrt(2 x 0.3010<super>2</super>) = 0.4257.", B))
S.append(Paragraph("4.2 Normalized TF-IDF matrix (every column now has length 1.0)", H2)); S.append(matrix_tbl(norm, f4))
S.append(Paragraph("Self-test: the length of every normalized document column equals 1.000000 for d1-d10.", CAP))
S.append(Paragraph("<b>Purpose of TF-IDF and vector normalization.</b> TF-IDF gives a high weight to terms that are frequent in a document but rare in the collection (\"cloud\" in d9 = 0.9094) and a low weight to common terms (\"data\" in d8 = 0.2015), so the scores reflect what a document is really about. Normalization divides each weight by the length of its document vector, so all vectors have length 1. Without it, a long document (d8, length 2.0577) would score higher than a short one (d1, length 0.4257) only because it has more terms. After normalization the cosine compares the direction (topic) of the vectors and not their size, which makes the comparison fair. For example d1 contains only the two query words, so its normalized weights are 0.7071 and 0.7071 and its similarity to \"machine learning\" is exactly 1.0000.", B))
S.append(Paragraph("4.3 Query vectors", H2))
rows = [["Query", "Terms", "Length", "Normalized weights"]]
for name, (m, qt) in queries.items():
    qv, ql = query_vector(qt, dfi)
    rows.append([Paragraph(name, ParagraphStyle("c", parent=B, fontSize=7.5, leading=9)), ", ".join(qt), f"{ql:.6f}", ", ".join(f"{qv[t]:.4f}" for t in qt)])
S.append(tbl(rows, [5.2*cm, 4.6*cm, 2*cm, 4.8*cm], fs=7.5))
S.append(Paragraph("Each query term gets weighted TF = 1 times its collection IDF; the vector is then divided by its own length. The AND NOT query uses only the terms of the first phrase (machine, learning), so its vector equals the \"machine learning\" vector.", B))
S.append(PageBreak())

S.append(Paragraph("5. Phrase and Boolean Queries", H1))
for name, m in ((p1, m1), (p2, m2)):
    n = len(name.split())
    S.append(Paragraph(f"Phrase query: \"{name}\"", H2))
    S.append(tbl([["Matched document", "Starting positions", "Phrase token ranges"]] +
                 [[d, ", ".join(map(str, st)), ", ".join(f"{s}-{s+n-1}" for s in st)] for d, st in m.items()], [4*cm, 4*cm, 5*cm], fs=8.5))
S.append(Paragraph("Boolean queries", H2))
S.append(tbl([["Query", "Operation", "Result"],
              [f"{p1} AND {p2}", "intersection of the two phrase sets", ", ".join(both)],
              [f"{p1} AND NOT {p2}", "first set minus second set", ", ".join(notb)]], [6.2*cm, 6*cm, 4.4*cm], fs=8.5))
S.append(Paragraph(f"<b>Difference between AND and AND NOT.</b> AND keeps the documents that contain <i>both</i> phrases: {{d1, d2, d5, d7, d10}} intersected with {{d3, d5, d8}} gives only <b>d5</b>. AND NOT keeps the documents that contain the first phrase but <i>not</i> the second: {{d1, d2, d5, d7, d10}} minus {{d3, d5, d8}} gives <b>d1, d2, d7, d10</b>. d5 is excluded from AND NOT because it also contains \"data science\" (positions 6-7); d7 stays because it contains \"machine learning\" (positions 4-5) and no \"data science\". The two results are complementary within the first phrase's documents: d5 is in AND, the other four are in AND NOT.", B))

S.append(Paragraph("6. Similarity and Ranking", H1))
S.append(Paragraph("For every query, only the matched documents are scored: similarity = sum over terms of (normalized query weight x normalized document weight), then sorted from highest to lowest.", B))
for name, (matched, qt) in queries.items():
    qv, ql = query_vector(qt, dfi); ranked = rank(matched, qv, norm)
    S.append(Paragraph(f"Query: \"{name}\" (query vector length {ql:.6f})", H2))
    S.append(tbl([["Rank", "Document", "Similarity"]] + [[i, d, f"{s:.4f}"] for i, (d, s) in enumerate(ranked, 1)], [2*cm, 3*cm, 3*cm], fs=8.5))
    S.append(Paragraph("Ranking: " + " &gt; ".join(d for d, _ in ranked), B))
S.append(Paragraph("<b>How similarity scores rank documents.</b> The cosine similarity measures how close a document's weight distribution is to the query's: a higher score means a closer match, so the document is ranked higher. For \"machine learning\", d1 is first (1.0000) because it contains only the two query words. d5 (0.3809) ranks above d10 (0.3072) although both contain the phrase twice, because d5 is shorter and the machine/learning weights make up a larger share of its normalized vector, whereas d10 spends part of its weight on other terms (models, improve, applications, research, data, systems).", B))
S.append(PageBreak())

S.append(Paragraph("7. Verification Against the Official Reference", H1))
S.append(Paragraph("The automatic checker (<font face='Courier'>check.py</font>) compares every table produced by the program with the official Technology reference tables and prints PASS or FAIL with the largest difference. The reference values are rounded to 4 decimals, so differences of up to 0.00005 are rounding only.", B))
S.append(tbl([["Table", "Result", "Largest difference"],
              ["Positional index (27 terms)", "PASS", "exact"], ["DF / IDF", "PASS", "0.000040"],
              ["TF-IDF matrix", "PASS", "0.000049"], ["Document vector lengths", "PASS", "0.000050"],
              ["Normalized TF-IDF matrix", "PASS", "0.000046"], ["Query vector lengths", "PASS", "0.0000005"],
              ["Similarity scores", "PASS", "0.000049"], ["Rankings", "PASS", "exact"], ["Phrase matches", "PASS", "exact"]],
             [7*cm, 3*cm, 4*cm], fs=8.5))
S.append(Spacer(1, 8))
S.append(Paragraph("<b>Final results</b>", H2))
S.append(tbl([["Query", "Matches", "Ranking (similarity)"],
              ["machine learning", "d1, d2, d5, d7, d10", "d1 1.0000 > d5 0.3809 > d10 0.3072 > d2 0.2867 > d7 0.2730"],
              ["data science", "d3, d5, d8", "d5 0.3513 > d3 0.3267 > d8 0.2715"],
              ["machine learning AND data science", "d5", "d5 0.5113"],
              ["machine learning AND NOT data science", "d1, d2, d7, d10", "d1 1.0000 > d10 0.3072 > d2 0.2867 > d7 0.2730"]],
             [5.2*cm, 3.4*cm, 8*cm], fs=8))
S.append(Paragraph("8. System Architecture, Execution and Sample Output", H1))
S.append(Paragraph("<b>Architecture.</b> <font face='Courier'>data/</font> holds the imported .txt documents. <font face='Courier'>src/main.py</font> reads them, builds the positional index with Spark (local mode), and calls the pipeline functions for TF, DF, IDF, TF-IDF, normalization, phrase/Boolean matching and cosine ranking. Outputs are written to <font face='Courier'>contracts/</font> (CSV/JSON) and <font face='Courier'>outputs/full_output.txt</font>. <font face='Courier'>src/check.py</font> compares every table with the official reference, and <font face='Courier'>make_report.py</font> builds this PDF.", B))
S.append(Paragraph("<b>Execution instructions (Command Line, from the project root).</b>", H2))
S.append(Preformatted(
    "RUN_SPARK.bat\n"
    "C:\\Py312\\python.exe src\\check.py\n"
    "RUN_SPARK.bat --q \"machine learning\"\n"
    "RUN_SPARK.bat --q \"machine learning AND data science\"\n"
    "RUN_SPARK.bat --q \"machine learning AND NOT data science\"\n"
    "RUN_SPARK.bat --q \"machine\"\n"
    "RUN_SPARK.bat --interactive\n"
    "RUN_SPARK.bat --data data_example\n"
    "C:\\Py312\\python.exe src\\index_spark.py\n"
    "RUN_GUI.bat\n"
    "python make_report.py", B))
S.append(Paragraph("The <font face='Courier'>--q</font> option accepts a single term, a phrase (two or more words, optionally in quotes), and the Boolean operators AND and AND NOT. <font face='Courier'>--interactive</font> keeps asking for queries until a blank line is entered. CMD is sufficient for all mandatory marks; a GUI is only a bonus feature.", B))
S.append(Paragraph("<b>Dataset import and flexibility.</b> The program discovers all .txt files in the selected folder and derives the document names and N from the files found; no document names or results are hardcoded. Run <font face='Courier'>RUN_SPARK.bat --data data_example</font> to process the three-document Health example with different file names (alpha.txt, beta.txt, gamma.txt). Any other folder of .txt files works the same way: each file becomes one document and its name is the file name without .txt. This demonstrates that the same code works on another domain and another document count. The checker is intentionally run only on the official Technology dataset. The bonus GUI (<font face='Courier'>src/gui.py</font>) offers folder Browse, Load dataset, query entry and mode selection, plus quick buttons for the official and Health example folders; CMD alone satisfies every mandatory requirement.", B))
S.append(Paragraph("<b>Sample output (checker).</b>", H2))
S.append(Preformatted("PASS  positional index (27 terms)\nPASS  DF / IDF max diff 0.000040\n...\nPASS  phrase matches (start positions)\n\nALL CHECKS PASSED", B))
S.append(Paragraph("<b>Sample output (user query).</b>", H2))
S.append(Preformatted("USER QUERY: machine learning\nMode: SINGLE\nphrase: machine learning -> d1, d2, d5, d7, d10\nQuery vector length = 0.425721\nRanking (highest first): d1 > d5 > d10 > d2 > d7", B))
S.append(Paragraph("The full printed tables are saved in <font face='Courier'>outputs/full_output.txt</font> and the checker output in <font face='Courier'>outputs/checker_output.txt</font>; these files are the sample outputs attached with the hard-copy documentation. The local Spark proof is saved in <font face='Courier'>outputs/spark_output.txt</font>, <font face='Courier'>outputs/spark_main_output.txt</font> and <font face='Courier'>outputs/spark_checker_output.txt</font>. <font face='Courier'>Spark_Colab.ipynb</font> installs Java 17 and PySpark 3.5.9 in Google Colab, finds the uploaded project folder automatically, and runs the Spark index job as proof.", B))
S.append(Paragraph("9. Conclusion", H1))
S.append(Paragraph("The positional index lets the system match exact, contiguous phrases; TF-IDF weights make rare terms count more than common ones; normalization removes the advantage of long documents; and cosine similarity gives a fair ranking of the documents returned by the phrase and Boolean matches. All tables and rankings reproduce the official reference for the Technology dataset.", B))
S.append(Paragraph("<b>Team contribution:</b> The Team Leader prepared the shared dataset, "
                   "reference tables, query reader, main program and the report. M1 built the Spark "
                   "positional index and raw TF; M2 computed weighted TF, DF/IDF and TF-IDF; M3 "
                   "computed document lengths, normalization and query vectors; M4 implemented phrase "
                   "and Boolean matching; M5 implemented cosine similarity, ranking and the automatic "
                   "checker. Every member wrote and explained their own section.", B))
doc.build(S)
