# Information Storage and Retrieval – Project Report (Technology Version)

Dataset: 10 documents (d1–d10), 64 tokens, 27 distinct terms. Phrase queries: "machine learning", "data science".
Rules: lowercase, whitespace split, 1-based positions, no stemming / stop-word removal. N = 10.
Indexing technique: Positional Index only; no technique selector is offered or required. Query processing is applied after indexing and supports Term Search, Phrase Search, Boolean AND and Boolean AND NOT.

## 1. How the program works

1. **Part A – positional index (Spark, local mode).** `wholeTextFiles` reads every `.txt` file with its file name; `flatMap` turns every token into `(term, (doc, position))`; `groupByKey` + sort gives `term -> doc -> [positions]`. `src/index_spark.py` is the standalone Spark job; `src/main.py` runs the same job and compares it with a plain-Python cross-check.
2. **Part B.** From the index we compute raw TF, weighted TF, DF, IDF, TF-IDF, document lengths, the normalized matrix, phrase matches, Boolean results, query vectors, cosine similarity and ranking. Everything is printed in `outputs/full_output.txt` and saved as CSV/JSON in `contracts/`.
3. **User queries.** `src/parse_query.py` accepts one term, a phrase, and `AND` / `AND NOT`. Run with `--q "..."` for one query or `--interactive` for repeated queries.
4. `src/check.py` compares every table with the official reference (all PASS; largest difference 0.00005, which is only 4-decimal rounding).

## 2. Required explanations

**How positional information supports phrase queries.** A normal index only says *which* documents contain a word. The positional index also stores *where*. For "machine learning" we take every document containing "machine" and keep it only if "learning" appears at position + 1. In d5, machine is at 1, 3, 9 and learning at 2, 10, so only the starts 1 (positions 1–2) and 9 (positions 9–10) are phrases; the machine at position 3 is followed by "models", so it is rejected. In d3, "data" and "science" are at 1 and 2, so "data science" matches; in d2, "machine learning" is at 1–2 and "data" is at 4, so d2 matches only the first phrase.

**Relationship between DF and IDF, and why repeated terms affect TF.** IDF = log10(10/DF), so the more documents contain a term, the lower its IDF. "data" appears in 7 documents, so IDF = 0.1549 (it hardly separates documents); "science" appears in 3, so IDF = 0.5229; "analysis" appears in 1, so IDF = 1.0. Repeated terms raise TF: "machine" occurs 3 times in d5, so weighted TF = 1 + log10(3) = 1.4771 (not 3). Repetition makes a document more about the term, but the log keeps the gain from growing linearly, so one document cannot win just by repeating a word. The same happens for "cloud" in d9 (TF 2 → 1.3010, TF-IDF 0.9094).

**Purpose of TF-IDF and vector normalization.** TF-IDF gives high weight to terms that are frequent in a document but rare in the collection (e.g. "cloud" in d9 = 0.9094) and low weight to common terms (e.g. "data" in d8 = 0.2015). Normalization divides each weight by the document's vector length so every document vector has length 1. Without it, a long document (d8, length 2.0577) would get larger scores than a short one (d1, length 0.4257) only because it has more terms. After normalization the cosine measures direction (topic), not size, so the comparison is fair. This is why d1 ("machine learning" only) gets similarity exactly 1.0000 for the query "machine learning".

**How similarity scores rank documents.** The query vector (weighted TF 1 × collection IDF, then normalized) is multiplied term by term with each matched document's normalized vector and summed (cosine similarity). A higher value means the document's weight distribution is closer to the query's. Only the documents returned by the phrase/Boolean match are ranked. For "machine learning": d1 1.0000 > d5 0.3809 > d10 0.3072 > d2 0.2867 > d7 0.2730. d5 beats d10 even though both contain the phrase twice, because d5 is shorter (length 1.5526 vs 1.8031) and its weight on machine/learning is a larger share of its vector.

**Difference between AND and AND NOT.** AND is the intersection of the two phrase sets: {d1, d2, d5, d7, d10} ∩ {d3, d5, d8} = **d5**. AND NOT is the first set minus the second: {d1, d2, d5, d7, d10} − {d3, d5, d8} = **d1, d2, d7, d10**. d5 is removed because it also contains "data science"; d7 stays because it contains "machine learning" and no "data science". The AND NOT query vector uses only the first phrase's terms (machine, learning), so it equals the "machine learning" vector and its scores are the same: d1 1.0000 > d10 0.3072 > d2 0.2867 > d7 0.2730.

## 3. Final results

| Query | Matches | Ranking (similarity) |
|---|---|---|
| "machine learning" | d1, d2, d5, d7, d10 | d1 1.0000 > d5 0.3809 > d10 0.3072 > d2 0.2867 > d7 0.2730 |
| "data science" | d3, d5, d8 | d5 0.3513 > d3 0.3267 > d8 0.2715 |
| machine learning AND data science | d5 | d5 0.5113 |
| machine learning AND NOT data science | d1, d2, d7, d10 | d1 1.0000 > d10 0.3072 > d2 0.2867 > d7 0.2730 |

Checker output: all 9 checks PASS (`src/check.py`); largest numeric difference 0.00005 from the reference's 4-decimal rounding.

## 4. System architecture and execution

`data/` → `src/main.py` + Spark index → `src/pipeline.py` calculations → `contracts/` CSV/JSON and `outputs/full_output.txt` → `make_report.py` PDF. `src/check.py` verifies the tables against `reference/`.

Run from the project root (Command Line is enough for all mandatory marks):

```
python src/main.py
RUN_SPARK.bat
C:\Py312\python.exe src\check.py
RUN_SPARK.bat --q "machine learning"
RUN_SPARK.bat --q "machine learning AND data science"
RUN_SPARK.bat --q "machine learning AND NOT data science"
RUN_SPARK.bat --q "machine"
RUN_SPARK.bat --interactive
RUN_SPARK.bat --data data_example
C:\Py312\python.exe src\index_spark.py
RUN_GUI.bat
python make_report.py
```

`--q` accepts a single term, a phrase (two or more words, optionally quoted), and the Boolean operators `AND` and `AND NOT`. `--interactive` keeps asking for queries until a blank line. `Spark_Colab.ipynb` installs Java 17 + PySpark 3.5.9 in Google Colab, finds the uploaded project folder automatically, and runs the Spark index job as proof. Local Spark proof is saved in `outputs/spark_output.txt`, `outputs/spark_main_output.txt` and `outputs/spark_checker_output.txt`; sample outputs attached: `outputs/full_output.txt`, `outputs/checker_output.txt`, `outputs/user_query_output.txt`, `outputs/user_query_and_not_output.txt` and `outputs/dataset_example_output.txt`.

## 5. Dataset import and flexibility

The program discovers all `.txt` files in the chosen folder and derives the document names and N from the files found — no document names or results are hardcoded. `RUN_SPARK.bat --data data_example` processes a three-document Health dataset with different file names (`alpha.txt`, `beta.txt`, `gamma.txt`), proving the same code works for another domain and another document count. Any other folder of `.txt` files works the same way: each file becomes one document, and the document name is the file name without `.txt`. The checker is intentionally run only on the official Technology dataset. The bonus GUI (`src/gui.py`) offers folder Browse, Load dataset, query entry and mode selection, plus quick buttons for the official and Health example folders; CMD alone satisfies every mandatory requirement.

## 6. Team contribution

The Team Leader prepared the shared dataset, reference tables, query reader, main program and the report. M1 built the Spark positional index and raw TF; M2 computed weighted TF, DF/IDF and TF-IDF; M3 computed document lengths, normalization and query vectors; M4 implemented phrase and Boolean matching; M5 implemented cosine similarity, ranking and the automatic checker. Every member wrote and explained their own section.
