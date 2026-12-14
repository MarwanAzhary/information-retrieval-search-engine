import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
from pipeline import doc_key
from pyspark.sql import SparkSession

folder = sys.argv[1] if len(sys.argv) > 1 else "data"
spark = SparkSession.builder.master("local[*]").appName("PositionalIndex").getOrCreate()
sc = spark.sparkContext
docs = sc.wholeTextFiles(os.path.abspath(folder).replace("\\", "/") + "/*.txt")


def to_records(pair):
    path, text = pair
    doc = os.path.basename(path).rsplit(".", 1)[0]
    for pos, tok in enumerate(text.strip().lower().split(), 1):
        yield (tok, (doc, pos))


index = (docs.flatMap(to_records)
              .groupByKey()
              .mapValues(sorted)
              .collect())

result = {}
for term, pairs in sorted(index):
    per_doc = {}
    for doc, pos in pairs:
        per_doc.setdefault(doc, []).append(pos)
    result[term] = dict(sorted(per_doc.items(), key=lambda kv: doc_key(kv[0])))

for term, docs_ in result.items():
    print(term + ": " + "; ".join(f"{d}: {p}" for d, p in docs_.items()))
json.dump(result, open("contracts/positional_index_spark.json", "w", encoding="utf-8"), indent=1)
spark.stop()
