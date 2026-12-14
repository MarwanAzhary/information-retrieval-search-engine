IR Project - Technology version
================================
Folder layout:
  src/          main.py, pipeline.py, parse_query.py, check.py, index_spark.py, gui.py
  data/         d1.txt ... d10.txt (official Technology dataset)
  data_example/ alpha.txt, beta.txt, gamma.txt (bonus: different domain/count/names)
  reference/    reference_technology.txt (official numbers, used by check.py)
  contracts/    output CSV/JSON files (created by main.py)
  outputs/      full_output.txt, checker_output.txt, user_query_output.txt, Spark proof
  report.md     report source
  make_report.py regenerates the PDF
  IR_Project_Final_Report_Technology.pdf is the hard-copy documentation

Indexing / query update:
  The project uses Positional Index only. There is no technique selector,
  and none is required any more. Query processing is implemented after the
  index and supports Term Search, Phrase Search, Boolean AND and AND NOT.

Run from this folder (Command Line is enough for every mandatory mark):
  RUN_SPARK.bat                              -> main.py with local Spark on this laptop
  RUN_SPARK.bat --q "machine learning"       -> Spark phrase query + ranking
  RUN_SPARK.bat --q "machine"                -> Spark term search + ranking
  RUN_SPARK.bat --q "machine learning AND NOT data science"
  RUN_SPARK.bat --interactive                -> keeps asking for queries; blank line exits
  RUN_SPARK.bat --data data_example          -> bonus: new dataset, no hardcoding
  RUN_SPARK_DEMO.bat                         -> one-click Spark proof + checker, stays open
  C:\Py312\python.exe src\check.py           -> ALL CHECKS PASSED expected
  C:\Py312\python.exe src\index_spark.py     -> standalone Spark positional index
  RUN_GUI.bat                                -> bonus GUI with local Spark (folder import, query, mode)
  python make_report.py                      -> rebuilds the PDF
  Plain "python src\main.py ..." also runs, but on this laptop it uses the sequential fallback.

Changing the dataset (Dataset Import + Dataset Flexibility):
  Each .txt file in the chosen folder is one document. The document name is the file name
  without .txt. No document names, counts, or results are hardcoded.

  A. Command line:
     RUN_SPARK.bat --data data              -> official 10-document Technology dataset
     RUN_SPARK.bat --data data_example      -> 3-document Health dataset, different names
     RUN_SPARK.bat --data my_folder         -> your own folder of .txt files

  B. GUI:
     Double-click RUN_GUI.bat, click Browse, choose any folder containing .txt files,
     click Load dataset, then type a query and click Run query. The summary shows the
     document count, token count, unique term count, and processed file names.

  C. Make a new dataset:
     Create a folder inside this project, for example my_folder, put any number of
     .txt files in it, and save each document as plain UTF-8 text with words separated
     by spaces. Then run it with --data my_folder or select it in the GUI. The program
     rebuilds DOCS, the positional index, TF, IDF, TF-IDF, similarity, and ranking from
     that folder. For a marked flexibility demo, use a different domain and a different
     document count/file names, e.g. data_example, then screenshot the result.

Spark requirement:
  Part A must use PySpark. main.py tries Spark first and only falls back to plain Python
  if pyspark/Java cannot start. The fallback line is:
    [Spark not available: ...] -> using sequential index
  The required first line is:
    Positional index built with: Apache Spark (local mode)
  On this laptop, plain "python" is Python 3.15 and fails Spark serialization with
  "when serializing function object" / PicklingError, then uses the fallback. For Spark
  proof, double-click RUN_SPARK_DEMO.bat, or run C:\Py312\python.exe with the same
  environment variables set in that batch file. Do not use the fallback screenshot
  as the Spark proof.
  Spark proof (text and/or screenshot) belongs in outputs/. If local Java fails, run the
  same code in Google Colab with Java 11/17 and pyspark==3.5.9 and screenshot the result.
  Spark_Colab.ipynb is a ready-to-run Colab notebook that does all of this automatically;
  it finds your project folder in MyDrive instead of assuming a fixed folder name.

What to submit:
  Hard-copy documentation is mandatory: print the PDF report (11 pages). It contains
  architecture, implementation, algorithms/formulas, execution instructions, sample
  outputs/results, and team contribution. Keep the sample output text files in outputs/
  and the CSV/JSON files in contracts/ as evidence. Team contribution is not on the
  cover sheet, but the report guide asks for it, so it is included in section 9.
  Bonus marks: dataset flexibility is in data_example/ and --data; the GUI bonus is
  src/gui.py. Screenshot the GUI and the Spark run into outputs/ to claim both marks.

Regenerate the report PDF after any report edit:
  python make_report.py   -> overwrites IR_Project_Final_Report_Technology.pdf
