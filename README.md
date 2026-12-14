# Information Retrieval Search Engine

A Python information retrieval project that builds an inverted index over a document collection and supports ranked/boolean/phrase search, with a simple GUI and Spark-based indexing.

## Features
- Document ingestion and preprocessing pipeline
- Inverted index construction (including Spark indexing script)
- Boolean AND / phrase query support
- TF-IDF weighting and ranking outputs (contracts/artifacts included)
- Desktop GUI for running searches
- Batch scripts for common runs (GUI, AND query, phrase query, Spark demo)

## Project structure
- `src/` — core pipeline, indexing, parsing, and GUI code
- `data/` / `data_example/` — document collections
- `contracts/` — generated index/weight artifacts (DF-IDF, doc lengths, normalized TF-IDF)
- `outputs/` — query/index outputs
- `RUN_*.bat` — quick run scripts (Windows)
- `Spark_Colab.ipynb` — Spark/Colab notebook
- `IR_Project_Final_Report_Technology.pdf` / `report.md` — project report

## Run (Windows)
```bat
RUN_GUI.bat
```
Or run specific query modes with the provided `RUN_*.bat` scripts.

## Notes
See `README.txt` and `TEAM_QUICKSTART.txt` for the original project run instructions.
