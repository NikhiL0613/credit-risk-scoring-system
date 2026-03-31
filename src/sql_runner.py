"""
Credit Risk Scoring System - SQL Runner
=======================================
Executes SQL queries against the SQLite database.
"""

import sqlite3
import pandas as pd
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import DATABASE_PATH, SQL_DIR, OUTPUT_DIR


def run_sql_queries():
    """Execute all SQL queries and display results."""
    print(f"\n{'='*60}")
    print(f"  SQL QUERY EXECUTION")
    print(f"{'='*60}")

    conn = sqlite3.connect(DATABASE_PATH)

    sql_path = os.path.join(SQL_DIR, "queries.sql")
    with open(sql_path, "r") as f:
        sql_content = f.read()

    queries = []
    current_query = []
    current_comment = ""

    for line in sql_content.split("\n"):
        stripped = line.strip()
        if stripped.startswith("-- QUERY"):
            if current_query:
                queries.append((current_comment, "\n".join(current_query)))
                current_query = []
            current_comment = stripped.replace("-- ", "")
        elif stripped.startswith("--") or stripped == "":
            continue
        else:
            current_query.append(line)

    if current_query:
        queries.append((current_comment, "\n".join(current_query)))

    all_results = {}
    for title, query in queries:
        try:
            df = pd.read_sql_query(query, conn)
            all_results[title] = df
            print(f"\n  {title}")
            print(f"  {'-' * len(title)}")
            print(df.to_string(index=False, max_rows=10))
        except Exception as e:
            print(f"\n  {title}: ERROR - {e}")

    conn.close()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    summary_path = os.path.join(OUTPUT_DIR, "sql_query_results.txt")
    with open(summary_path, "w") as f:
        for title, df in all_results.items():
            f.write(f"\n{'='*60}\n{title}\n{'='*60}\n")
            f.write(df.to_string(index=False))
            f.write("\n\n")

    print(f"\n  All query results saved to {summary_path}")
    return all_results


if __name__ == "__main__":
    run_sql_queries()