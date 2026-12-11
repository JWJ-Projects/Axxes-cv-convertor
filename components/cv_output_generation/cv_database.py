"""Publish generated PDFs and store their metadata in SQLite."""
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile
import sqlite3

from .schemas import CommercialCV

OUTPUT_DIRECTORY = Path(__file__).resolve().parent / "output"
DB_PATH = OUTPUT_DIRECTORY / "db.sqlite"

def initialise_database():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=30)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS Metadata (
            file_path TEXT PRIMARY KEY,
            applicant_name TEXT NOT NULL,
            job_title TEXT NOT NULL,
            timestamps TEXT NOT NULL
        )
    """)
    connection.close()
    return

def save_cv_metadata(cv: CommercialCV, pdf_path: Path):
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Generated PDF not found: {pdf_path}")
    personal = cv.personal_information
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=30)
    try:
        with connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS Metadata (
                    file_path TEXT PRIMARY KEY,
                    applicant_name TEXT NOT NULL,
                    job_title TEXT NOT NULL,
                    timestamps TEXT NOT NULL
                )
            """)
            connection.execute("BEGIN IMMEDIATE")
            published_path = OUTPUT_DIRECTORY / pdf_path.name
            if pdf_path.resolve() != published_path.resolve():
                temporary_path = published_path.with_suffix(".tmp")
                copyfile(pdf_path, temporary_path)
                temporary_path.replace(published_path)
            connection.execute("""
                INSERT INTO Metadata (file_path, applicant_name, job_title, timestamps)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(file_path) DO UPDATE SET
                    applicant_name = excluded.applicant_name,
                    job_title = excluded.job_title,
                    timestamps = excluded.timestamps
            """, (pdf_path.name, personal.name, personal.current_occupation,
                  datetime.now(timezone.utc).isoformat(timespec="seconds")))
    finally:
        connection.close()
