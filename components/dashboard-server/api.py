# from lastcomponent import get_output_data
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
from pathlib import Path
import time, os, sqlite3, json
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CV_INPUT_DIRECTORY = PROJECT_ROOT / "components" / "vlm_core_data_extraction" / "assets" / "original_cvs"
# unimplemented!! CV_OUTPUT_DIRECTORY = PROJECT_ROOT / "components" / "cv_output_generation" / ""
DB_PATH = PROJECT_ROOT / "components" / "cv_output_generation" / "output" / "db.sqlite"
app = FastAPI()

@app.get("/cvs") # ONLY METADATA
def get_cvs():
    all_metadata = []
    query = "SELECT * FROM Metadata"
    response = read_db(query)
    for cv in response:
        file_path, applicant_name, job_title, timestamps = cv
        metadata = {
            "file_path": file_path,
            "applicant_name": applicant_name,
            "job_title": job_title,
            "timestamps": timestamps
        }
        all_metadata.append(metadata)
    return json.dumps(all_metadata)

@app.get("/cvs/{cv_id}") # FULL DOCUMENT
def get_cv_by_id(cv_id: str):
    path = CV_OUTPUT_DIRECTORY / cv_id
    return FileResponse(path)

@app.post("/cvs")
async def upload_cv(file: UploadFile):
    filename = time.asctime() + ".pdf"
    content = await file.read()
    with open(CV_INPUT_DIRECTORY / filename, "wb") as opened_file:
        opened_file.write(content)
    return

def read_db(query):
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()
    response = cursor.execute(query)
    connection.close()
    return response.fetchall()