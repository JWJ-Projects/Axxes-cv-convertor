# from lastcomponent import get_output_data
from fastapi import FastAPI, UploadFile, Request
from swagger_ui import api_doc
from fastapi.responses import Response, FileResponse, JSONResponse
from pathlib import Path
import multiprocessing as mp
from threading import Lock
import uuid
import time, os, sqlite3, json, dotenv, hmac, PyPDF2, re
from PyPDF2.errors import PyPdfError
from main_handler import run_pipeline
from components.cv_output_generation.cv_database import initialise_database
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CV_INPUT_DIRECTORY = PROJECT_ROOT / "components" / "vlm_core_data_extraction" / "assets" / "original_cvs"
CV_OUTPUT_DIRECTORY = PROJECT_ROOT / "components" / "cv_output_generation" / "output"
DB_PATH = CV_OUTPUT_DIRECTORY / "db.sqlite"
MAX_UPLOAD_SIZE = 100 * 1000 # 100 kB
MAX_RUNNING_PROCESSES = 1
MAX_UPLOAD_PAGE_NUM = 3
initialise_database()
TOKEN_NAMES = {
    "user": "API_USER_TOKEN",
    "publisher": "API_PUBLISHER_TOKEN",
    "administrator": "API_ADMINISTRATOR_TOKEN",
}
VALID_OUTPUT_FORMATS = ("pdf", "json")
app = FastAPI(openapi_url=None)
ctx = mp.get_context("spawn")
jobs_lock = Lock()
jobs = {}
dotenv.load_dotenv(PROJECT_ROOT / ".env")
api_doc(
    app, 
    config_path=PROJECT_ROOT / "components" / "dashboard_server" / "open_api_spec.yaml", 
    url_prefix='/doc', 
    title='API doc'
    ) 
"""Info:
Set the following tokens in .env before using the api:
- API_USER_TOKEN
- API_PUBLISHER_TOKEN
- API_ADMINISTRATOR_TOKEN
"""

class FileSizeError(Exception):
    def __init__(self):
        self.message = "File size is too large!"
        self.status_code = 413
        return
class FilePageCountError(Exception):
    def __init__(self):
        self.message = "File has too many pages!"
        self.status_code = 413
        return

@app.get("/output_cvs") # ONLY METADATA
async def output_get_cvs(request: Request):
    headers = request.headers
    if not authorize_request("user", headers):
        return Response("The required access token was invalid or missing!", status_code=403)
    all_metadata = []
    query = "SELECT * FROM Metadata"
    try:
        response = access_db(query)
    except Exception:
        return Response("Connection with the database has failed!", status_code=500)
    for cv in response:
        file_path, applicant_name, job_title, timestamps = cv
        metadata = {
            "file_path": file_path,
            "applicant_name": applicant_name,
            "job_title": job_title,
            "timestamps": timestamps
        }
        all_metadata.append(metadata)
    return JSONResponse(all_metadata, status_code=200)

@app.get("/input_cvs")
def get_input_cvs(request: Request):
    headers = request.headers
    if not authorize_request("user", headers):
        return Response("The required access token was invalid or missing!", status_code=403)
    input_cvs = os.listdir(CV_INPUT_DIRECTORY)
    return JSONResponse(input_cvs, 200)

@app.post("/input_cvs")
async def upload_cv(file: UploadFile, request: Request):
    headers = request.headers
    if not authorize_request("publisher", headers):
        return Response("The required access token was invalid or missing!", status_code=403)
    try:
        if file.size > MAX_UPLOAD_SIZE:
            raise FileSizeError
        readpdf = PyPDF2.PdfReader(file.file)
        totalpages = len(readpdf.pages)
        if totalpages > MAX_UPLOAD_PAGE_NUM:
            raise FilePageCountError
        filename = str(time.time_ns()) + ".pdf"
        await file.seek(0)
        content = await file.read()
        with open(CV_INPUT_DIRECTORY / filename, "wb") as opened_file:
            opened_file.write(content)
    except PyPdfError:
        return Response(f"The uploaded file could not be read!", status_code=422)
    except FileSizeError:
        return Response(f"The uploaded file exceeds the maximum of {MAX_UPLOAD_SIZE / 1000} kB", status_code=413)
    except FilePageCountError:
        return Response(f"The uploaded file exceeds the maximum of {MAX_UPLOAD_PAGE_NUM} pages", status_code=413)
    except Exception:
        return Response("Upload failed!", status_code=500)
    return Response(f"{CV_INPUT_DIRECTORY / filename} has been uploaded succesfully", status_code=201)

@app.post("/input_cvs/{cv_id}")
def transform_cv(cv_id: str, request: Request, extract: bool = False):
    headers = request.headers
    if not authorize_request("publisher", headers):
        return Response("The required access token was invalid or missing!", status_code=403)
    if validate_filename(cv_id) is not None:
        return Response("Passed cv_id must be the plain filename only! No separators or absolute paths", status_code=422)
    
    number_of_existing_processes = 0
    for existing_process in jobs.values():
        if existing_process.is_alive():
            number_of_existing_processes += 1
    if number_of_existing_processes > MAX_RUNNING_PROCESSES:
        return Response(f"{number_of_existing_processes} are already running! Wait for them to finish first", status_code=429)
    job_id = str(uuid.uuid4())
    input_path = (CV_INPUT_DIRECTORY / cv_id).resolve()
    if input_path.parent != CV_INPUT_DIRECTORY.resolve():
        return Response("Passed cv_id must be the plain filename only! No separators or absolute paths", status_code=422)
    if not input_path.is_file():
        return Response(f"The request CV ({input_path}) doesn't exist!", status_code=404)
    output_path = PROJECT_ROOT / "outputs" / job_id / Path(cv_id).with_suffix(".json")
    started_event = ctx.Event()
    process = ctx.Process(
        target=run_pipeline,
        kwargs={
            "input_path": input_path,
            "output_path": output_path,
            "event": started_event,
            "extract": extract
        }
    )
    with jobs_lock:
       running = sum(p.is_alive() for p in jobs.values())

       if running >= MAX_RUNNING_PROCESSES:
           return Response(
               "A pipeline is already running. Try again later.",
               status_code=429,
           )

       process.start()
       jobs[job_id] = process
    
    if not started_event.wait(timeout=10):
       if process.is_alive():
           process.terminate()
       process.join()

       with jobs_lock:
           jobs.pop(job_id, None)

       return Response("Pipeline failed to start", status_code=503)
    return JSONResponse({
        "job_id": job_id,
        "status": "started",
        "pid": process.pid
    }, status_code = 202)

@app.get("/jobs/{job_id}")
async def get_pipeline(job_id: str, request: Request, format: str = "pdf"):
    headers = request.headers
    if not authorize_request("publisher", headers):
        return Response("The required access token was invalid or missing!", status_code=403)
    if format not in VALID_OUTPUT_FORMATS:
        return Response(f"The format {format} is not valid!", status_code=422)
    
    process = jobs.get(job_id)

    if process is None:
        return Response("Job not found", status_code=404)

    if process.is_alive():
        return JSONResponse(
            status_code=202,
            content={"status": "running"}
        )

    process.join()

    if process.exitcode != 0:
        return Response("Pipeline failed", status_code=500)

    path = (PROJECT_ROOT / "outputs" / job_id)
    child_file = None
    if not path.is_dir():
        return Response(f"Result file missing: {path}", status_code=500)
    for file_candidate in os.listdir(path):
        suffix = Path(file_candidate).suffix
        if "." + format == suffix:
            child_file = path / file_candidate
            break
    if child_file is None:
        return Response(f"Result file missing: {path}", status_code=500)
    path = child_file
    if not path.is_file():
        return Response(f"Result file missing: {path}", status_code=500)

    return FileResponse(
        path=path,
        media_type=f"application/{format}"
    )

@app.delete("/input_cvs")
def delete_input_cvs(request: Request):
    headers = request.headers
    if not authorize_request("administrator", headers):
        return Response("The required access token was invalid or missing!", status_code=403)
    amount_of_files = len(os.listdir(CV_INPUT_DIRECTORY))
    for file in os.listdir(CV_INPUT_DIRECTORY):
        os.remove(CV_INPUT_DIRECTORY / file)
    return Response(f"{amount_of_files} have succesfully been deleted", status_code=200)

@app.delete("/output_cvs")
def delete_output_cvs(request: Request):
    headers = request.headers
    query = "DELETE FROM Metadata"
    if not authorize_request("administrator", headers):
        return Response("The required access token was invalid or missing!", status_code=403)
    try:
        amount_of_files = 0
        for file in os.listdir(CV_OUTPUT_DIRECTORY):
            if Path(file).suffix == ".pdf":
                os.remove(CV_OUTPUT_DIRECTORY / file)
                amount_of_files += 1
        access_db(query)
    except Exception:
        return Response("Deletion failed!", status_code=500)
    return Response(f"{amount_of_files} have succesfully been deleted", status_code=200)

def access_db(query):
    connection = sqlite3.connect(DB_PATH)
    try:
        cursor = connection.cursor()
        response = cursor.execute(query)
        output = response.fetchall()
        connection.commit()
    finally:
        connection.close()
    return output

def authorize_request(level: str, headers: dict) -> bool:
    name = TOKEN_NAMES.get(level.lower().strip())
    if name is None:
        raise ValueError("Passed level doesn't exist!")

    expected = os.environ.get(name)
    provided = headers.get(name)
    if not expected or not provided:
        return False

    return hmac.compare_digest(expected.encode(), provided.encode())

def validate_filename(filename: str):
    return re.search(r"\\|\/|\.{2,}|\:", filename)