# from lastcomponent import get_output_data
from fastapi import FastAPI, UploadFile, Request
from fastapi.responses import Response, FileResponse, JSONResponse
from pathlib import Path
import multiprocessing as mp
import uuid
import time, os, json, dotenv, hmac
from main_handler import run_pipeline
from components.cv_output_generation import cv_database
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CV_INPUT_DIRECTORY = PROJECT_ROOT / "components" / "vlm_core_data_extraction" / "assets" / "original_cvs"
CV_OUTPUT_DIRECTORY = cv_database.OUTPUT_DIRECTORY
TOKEN_NAMES = {
    "user": "API_USER_TOKEN",
    "publisher": "API_PUBLISHER_TOKEN",
    "administrator": "API_ADMINISTRATOR_TOKEN",
}
VALID_OUTPUT_FORMATS = ("pdf", "json")
app = FastAPI()
ctx = mp.get_context("spawn")
jobs = {}
dotenv.load_dotenv(PROJECT_ROOT / ".env") 
"""Info:
Set the following tokens in .env before using the api:
- API_USER_TOKEN
- API_PUBLISHER_TOKEN
- API_ADMINISTRATOR_TOKEN
"""

@app.get("/output_cvs") # ONLY METADATA
async def output_get_cvs(request: Request):
    headers = request.headers
    if not authorize_request("user", headers):
        return Response("The required access token was invalid or missing!", status_code=403)
    all_metadata = []
    query = "SELECT file_path, applicant_name, job_title, timestamps FROM Metadata"
    try:
        response = read_db(query)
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
    return all_metadata

@app.get("/output_cvs/{cv_id}") # FULL DOCUMENT
def get_output_cv_by_id(cv_id: str, request: Request):
    headers = request.headers
    if not authorize_request("user", headers):
        return Response("The required access token was invalid or missing!", status_code=403)
    path = (CV_OUTPUT_DIRECTORY / cv_id).resolve()
    if path.parent != CV_OUTPUT_DIRECTORY.resolve() or path.suffix.lower() != ".pdf" or not path.is_file():
        return Response("The requested file doesn't exist!", status_code=404)
    return FileResponse(path, media_type="application/pdf", filename=path.name)

@app.post("/input_cvs")
async def upload_cv(file: UploadFile, request: Request):
    headers = request.headers
    if not authorize_request("publisher", headers):
        return Response("The required access token was invalid or missing!", status_code=403)
    filename = str(time.time()) + ".pdf"
    try:
        content = await file.read()
        CV_INPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        with open(CV_INPUT_DIRECTORY / filename, "wb") as opened_file:
                opened_file.write(content)
    except Exception:
        return Response(f"{CV_INPUT_DIRECTORY / filename} upload has failed!", status_code=500)
    return Response(f"{CV_INPUT_DIRECTORY / filename} has been uploaded succesfully", status_code=201)

@app.post("/input_cvs/{cv_id}")
def transform_cv(cv_id: str, request: Request):
    headers = request.headers
    if not authorize_request("publisher", headers):
        return Response("The required access token was invalid or missing!", status_code=403)
    if Path(cv_id).name != cv_id:
        return Response("Invalid CV filename", status_code=400)
    cv_id = Path(cv_id).stem
    job_id = str(uuid.uuid4())
    started_event = ctx.Event()
    process = ctx.Process(
        target=run_pipeline,
        kwargs={
            "input_path": PROJECT_ROOT / r"components\vlm_core_data_extraction\outputs" / (cv_id + ".json"),
            "output_path": PROJECT_ROOT / "outputs" / job_id / (cv_id + ".json"),
            "event": started_event
        }
    )
    process.start()
    
    if not started_event.wait(timeout=5):
        if process.is_alive():
            process.terminate()
        process.join()

        return Response("Pipeline failed to start", status_code=503)
    jobs[job_id] = process
    return Response(json.dumps({
        "job_id": job_id,
        "status": "started",
        "pid": process.pid
    }), status_code = 202)

@app.get("/jobs/{job_id}")
async def get_pipeline(job_id: str, request: Request, format: str = "pdf"):
    headers = request.headers
    if not authorize_request("publisher", headers):
        return Response("The required access token was invalid or missing!", status_code=403)
    body = await request.body()
    if body:
        try:
            format = json.loads(body).get("format", format)
        except (ValueError, AttributeError):
            return Response("Expected a JSON object with a format field", status_code=422)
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

    directory = PROJECT_ROOT / "outputs" / job_id
    path = next((file for file in directory.glob(f"*.{format}") if file.is_file()), None)
    if path is None:
        return Response("Result file missing", status_code=500)
    media_type = "application/pdf" if format == "pdf" else "application/json"
    return FileResponse(path, media_type=media_type, filename=path.name)

@app.delete("/input_cvs")
def delete_input_cvs(request: Request):
    headers = request.headers
    if not authorize_request("administrator", headers):
        return Response("The required access token was invalid or missing!", status_code=403)
    files = [file for file in CV_INPUT_DIRECTORY.glob("*.pdf") if file.is_file()]
    amount_of_files = len(files)
    for file in files:
        file.unlink()
    return Response(f"{amount_of_files} have succesfully been deleted", status_code=200)

@app.delete("/output_cvs")
def delete_output_cvs(request: Request):
    headers = request.headers
    if not authorize_request("administrator", headers):
        return Response("The required access token was invalid or missing!", status_code=403)
    with cv_database.open_database() as connection:
        connection.execute("BEGIN IMMEDIATE")
        files = [file for file in CV_OUTPUT_DIRECTORY.glob("*.pdf") if file.is_file()]
        amount_of_files = len(files)
        for file in files:
            file.unlink()
        connection.execute("DELETE FROM Metadata")
    return Response(f"{amount_of_files} have succesfully been deleted", status_code=200)

def read_db(query):
    with cv_database.open_database() as connection:
        return connection.execute(query).fetchall()

def authorize_request(level: str, headers: dict) -> bool:
    name = TOKEN_NAMES.get(level.lower().strip())
    if name is None:
        raise ValueError("Passed level doesn't exist!")

    expected = os.environ.get(name)
    provided = headers.get(name)
    if not expected or not provided:
        return False

    return hmac.compare_digest(expected.encode(), provided.encode())
