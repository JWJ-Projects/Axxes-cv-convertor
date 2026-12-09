# from lastcomponent import get_output_data
from fastapi import FastAPI, UploadFile, Request
from fastapi.responses import Response, FileResponse, JSONResponse
from pathlib import Path
import multiprocessing as mp
import uuid
import time, os, sqlite3, json, dotenv, hmac
from main_handler import run_pipeline
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CV_INPUT_DIRECTORY = PROJECT_ROOT / "components" / "vlm_core_data_extraction" / "assets" / "original_cvs"
CV_OUTPUT_DIRECTORY = PROJECT_ROOT / "components" / "cv_output_generation" / "output"
DB_PATH = CV_OUTPUT_DIRECTORY / "db.sqlite"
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
    query = "SELECT * FROM Metadata"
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
    return json.dumps(all_metadata)

@app.get("/output_cvs/{cv_id}") # FULL DOCUMENT
def get_output_cv_by_id(cv_id: str, request: Request):
    headers = request.headers
    if not authorize_request("user", headers):
        return Response("The required access token was invalid or missing!", status_code=403)
    path = CV_OUTPUT_DIRECTORY / cv_id
    if not os.path.exists(path):
        return Response("The requested file doesn't exist!", status_code=404)
    return FileResponse(path, status_code=200)

@app.post("/input_cvs")
async def upload_cv(file: UploadFile, request: Request):
    headers = request.headers
    if not authorize_request("publisher", headers):
        return Response("The required access token was invalid or missing!", status_code=403)
    filename = str(time.time()) + ".pdf"
    try:
        content = await file.read()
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
    cv_id = cv_id.split(".")[0]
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
async def get_pipeline(job_id: str, request: Request):
    print(jobs)
    headers = request.headers
    body = await request.body()
    body_obj = json.loads(str(body)[2:-1].strip().lower()) # Crude conversion from bytes object
    format = body_obj.get("format", "pdf")
    if format not in VALID_OUTPUT_FORMATS:
        return Response(f"The format {format} is not valid!", status_code=422)
    if not authorize_request("publisher", headers):
        return Response("The required access token was invalid or missing!", status_code=403)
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
    for file_candidate in os.listdir(path):
        suffix = Path(file_candidate).suffix
        if "." + format == suffix:
            child_file = path / file_candidate
            break
    path = path / child_file
    if not path.is_file():
        return Response(f"Result file missing: {path}", status_code=500)

    return FileResponse(
        path=path,
        media_type="application/json"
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
    if not authorize_request("administrator", headers):
        return Response("The required access token was invalid or missing!", status_code=403)
    amount_of_files = len(os.listdir(CV_OUTPUT_DIRECTORY))
    for file in os.listdir(CV_OUTPUT_DIRECTORY):
        os.remove(CV_OUTPUT_DIRECTORY / file)
    return Response(f"{amount_of_files} have succesfully been deleted", status_code=200)

def read_db(query):
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()
    response = cursor.execute(query)
    connection.close()
    return response.fetchall()

def authorize_request(level: str, headers: dict) -> bool:
    name = TOKEN_NAMES.get(level.lower().strip())
    if name is None:
        raise ValueError("Passed level doesn't exist!")

    expected = os.environ.get(name)
    provided = headers.get(name)
    if not expected or not provided:
        return False

    return hmac.compare_digest(expected.encode(), provided.encode())