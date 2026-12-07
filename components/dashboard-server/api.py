# from lastcomponent import get_output_data
from fastapi import FastAPI, File, UploadFile
from pathlib import Path
import time
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CV_INPUT_DIRECTORY = PROJECT_ROOT / "components" / "vlm_core_data_extraction" / "assets" / "original_cvs"
app = FastAPI()

@app.get("/cvs")
def get_cvs():
    
    return

@app.get("/cvs/{cv_id}")
def get_cv_by_id():

    return

@app.post("/cvs")
async def upload_cv(file: UploadFile):
    filename = time.asctime() + ".pdf"
    content = await file.read()
    with open(CV_INPUT_DIRECTORY / filename, "wb") as opened_file:
        opened_file.write(content)
    return