# Axxes CV Converter

## Description

This is a custom pipeline that uses various NLP type models to parse, classify and rewrite information that would be found in and around the cv of an applicant in the field of IT. The desired output is a standardised cv, used within Axxes IT consultancy. This entire project is developed by Jonas Vandenberghe, Joppe Iemants and William Plancke under the guidance of the Howest AI lecturer team. However it is the intellectual property of Axxes and the entire codebase will be transfered to them when the project is complete.

## Run the pipeline

Transform the existing `components/vlm_core_data_extraction/outputs/Joppe_Iemants_CV.json`
without running extraction (GLiNER proficiency inference is enabled by default):

```bash
pipenv run python main_handler.py
```

The result is saved to `outputs/cv_data.json`. To run extraction first (requires
 the VLM dependencies and a supported CUDA GPU), explicitly opt in:

```bash
pipenv run python main_handler.py --extract components/vlm_core_data_extraction/assets/original_cvs/Joppe_Iemants_CV.pdf outputs/cv_data.json
```

You can also supply any saved RawCV JSON as the first positional argument and an
output path as the second. Use `--no-inference` for offline transformation without
loading GLiNER, or `--adapter PATH` to override the default stage1/best adapter.
`--interview`, `--introduction-model` and `--introduction-4bit` enable optional
transformation stages. Use `--help` for
all options. Without `--extract`, a PDF path selects its cached extraction JSON.

The combined output preserves personal information, education, languages,
certificates, training, links and additional information alongside standardized
skills/projects and an optional generated introduction. Unknown proficiency stays
null and review metadata is retained. The pipeline converts these data to
`CommercialCV` and generates a draft PDF beside the JSON output.

## PDF metadata database

After a successful render, the PDF generator publishes a copy in
`components/cv_output_generation/output/` and saves its metadata in `db.sqlite`
in that folder. This applies to the pipeline, background API jobs and the standalone
PDF generator. Their original output files stay in their existing locations.

The `Metadata` table has four columns: `file_path` (the published filename and
primary key), `applicant_name`, `job_title` and `timestamps` (the generation time
in UTC). Generating the same filename again updates that row and replaces the
published PDF. The shared collection keeps the latest file for each filename;
separate job folders retain their own results. Names alone do not distinguish
different people with identical names. Existing PDFs are not indexed automatically.

SQLite is included with Python; no additional database package or server is needed.
Database connections are committed or rolled back and closed automatically.
Values use SQL parameters, and concurrent publishers wait for each other.

Generate a sample PDF and register its metadata without loading AI models:

```bash
pipenv run python main_handler.py --no-inference
```

## CV transformation

The transformation component now produces renderer-ready projects and skills JSON
from extracted CV data, with optional interview evidence, default GLiNER proficiency
inference, and evidence-grounded introduction generation using a local chat LLM.
See [the component guide](components/llm_core_data_transformation/README.md) for
commands, the output contract, review policies, and tests.

If for some reason cuda isn't available (GPU inference) check your cuda version with
```bash
nvidia-smi
```
Then uninstall `torch` and `torchvision`.
Reinstall both from here https://pytorch.org/get-started/previous-versions/
Example for cuda 13.0 and 13.1:
```bash
pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
```
Then it should be fixed.
## Infrastructure

### API

The API provides routes, allowing management of the input -and outputdata. 
You can run it with the following command:
```
pipenv run python -m uvicorn api:app --app-dir components/dashboard-server --reload
```
The following routes are available for the API:
| verb   | route               | input            | output                                | authorization level |
|--------|---------------------|------------------|---------------------------------------|---------------------|
| GET    | /output_cvs         | /                | json response with output cv metadata | user                |
| GET    | /output_cvs/{cv_id} | cv_id            | single output cv (actual file)        | user                |
| GET    | /jobs/{job_id}      | job_id, format   | status of requested job               | publisher           |
| POST   | /input_cvs/{cv_id}  | cv_id            | / (starts processing the requested cv)| publisher           |
| POST   | /input_cvs          | cv (actual file) | /                                     | publisher           |
| DELETE | /input_cvs          | /                | /                                     | administrator       |
| DELETE | /output_cvs         | /                | /                                     | administrator       |

If you want to use the POST route check here for information on uploading files over HTTP:
https://www.postman.com/postman/postman-answers/documentation/t38ia1u/upload-a-file-via-post-request?sideView=agentMode

Don't forget to set the correct environment variables before using the API!
Set `API_USER_TOKEN`, `API_PUBLISHER_TOKEN` and `API_ADMINISTRATOR_TOKEN` in `.env`
(see `.env.example`). Send the corresponding token in an HTTP header with that exact
name. Missing or incorrect tokens return 403. The API documentation is at
`http://127.0.0.1:8000/docs`.

For example, list the published CVs in PowerShell:

```powershell
$headers = @{ API_USER_TOKEN = "your-user-token" }
$cvs = Invoke-RestMethod http://127.0.0.1:8000/output_cvs -Headers $headers
$cvs
Invoke-WebRequest "http://127.0.0.1:8000/output_cvs/$($cvs[0].file_path)" -Headers $headers -OutFile downloaded_cv.pdf
```

An empty collection returns `[]`. Despite its parameter name, `/output_cvs/{cv_id}`
takes the published PDF filename, not a numeric ID. It does not serve the database.
`DELETE /output_cvs` removes the published PDFs and their metadata, while preserving
the SQLite file and original pipeline/job results. Input deletion removes PDFs only.

The processing endpoint currently expects previously extracted RawCV JSON in
`components/vlm_core_data_extraction/outputs/`. Uploading a PDF alone does not
create that extraction. Its filename, including any dots before `.pdf`, selects
the corresponding cached JSON.

#### GET /jobs/{job_id} 
Pass the job ID in the URL. The format defaults to PDF; use `?format=json` for
the JSON result. The existing JSON body `{"format": "json"}` is also supported.
Running jobs return 202; completed jobs return the requested file.
