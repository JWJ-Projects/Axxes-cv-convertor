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
null and review metadata is retained. This is an intermediate CV contract, not a
conversion to the output component's narrower `CommercialCV` schema; that mapping
and final rendering remain separate.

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
pipenv run fastapi dev
```
The following routes are available for the API:
| verb   | route               | input            | output                                | authorization level |
|--------|---------------------|------------------|---------------------------------------|---------------------|
| GET    | /output_cvs         | /                | json response with output cv metadata | user                |
| GET    | /jobs/{job_id}      | job_id, format   | status of requested job               | publisher           |
| POST   | /input_cvs/{cv_id}  | cv_id            | / (starts processing the requested cv)| publisher           |
| POST   | /input_cvs          | cv (actual file) | /                                     | publisher           |
| DELETE | /input_cvs          | /                | /                                     | administrator       |
| DELETE | /output_cvs         | /                | /                                     | administrator       |

If you want to use the POST route check here for information on uploading files over HTTP:
https://www.postman.com/postman/postman-answers/documentation/t38ia1u/upload-a-file-via-post-request?sideView=agentMode

Don't forget to set the correct environment variables before using the API!

#### GET /jobs/{job_id}
##### Get the status of a job, returning the result file in case it has completed
Remember that **both** a job_id (as query) and a format (as body) need to be passed to the **jobs** endpoint.<br>
Example body: `{"format": "json"}`<br>
Example url: `http://127.0.0.1:8000/jobs/c44cec51-fee9-4504-9c4b-34f36b517741`<br>

#### POST /input_cvs/{cv_id}
##### Start the processing of a CV
The extraction is **disabled by default** pass `?extract=true` in the url to enable it. <br>
Do NOT provide a body. <br>
Example url: `http://127.0.0.1:8000/input_cvs/Joppe_Iemants_CV.pdf?extract=false`<br>