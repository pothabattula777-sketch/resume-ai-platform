# AI Resume Screening API

FastAPI backend for uploading, parsing, scoring, ranking, and reporting on resumes against a job description.

## Run

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

## Endpoints

- `POST /api/resumes/upload`
  - Multipart form field: `files`
  - Saves PDF and DOCX resumes to `data/resumes`
- `POST /api/resumes/analyze`
  - Multipart form fields: `job_description`, `resumes`
  - Parses resumes, scores them using TF-IDF and cosine similarity, ranks candidates, and generates an Excel report in `data/reports`
- `GET /api/resumes/reports/{report_name}`
  - Downloads a generated Excel report
