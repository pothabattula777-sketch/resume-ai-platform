import logging
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse

from app.models.resume import AnalyzeResponse, CandidateAnalysis, ResumeUploadResponse
from app.services.resume_service import (
    REPORT_STORAGE_DIR,
    analyze_resumes,
    save_uploaded_resumes,
)


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/resumes", tags=["resumes"])


@router.post(
    "/upload",
    response_model=ResumeUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_resumes(files: list[UploadFile] = File(...)) -> ResumeUploadResponse:
    logger.info("Upload endpoint called with %s files", len(files))
    print(f"Upload endpoint called with {len(files)} files")
    saved_files = await save_uploaded_resumes(files)
    logger.info("Upload endpoint completed successfully")
    print("Upload endpoint completed successfully")
    return ResumeUploadResponse(
        message="Resumes uploaded successfully.",
        files=saved_files,
    )


@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    status_code=status.HTTP_201_CREATED,
)
async def analyze_uploaded_resumes(
    job_description: str = Form(...),
    resumes: list[UploadFile] = File(...),
) -> AnalyzeResponse:
    logger.info("Analyze endpoint called with %s resumes", len(resumes))
    print(f"Analyze endpoint called with {len(resumes)} resumes")
    candidates, report_path = await analyze_resumes(job_description, resumes)
    report_name = Path(report_path).name
    logger.info("Analyze endpoint completed successfully")
    print(f"Analyze endpoint completed successfully: {report_name}")
    return AnalyzeResponse(
        message="Resume analysis completed successfully.",
        report_path=report_path,
        download_link=f"/api/resumes/reports/{report_name}",
        candidates=[CandidateAnalysis(**candidate) for candidate in candidates],
    )


@router.get("/reports/{report_name}", name="download_report")
async def download_report(report_name: str) -> FileResponse:
    logger.info("Report download requested: %s", report_name)
    print(f"Report download requested: {report_name}")
    report_path = REPORT_STORAGE_DIR / report_name
    if not report_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Report not found.",
        )

    return FileResponse(
        path=report_path,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=report_name,
    )
