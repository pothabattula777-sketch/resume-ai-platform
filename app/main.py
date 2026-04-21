import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.routes.resume_routes import router as resume_router


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Resume Screening API",
    version="0.1.0",
    description="Backend service for uploading and processing resumes.",
)

app.include_router(resume_router, prefix="/api")

@app.get("/health", tags=["health"])
def health_check() -> dict[str, str]:
    logger.info("Health check requested")
    print("Health check requested")
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def frontend_index() -> FileResponse:
    logger.info("Frontend index requested")
    return FileResponse(Path("frontend/index.html"))
