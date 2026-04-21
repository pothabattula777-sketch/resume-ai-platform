from pydantic import BaseModel, Field


class ResumeUploadResponse(BaseModel):
    message: str
    files: list[str]


class CandidateAnalysis(BaseModel):
    name: str
    email: str | None = None
    phone: str | None = None
    score: float = Field(ge=0, le=100)
    rank: int = Field(ge=1)
    summary: str
    strengths: list[str]
    missing_skills: list[str]
    recommendation: str
    file_path: str


class AnalyzeResponse(BaseModel):
    message: str
    report_path: str
    download_link: str
    candidates: list[CandidateAnalysis]
