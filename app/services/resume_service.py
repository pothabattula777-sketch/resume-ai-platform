import asyncio
import logging
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pdfplumber
from docx import Document
from fastapi import HTTPException, UploadFile, status
from sentence_transformers import SentenceTransformer, util


logger = logging.getLogger(__name__)
ALLOWED_EXTENSIONS = {".pdf", ".docx"}
RESUME_STORAGE_DIR = Path("data/resumes")
REPORT_STORAGE_DIR = Path("data/reports")
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_REGEX = re.compile(r"(?:(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d{3}[\s.-]?\d{3,4}[\s.-]?\d{3,4})")
NAME_CLEANUP_REGEX = re.compile(r"[^A-Za-z .'-]")
YEARS_REGEX = re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years|yrs)", re.IGNORECASE)
WORD_REGEX = re.compile(r"\b[a-zA-Z][a-zA-Z0-9+#.\-/]{1,}\b")
SENTENCE_SPLIT_REGEX = re.compile(r"[.\n;]+")
SKILL_VOCABULARY = {
    "python",
    "fastapi",
    "django",
    "flask",
    "sql",
    "postgresql",
    "mysql",
    "mongodb",
    "pandas",
    "numpy",
    "scikit-learn",
    "machine learning",
    "deep learning",
    "data analysis",
    "api",
    "rest",
    "microservices",
    "docker",
    "kubernetes",
    "aws",
    "azure",
    "gcp",
    "java",
    "spring",
    "javascript",
    "typescript",
    "react",
    "node.js",
    "node",
    "git",
    "linux",
    "excel",
}
BOOST_SKILLS = {"python", "fastapi", "sql", "machine learning", "pandas", "api"}
CORE_SKILLS = {"python", "fastapi"}
BACKEND_SKILLS = {
    "python",
    "fastapi",
    "django",
    "flask",
    "sql",
    "postgresql",
    "mysql",
    "mongodb",
    "api",
    "rest",
    "microservices",
    "docker",
    "kubernetes",
    "aws",
    "azure",
    "gcp",
    "java",
    "spring",
    "node.js",
    "node",
    "linux",
}
LOW_SKILL_MATCH_THRESHOLD = 30.0
LOW_SKILL_SCORE_CAP = 39.0
IRRELEVANT_PROFILE_CAP = 19.0
REQUIRED_SKILL_CUE_PHRASES = (
    "required",
    "must have",
    "must-have",
    "mandatory",
    "essential",
    "core skills",
    "requirements",
    "qualification",
    "qualifications",
)
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_CACHE_DIR = (
    Path(os.environ.get("USERPROFILE", ""))
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--sentence-transformers--all-MiniLM-L6-v2"
    / "snapshots"
)
_embedding_model: SentenceTransformer | None = None
_embedding_lock = threading.Lock()
_embedding_cache: dict[str, object] = {}


def trace(message: str) -> None:
    logger.info(message)
    print(message)


@dataclass
class ParsedResume:
    name: str
    email: str | None
    phone: str | None
    text: str
    file_path: str


@dataclass
class ScoreBreakdown:
    final_score: float
    skills_score: float
    experience_score: float
    semantic_score: float
    boost_score: float
    raw_score: float
    penalties: float


async def save_uploaded_resumes(files: list[UploadFile]) -> list[str]:
    trace(f"Saving uploaded resumes: count={len(files)}")
    validated_files = await store_resume_files(files)
    trace(f"Finished saving uploaded resumes: count={len(validated_files)}")
    return [str(path) for path in validated_files]


async def analyze_resumes(job_description: str, files: list[UploadFile]) -> tuple[list[dict], str]:
    normalized_jd = job_description.strip()
    if not normalized_jd:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Job description is required.",
        )

    trace(
        f"Starting resume analysis: files={len(files)}, job_description_length={len(normalized_jd)}"
    )
    stored_files = await store_resume_files(files)
    parsed_resumes = await asyncio.gather(
        *(asyncio.to_thread(parse_resume, path) for path in stored_files)
    )
    trace(f"Completed resume parsing: parsed_count={len(parsed_resumes)}")
    ranked_candidates = await asyncio.to_thread(rank_candidates, parsed_resumes, normalized_jd)
    trace(f"Completed candidate ranking: candidate_count={len(ranked_candidates)}")
    report_path = await asyncio.to_thread(generate_report, ranked_candidates)
    trace(f"Generated analysis report: report_path={report_path}")
    return ranked_candidates, str(report_path)


async def store_resume_files(files: list[UploadFile]) -> list[Path]:
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one resume file is required.",
        )

    RESUME_STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    stored_files: list[Path] = []

    for file in files:
        trace(f"Validating uploaded file: filename={file.filename}")
        extension = Path(file.filename or "").suffix.lower()
        if extension not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file type: {file.filename}",
            )

        unique_name = f"{uuid4().hex}{extension}"
        destination = RESUME_STORAGE_DIR / unique_name
        content = await file.read()
        if not content:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Uploaded file is empty: {file.filename}",
            )

        await asyncio.to_thread(destination.write_bytes, content)
        stored_files.append(destination)
        await file.close()
        trace(f"Stored uploaded file: filename={file.filename}, destination={destination}")

    return stored_files


def parse_resume(file_path: Path) -> ParsedResume:
    trace(f"Parsing resume: file_path={file_path}")
    text = extract_text(file_path).strip()
    if not text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not extract text from {file_path.name}.",
        )

    name = extract_name(text, file_path.stem)
    email_match = EMAIL_REGEX.search(text)
    phone_match = PHONE_REGEX.search(text)
    return ParsedResume(
        name=name,
        email=email_match.group(0) if email_match else None,
        phone=normalize_phone(phone_match.group(0)) if phone_match else None,
        text=text,
        file_path=str(file_path),
    )


def extract_text(file_path: Path) -> str:
    trace(f"Extracting text from resume: file_path={file_path}")
    extension = file_path.suffix.lower()
    if extension == ".pdf":
        return extract_pdf_text(file_path)
    if extension == ".docx":
        return extract_docx_text(file_path)

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=f"Unsupported file type: {file_path.name}",
    )


def extract_pdf_text(file_path: Path) -> str:
    trace(f"Reading PDF resume: file_path={file_path}")
    pages: list[str] = []
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                pages.append(page.extract_text() or "")
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read PDF file {file_path.name}: {exc}",
        ) from exc

    return "\n".join(pages)


def extract_docx_text(file_path: Path) -> str:
    trace(f"Reading DOCX resume: file_path={file_path}")
    try:
        document = Document(file_path)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read DOCX file {file_path.name}: {exc}",
        ) from exc

    return "\n".join(paragraph.text for paragraph in document.paragraphs)


def extract_name(text: str, fallback: str) -> str:
    for line in text.splitlines():
        cleaned_line = line.strip()
        if not cleaned_line:
            continue
        if EMAIL_REGEX.search(cleaned_line) or PHONE_REGEX.search(cleaned_line):
            continue

        candidate = NAME_CLEANUP_REGEX.sub("", cleaned_line).strip()
        words = [word for word in candidate.split() if word]
        if 1 < len(words) <= 5 and candidate == cleaned_line[: len(candidate)]:
            return candidate.title()

    sanitized_fallback = NAME_CLEANUP_REGEX.sub(" ", fallback).strip()
    return sanitized_fallback.title() or "Unknown Candidate"


def normalize_phone(phone: str) -> str:
    return re.sub(r"\s+", " ", phone).strip(" -.")


def score_resume(resume_text: str, job_description: str) -> ScoreBreakdown:
    trace(f"Scoring resume text: resume_length={len(resume_text)}")
    required_skills = extract_required_skills_from_job_description(job_description)
    trace(f"Extracted required skills from JD: {sorted(required_skills)}")
    skills_score = score_skills_match(job_description, resume_text, required_skills)
    experience_score = score_experience_match(job_description, resume_text)
    semantic_score = score_semantic_match(job_description, resume_text)
    boost_score = calculate_skill_boost(required_skills, resume_text)
    penalty_score = calculate_penalties(
        required_skills,
        resume_text,
        skills_score,
        semantic_score,
    )

    raw_score = (
        (skills_score * 0.50)
        + (experience_score * 0.30)
        + (semantic_score * 0.20)
        + boost_score
    )
    adjusted_score = max(0.0, raw_score - penalty_score)
    final_score = apply_score_caps(
        adjusted_score=adjusted_score,
        skills_score=skills_score,
        semantic_score=semantic_score,
        required_skills=required_skills,
        resume_text=resume_text,
    )
    trace(
        "ATS score computed: "
        f"skills={skills_score:.2f}, experience={experience_score:.2f}, "
        f"semantic={semantic_score:.2f}, boost={boost_score:.2f}, penalties={penalty_score:.2f}, "
        f"raw={raw_score:.2f}, final={final_score:.2f}"
    )
    return ScoreBreakdown(
        final_score=final_score,
        skills_score=round(skills_score, 2),
        experience_score=round(experience_score, 2),
        semantic_score=round(semantic_score, 2),
        boost_score=round(boost_score, 2),
        raw_score=round(raw_score, 2),
        penalties=round(penalty_score, 2),
    )


def rank_candidates(parsed_resumes: list[ParsedResume], job_description: str) -> list[dict]:
    trace(f"Ranking candidates: candidate_count={len(parsed_resumes)}")
    required_skills = extract_required_skills_from_job_description(job_description)
    jd_skills = extract_skills(job_description)
    ranked = []
    for parsed_resume in parsed_resumes:
        score = score_resume(parsed_resume.text, job_description)
        strengths = summarize_strengths(parsed_resume.text, jd_skills, required_skills)
        missing_skills = summarize_missing_skills(parsed_resume.text, required_skills)
        ranked.append(
            {
                "name": parsed_resume.name,
                "email": parsed_resume.email,
                "phone": parsed_resume.phone,
                "score": score.final_score,
                "raw_score": score.raw_score,
                "strengths": strengths,
                "missing_skills": missing_skills,
                "file_path": parsed_resume.file_path,
            }
        )

    ranked = normalize_candidate_scores(ranked)
    ranked.sort(key=lambda candidate: candidate["score"], reverse=True)
    for index, candidate in enumerate(ranked, start=1):
        candidate["rank"] = index
        candidate["recommendation"] = build_recommendation(candidate["score"])
        candidate["summary"] = build_candidate_summary(
            name=candidate["name"],
            score=candidate["score"],
            strengths=candidate["strengths"],
            missing_skills=candidate["missing_skills"],
            recommendation=candidate["recommendation"],
        )
        candidate.pop("raw_score", None)
    return ranked


def generate_report(candidates: list[dict]) -> Path:
    trace(f"Generating Excel report: candidate_count={len(candidates)}")
    REPORT_STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    report_name = f"resume_screening_report_{uuid4().hex}.xlsx"
    report_path = REPORT_STORAGE_DIR / report_name

    report_frame = pd.DataFrame(
        [
            {
                "Name": candidate["name"],
                "Email": candidate["email"],
                "Phone": candidate["phone"],
                "Score": candidate["score"],
                "Rank": candidate["rank"],
                "Summary": candidate["summary"],
                "Strengths": ", ".join(candidate["strengths"]),
                "Missing Skills": ", ".join(candidate["missing_skills"]),
                "Recommendation": candidate["recommendation"],
            }
            for candidate in candidates
        ]
    )
    report_frame.to_excel(report_path, index=False)
    trace(f"Excel report saved: report_path={report_path}")
    return report_path


def score_skills_match(
    job_description: str,
    resume_text: str,
    required_skills: set[str],
) -> float:
    jd_skills = extract_skills(job_description)
    resume_skills = extract_skills(resume_text)
    trace(
        "Evaluating skills match: "
        f"jd_skills={sorted(jd_skills)}, required_skills={sorted(required_skills)}, "
        f"resume_skills={sorted(resume_skills)}"
    )

    if not jd_skills:
        return normalized_similarity_score(job_description, resume_text)

    core_required_skills = required_skills.intersection(CORE_SKILLS)
    required_coverage = 0.0
    if required_skills:
        matched_required = required_skills.intersection(resume_skills)
        required_coverage = len(matched_required) / len(required_skills)
    else:
        matched_required = set()

    core_coverage = 0.0
    if core_required_skills:
        matched_core = core_required_skills.intersection(resume_skills)
        core_coverage = len(matched_core) / len(core_required_skills)

    matched_skills = jd_skills.intersection(resume_skills)
    general_coverage = len(matched_skills) / len(jd_skills)
    semantic_alignment = normalized_similarity_score(
        " ".join(sorted(jd_skills)),
        " ".join(sorted(resume_skills)) or resume_text,
    )
    if required_skills:
        return min(
            100.0,
            (core_coverage * 45.0)
            + (required_coverage * 30.0)
            + (general_coverage * 15.0)
            + (semantic_alignment * 0.10),
        )

    return min(100.0, (general_coverage * 85.0) + (semantic_alignment * 0.15))


def score_experience_match(job_description: str, resume_text: str) -> float:
    jd_years = extract_max_years(job_description)
    resume_years = extract_max_years(resume_text)
    jd_experience_text = extract_experience_text(job_description)
    resume_experience_text = extract_experience_text(resume_text)
    semantic_alignment = normalized_similarity_score(jd_experience_text, resume_experience_text)
    backend_alignment = score_backend_experience_alignment(job_description, resume_text)
    combined_alignment = (semantic_alignment * 0.45) + (backend_alignment * 0.55)

    if jd_years is None:
        fallback = max(20.0, combined_alignment)
        if resume_years is not None:
            fallback = min(100.0, fallback + min(resume_years, 10) * 1.5)
        return fallback

    if resume_years is None:
        years_score = 30.0
    else:
        years_score = min(100.0, (resume_years / max(jd_years, 1.0)) * 100.0)

    return min(100.0, (years_score * 0.45) + (combined_alignment * 0.55))


def score_semantic_match(job_description: str, resume_text: str) -> float:
    similarity_score = normalized_similarity_score(job_description, resume_text)
    jd_focus = build_semantic_focus_text(job_description)
    resume_focus = build_semantic_focus_text(resume_text)
    focus_score = normalized_similarity_score(jd_focus, resume_focus)
    return min(100.0, (similarity_score * 0.45) + (focus_score * 0.55))


def calculate_skill_boost(required_skills: set[str], resume_text: str) -> float:
    resume_text_lower = resume_text.lower()
    boost = 0.0

    for skill in required_skills.intersection(BOOST_SKILLS):
        if skill in resume_text_lower:
            boost += 2.5 if skill in {"python", "fastapi"} else 1.0

    return min(boost, 6.0)


def normalized_similarity_score(source_text: str, target_text: str) -> float:
    if not source_text.strip() or not target_text.strip():
        return 0.0

    source_embedding = get_text_embedding(source_text)
    target_embedding = get_text_embedding(target_text)
    similarity = float(util.cos_sim(source_embedding, target_embedding).item())
    shifted_similarity = max(0.0, similarity - 0.15)
    normalized_score = min(100.0, (shifted_similarity / 0.85) * 100.0)
    trace(f"Normalized similarity score: raw={similarity:.4f}, normalized={normalized_score:.2f}")
    return normalized_score


def get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        with _embedding_lock:
            if _embedding_model is None:
                model_source = resolve_embedding_model_source()
                trace(f"Loading sentence-transformers model: {model_source}")
                _embedding_model = SentenceTransformer(model_source, local_files_only=True)
                trace(f"Loaded sentence-transformers model: {model_source}")
    return _embedding_model


def resolve_embedding_model_source() -> str:
    if EMBEDDING_CACHE_DIR.exists():
        snapshot_paths = sorted(path for path in EMBEDDING_CACHE_DIR.iterdir() if path.is_dir())
        if snapshot_paths:
            return str(snapshot_paths[-1])
    return EMBEDDING_MODEL_NAME


def get_text_embedding(text: str):
    cached_embedding = _embedding_cache.get(text)
    if cached_embedding is not None:
        return cached_embedding

    model = get_embedding_model()
    embedding = model.encode(text, convert_to_tensor=True, show_progress_bar=False)
    _embedding_cache[text] = embedding
    return embedding


def extract_skills(text: str) -> set[str]:
    lower_text = text.lower()
    found_skills = {skill for skill in SKILL_VOCABULARY if skill in lower_text}
    token_skills = {token for token in extract_keywords(text) if token in SKILL_VOCABULARY}
    return found_skills.union(token_skills)


def extract_keywords(text: str) -> set[str]:
    words = {word.lower() for word in WORD_REGEX.findall(text)}
    return {
        word
        for word in words
        if len(word) > 2 and word not in {"and", "the", "for", "with", "from", "your", "years"}
    }


def extract_max_years(text: str) -> float | None:
    matches = [float(match) for match in YEARS_REGEX.findall(text)]
    if not matches:
        return None
    return max(matches)


def extract_experience_text(text: str) -> str:
    experience_sentences = [
        sentence.strip()
        for sentence in SENTENCE_SPLIT_REGEX.split(text)
        if sentence.strip() and ("experience" in sentence.lower() or YEARS_REGEX.search(sentence))
    ]
    if experience_sentences:
        return ". ".join(experience_sentences)
    return text


def build_semantic_focus_text(text: str) -> str:
    skills = sorted(extract_skills(text))
    keywords = sorted(extract_keywords(text))
    experience_text = extract_experience_text(text)
    focused_sections = [
        "skills: " + ", ".join(skills[:20]),
        "keywords: " + ", ".join(keywords[:30]),
        "experience: " + experience_text[:800],
    ]
    return "\n".join(section for section in focused_sections if section.strip())


def calculate_penalties(
    required_skills: set[str],
    resume_text: str,
    skills_score: float,
    semantic_score: float,
) -> float:
    resume_skills = extract_skills(resume_text)
    missing_required = required_skills.difference(resume_skills)
    penalties = 0.0
    matched_core = CORE_SKILLS.intersection(required_skills).intersection(resume_skills)

    if missing_required:
        for skill in missing_required:
            penalties += 10.0 if skill in CORE_SKILLS else 6.0
        trace(f"Applying required skill penalty for missing skills: {sorted(missing_required)}")

    if skills_score < LOW_SKILL_MATCH_THRESHOLD and not matched_core:
        penalties += 12.0
        trace("Applying low skill match penalty")
    elif skills_score < LOW_SKILL_MATCH_THRESHOLD:
        penalties += 4.0
        trace("Applying reduced low skill match penalty due to partial core skill match")

    if semantic_score < 20.0:
        penalties += 8.0
        trace("Applying low semantic relevance penalty")

    return penalties


def apply_score_caps(
    adjusted_score: float,
    skills_score: float,
    semantic_score: float,
    required_skills: set[str],
    resume_text: str,
) -> float:
    capped_score = min(100.0, adjusted_score)
    resume_skills = extract_skills(resume_text)
    matched_core = CORE_SKILLS.intersection(required_skills).intersection(resume_skills)

    if skills_score < LOW_SKILL_MATCH_THRESHOLD and not matched_core:
        capped_score = min(capped_score, LOW_SKILL_SCORE_CAP)

    if skills_score < 20.0 and semantic_score < 35.0:
        capped_score = min(capped_score, IRRELEVANT_PROFILE_CAP)

    if "python" in resume_skills and "fastapi" not in resume_skills and semantic_score >= 35.0:
        capped_score = max(capped_score, 50.0)
        capped_score = min(capped_score, 70.0)

    return round(max(0.0, capped_score), 2)


def normalize_candidate_scores(candidates: list[dict]) -> list[dict]:
    if not candidates:
        return candidates

    raw_scores = [candidate["score"] for candidate in candidates]
    top_score = max(raw_scores)
    floor_score = min(raw_scores)
    score_span = top_score - floor_score

    normalized_candidates: list[dict] = []
    for candidate in candidates:
        normalized_score = candidate["score"]
        if score_span > 0:
            relative_position = (candidate["score"] - floor_score) / score_span
            normalized_score = floor_score + ((relative_position ** 1.25) * score_span)

        if candidate["score"] < LOW_SKILL_SCORE_CAP:
            normalized_score = min(normalized_score, candidate["score"])

        updated_candidate = dict(candidate)
        updated_candidate["score"] = round(max(0.0, min(100.0, normalized_score)), 2)
        normalized_candidates.append(updated_candidate)

    return normalized_candidates


def identify_required_skills(jd_skills: set[str]) -> set[str]:
    core_matches = CORE_SKILLS.intersection(jd_skills)
    if core_matches:
        return core_matches
    return {skill for skill in jd_skills if skill in BOOST_SKILLS}


def extract_required_skills_from_job_description(job_description: str) -> set[str]:
    jd_skills = extract_skills(job_description)
    required_skills = set()
    lowered_lines = [line.strip().lower() for line in job_description.splitlines() if line.strip()]

    for line in lowered_lines:
        if any(cue in line for cue in REQUIRED_SKILL_CUE_PHRASES):
            required_skills.update(extract_skills(line))

    if not required_skills:
        required_skills = identify_required_skills(jd_skills)

    return required_skills or identify_required_skills(jd_skills)


def summarize_strengths(
    resume_text: str,
    jd_skills: set[str],
    required_skills: set[str],
) -> list[str]:
    resume_skills = extract_skills(resume_text)
    matched_required = sorted(required_skills.intersection(resume_skills))
    matched_general = sorted((jd_skills.intersection(resume_skills)) - set(matched_required))
    strengths: list[str] = []

    if matched_required:
        strengths.append("Required skills matched: " + ", ".join(format_skill(skill) for skill in matched_required))

    if matched_general:
        strengths.append("Relevant skills: " + ", ".join(format_skill(skill) for skill in matched_general[:4]))

    resume_years = extract_max_years(resume_text)
    if resume_years is not None:
        strengths.append(f"Experience mentioned: {resume_years:g}+ years")

    if not strengths:
        strengths.append("Limited alignment with the job requirements")

    return strengths[:3]


def summarize_missing_skills(resume_text: str, required_skills: set[str]) -> list[str]:
    resume_skills = extract_skills(resume_text)
    missing_skills = sorted(required_skills.difference(resume_skills))
    return [format_skill(skill) for skill in missing_skills]


def build_recommendation(score: float) -> str:
    if score > 70:
        return "shortlisted"
    if score >= 40:
        return "consider"
    return "not shortlisted"


def score_backend_experience_alignment(job_description: str, resume_text: str) -> float:
    jd_experience_text = extract_experience_text(job_description)
    resume_experience_text = extract_experience_text(resume_text)
    jd_backend_skills = extract_skills(jd_experience_text).intersection(BACKEND_SKILLS)
    resume_backend_skills = extract_skills(resume_experience_text).intersection(BACKEND_SKILLS)

    if not jd_backend_skills:
        jd_backend_skills = extract_skills(job_description).intersection(BACKEND_SKILLS)
    if not resume_backend_skills:
        resume_backend_skills = extract_skills(resume_text).intersection(BACKEND_SKILLS)

    coverage_score = 0.0
    if jd_backend_skills:
        coverage_score = (len(jd_backend_skills.intersection(resume_backend_skills)) / len(jd_backend_skills)) * 100.0

    semantic_score = normalized_similarity_score(
        " ".join(sorted(jd_backend_skills)) or jd_experience_text,
        " ".join(sorted(resume_backend_skills)) or resume_experience_text,
    )
    return min(100.0, (coverage_score * 0.6) + (semantic_score * 0.4))


def build_candidate_summary(
    name: str,
    score: float,
    strengths: list[str],
    missing_skills: list[str],
    recommendation: str,
) -> str:
    first_line = summarize_strength_line(name, score, strengths)
    second_line = summarize_fit_line(missing_skills, recommendation)
    return f"{first_line}\n{second_line}"


def summarize_strength_line(name: str, score: float, strengths: list[str]) -> str:
    if score > 70:
        opener = f"{name} appears to be a strong match for the role"
    elif score >= 40:
        opener = f"{name} shows partial alignment with the role"
    else:
        opener = f"{name} has limited alignment with the role"

    if strengths and strengths[0] != "Limited alignment with the job requirements":
        detail = strengths[0].replace("Required skills matched: ", "").replace("Relevant skills: ", "")
        return f"{opener}, with strengths in {detail.lower()}."

    return f"{opener}, but the resume shows few matching technical strengths."


def summarize_fit_line(missing_skills: list[str], recommendation: str) -> str:
    if recommendation == "shortlisted":
        return "Good overall fit for the position and recommended for the shortlist."
    if recommendation == "consider":
        if missing_skills:
            return "Missing some required skills, but still worth considering for follow-up."
        return "Moderate fit overall and worth considering for the next stage."
    if missing_skills:
        return f"Missing key skills such as {', '.join(missing_skills[:3])}, so this candidate is not shortlisted."
    return "Overall fit is weak for this role, so the candidate is not shortlisted."


def format_skill(skill: str) -> str:
    replacements = {
        "python": "Python",
        "fastapi": "FastAPI",
        "sql": "SQL",
        "api": "API",
        "aws": "AWS",
        "gcp": "GCP",
        "javascript": "JavaScript",
        "typescript": "TypeScript",
        "node.js": "Node.js",
        "scikit-learn": "scikit-learn",
    }
    return replacements.get(skill, skill.title())
