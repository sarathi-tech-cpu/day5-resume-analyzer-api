import io
from types import SimpleNamespace
from unittest.mock import patch
from fastapi.testclient import TestClient
import analyzer_api as api

client = TestClient(api.app)


def make_mock_response(payload: str, in_tok: int = 200, out_tok: int = 60):
    return SimpleNamespace(
        text=payload,
        usage_metadata=SimpleNamespace(
            prompt_token_count=in_tok,
            candidates_token_count=out_tok,
            total_token_count=in_tok + out_tok,
        ),
    )


VALID_JSON = (
    '{"candidate_name": "Arun Kumar", "score": 82, '
    '"matched_skills": ["Python", "FastAPI"], "missing_skills": ["Docker"], '
    '"reasoning": "Strong Python API background."}'
)


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_analyze_success():
    with patch.object(api.client.models, "generate_content", return_value=make_mock_response(VALID_JSON)):
        res = client.post(
            "/analyze",
            data={
                "job_description": "Python FastAPI developer with Docker",
                "resume_text": "Arun Kumar, 3 years in Python and FastAPI.",
            },
        )
    assert res.status_code == 200
    body = res.json()
    assert body["candidate_name"] == "Arun Kumar"
    assert body["score"] == 82
    assert "Python" in body["matched_skills"]
    assert body["token_usage"]["total_tokens"] == 260


def test_analyze_invalid_json_then_success():
    side_effects = [
        make_mock_response("not valid json"),
        make_mock_response(VALID_JSON),
    ]
    with patch.object(api.client.models, "generate_content", side_effect=side_effects) as mock_gen:
        res = client.post(
            "/analyze",
            data={
                "job_description": "Python FastAPI developer",
                "resume_text": "Arun Kumar, Python and FastAPI developer.",
            },
        )
    assert res.status_code == 200
    assert mock_gen.call_count == 2
    assert res.json()["score"] == 82


def test_analyze_empty_file():
    files = {"resume_file": ("empty.txt", io.BytesIO(b""), "text/plain")}
    res = client.post(
        "/analyze",
        data={"job_description": "Backend Engineer"},
        files=files,
    )
    assert res.status_code == 400
    assert "empty" in res.json()["detail"].lower()


def test_analyze_wrong_file_type():
    files = {"resume_file": ("photo.png", io.BytesIO(b"fake-image-bytes"), "image/png")}
    res = client.post(
        "/analyze",
        data={"job_description": "Backend Engineer"},
        files=files,
    )
    assert res.status_code == 415
    assert "unsupported" in res.json()["detail"].lower()


def test_analyze_missing_resume():
    res = client.post("/analyze", data={"job_description": "Backend Engineer"})
    assert res.status_code == 400