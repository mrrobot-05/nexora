"""HTTP-level tests for the document management endpoints."""

from __future__ import annotations

from pathlib import Path

import pytest

POLICY_TEXT = (
    b"Refund policy: Nexora returns refunds within 30 days of purchase. "
    b"To request a refund, contact support@example.com with your order number."
)
WARRANTY_TEXT = (
    b"Warranty policy: the standard warranty lasts 12 months for all registered "
    b"products. Extended coverage is available for an additional fee."
)


def _upload(client, name: str, content: bytes, tags: str | None = None, mime: str = "text/plain"):
    files = {"file": (name, content, mime)}
    data = {"tags": tags} if tags is not None else {}
    return client.post("/api/v1/documents", files=files, data=data)


@pytest.fixture
def api(api_client_factory):
    client, app = api_client_factory()
    return client, app


def test_upload_txt_returns_201_with_document_shape(api):
    client, _ = api
    response = _upload(client, "policy.txt", POLICY_TEXT)
    assert response.status_code == 201, response.text
    body = response.json()
    assert set(body) == {"document", "dedupe", "chunks"}
    assert body["dedupe"] is False
    assert body["chunks"] >= 1
    doc = body["document"]
    assert doc["filename"] == "policy.txt"
    assert doc["status"] == "ready"
    assert doc["doc_id"].startswith("doc_")
    assert doc["sha256"] and len(doc["sha256"]) == 64
    assert set(doc) == {
        "doc_id",
        "filename",
        "sha256",
        "mime",
        "size_bytes",
        "pages",
        "chunks",
        "status",
        "created_at",
        "tags",
    }


def test_upload_markdown(api):
    client, _ = api
    response = _upload(
        client,
        "notes.md",
        b"# Refunds\n\nThe refund window is 30 days from purchase.",
        mime="text/markdown",
    )
    assert response.status_code == 201, response.text
    assert response.json()["document"]["mime"] == "text/markdown"


def test_upload_real_pdf(api, sample_pdf_file: Path):
    client, _ = api
    response = _upload(
        client, sample_pdf_file.name, sample_pdf_file.read_bytes(), mime="application/pdf"
    )
    assert response.status_code == 201, response.text
    doc = response.json()["document"]
    assert doc["mime"] == "application/pdf"
    assert doc["pages"] == 2


def test_upload_real_docx(api, sample_docx_file: Path):
    client, _ = api
    mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    response = _upload(client, sample_docx_file.name, sample_docx_file.read_bytes(), mime=mime)
    assert response.status_code == 201, response.text
    assert response.json()["document"]["filename"].endswith(".docx")


def test_duplicate_upload_returns_200_with_dedupe(api):
    client, _ = api
    first = _upload(client, "policy.txt", POLICY_TEXT)
    second = _upload(client, "renamed.txt", POLICY_TEXT)
    assert first.status_code == 201
    assert second.status_code == 200, second.text
    assert second.json()["dedupe"] is True
    assert second.json()["document"]["doc_id"] == first.json()["document"]["doc_id"]
    assert second.json()["chunks"] == 0
    assert client.get("/api/v1/documents").json()["total"] == 1


def test_list_documents_pagination_and_total(api):
    client, _ = api
    for index in range(3):
        assert (
            _upload(client, f"policy-{index}.txt", POLICY_TEXT + str(index).encode()).status_code
            == 201
        )
    first = client.get("/api/v1/documents", params={"limit": 2, "offset": 0})
    second = client.get("/api/v1/documents", params={"limit": 2, "offset": 2})
    assert first.status_code == second.status_code == 200
    assert first.json()["total"] == 3
    assert first.json()["limit"] == 2 and first.json()["offset"] == 0
    assert len(first.json()["items"]) == 2
    assert len(second.json()["items"]) == 1
    assert {item["doc_id"] for item in first.json()["items"]}.isdisjoint(
        {item["doc_id"] for item in second.json()["items"]}
    )


def test_list_documents_status_filter(api):
    client, _ = api
    assert _upload(client, "policy.txt", POLICY_TEXT).status_code == 201
    ready = client.get("/api/v1/documents", params={"status": "ready"})
    failed = client.get("/api/v1/documents", params={"status": "failed"})
    assert ready.json()["total"] == 1 and len(ready.json()["items"]) == 1
    assert failed.json()["total"] == 0 and failed.json()["items"] == []


def test_list_documents_rejects_bad_pagination(api):
    client, _ = api
    assert client.get("/api/v1/documents", params={"limit": 0}).status_code == 422
    assert client.get("/api/v1/documents", params={"limit": 101}).status_code == 422
    assert client.get("/api/v1/documents", params={"offset": -1}).status_code == 422


def test_get_document_roundtrip(api):
    client, _ = api
    created = _upload(client, "policy.txt", POLICY_TEXT).json()["document"]
    fetched = client.get(f"/api/v1/documents/{created['doc_id']}")
    assert fetched.status_code == 200
    assert fetched.json() == created


def test_get_document_unknown_is_404_envelope(api):
    client, _ = api
    response = client.get("/api/v1/documents/doc_missing")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_delete_document_removes_repo_row(api):
    client, _ = api
    doc_id = _upload(client, "policy.txt", POLICY_TEXT).json()["document"]["doc_id"]
    response = client.delete(f"/api/v1/documents/{doc_id}")
    assert response.status_code == 200
    assert response.json() == {"deleted": True, "doc_id": doc_id}
    assert client.get(f"/api/v1/documents/{doc_id}").status_code == 404
    assert client.get("/api/v1/documents").json()["total"] == 0


def test_delete_unknown_document_404(api):
    client, _ = api
    assert client.delete("/api/v1/documents/doc_missing").status_code == 404


def test_delete_removes_chunks_from_retrieval(api):
    client, _ = api
    doc_id = _upload(client, "policy.txt", POLICY_TEXT).json()["document"]["doc_id"]
    before = client.post("/api/v1/query", json={"query": "refund window"})
    assert before.status_code == 200
    assert any(c["doc_id"] == doc_id for c in before.json()["citations"])
    assert client.delete(f"/api/v1/documents/{doc_id}").status_code == 200
    after = client.post("/api/v1/query", json={"query": "refund window"})
    assert after.status_code == 200
    assert after.json()["abstained"] is True
    assert after.json()["citations"] == []


def test_extension_rejection_415(api):
    client, _ = api
    response = _upload(client, "payload.exe", b"MZ\x00\x00binary", mime="application/octet-stream")
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_file"


def test_magic_byte_mismatch_415(api):
    client, _ = api
    response = _upload(client, "fake.txt", b"%PDF-1.4\nnot really text", mime="text/plain")
    assert response.status_code == 415


def test_empty_file_422(api):
    client, _ = api
    response = _upload(client, "empty.txt", b"", mime="text/plain")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_oversized_upload_413(api_client_factory):
    client, _ = api_client_factory(max_upload_mb=1)
    response = _upload(client, "huge.txt", b"x" * (1024 * 1024 + 128))
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


def test_tags_roundtrip(api):
    client, _ = api
    response = _upload(client, "policy.txt", POLICY_TEXT, tags="policy, hr,")
    assert response.status_code == 201
    assert response.json()["document"]["tags"] == ["policy", "hr"]
    assert client.get("/api/v1/documents").json()["items"][0]["tags"] == ["policy", "hr"]


def test_chunks_endpoint_shape_and_pagination(api):
    client, _ = api
    doc_id = _upload(client, "policy.txt", POLICY_TEXT).json()["document"]["doc_id"]
    response = client.get(f"/api/v1/documents/{doc_id}/chunks", params={"limit": 1, "offset": 0})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"items", "total"}
    assert body["total"] >= 1 and len(body["items"]) == 1
    assert set(body["items"][0]) == {
        "chunk_id",
        "doc_id",
        "text",
        "page",
        "section",
        "chunk_index",
        "token_count",
        "metadata",
    }
    assert body["items"][0]["doc_id"] == doc_id
    assert (
        client.get(f"/api/v1/documents/{doc_id}/chunks", params={"limit": 1, "offset": 99}).json()[
            "items"
        ]
        == []
    )


def test_chunks_unknown_document_404(api):
    client, _ = api
    assert client.get("/api/v1/documents/doc_missing/chunks").status_code == 404
