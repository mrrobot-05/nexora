"""FastAPI application factory.

Contract: create_app() -> FastAPI with CORS from settings.cors_origins, error
handlers mapping core.errors.NexoraError to JSON via error_to_response, and
routers mounted under /api/v1. GET /health is liveness/readiness.
"""
# TODO(stage-7): implement create_app(), /health and exception handlers.
