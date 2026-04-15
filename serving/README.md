# Serving Layer (C1, C2)

Online inference and API serving components.

Paper mapping:
- Section III-D (serving/integration)
- Section IV-E (deployment and inference behavior)

Key paths:
- `api/`: FastAPI application and routers
- `cache/`: Redis client/config helpers for online cache access
- `dashboard/`: lightweight dashboard app
