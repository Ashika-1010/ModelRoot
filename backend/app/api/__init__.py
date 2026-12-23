"""FastAPI API routers for ModelRoot (M28)."""

from app.api.analyses import router as analyses_router
from app.api.datasets import router as datasets_router
from app.api.health import router as health_router
from app.api.meta import router as meta_router

__all__ = [
    "analyses_router",
    "datasets_router",
    "health_router",
    "meta_router",
]
