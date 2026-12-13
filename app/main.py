from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.models import utcnow
from app.routers import chat, orders, refunds
from app.services import Conflict, NotFound

# Schema creation and seeding are NOT done here. With several workers, each one
# would race to create tables. Run `python -m app.seed` once instead
# (docker-compose does this in the `init` service).


def create_app() -> FastAPI:
    app = FastAPI(title="RefundGuard", version="0.1.0")
    app.state.clock = utcnow
    app.state.agent = None  # built lazily by routers.chat.get_agent
    app.include_router(orders.router)
    app.include_router(refunds.router)
    app.include_router(chat.router)

    @app.exception_handler(NotFound)
    async def not_found(_: Request, exc: NotFound):
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(Conflict)
    async def conflict(_: Request, exc: Conflict):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.get("/health")
    def health():
        return {"status": "ok"}

    return app


app = create_app()
