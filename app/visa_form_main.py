from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.schemas.production_extraction import ProductionReadinessResponse
from app.schemas.visa_form_reading import VisaFormJob, VisaFormReadRequest, VisaFormReadResponse
from app.services.visa_form_reading import VisaFormReadingService


def create_visa_form_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    service = VisaFormReadingService(settings)

    @asynccontextmanager
    async def lifespan(_):
        try:
            service.initialize()
            yield
        finally:
            service.close()

    app = FastAPI(title="Internal GPU Visa Form Reader", lifespan=lifespan)
    app.state.service = service
    prefix = "/internal/v1/visa-forms"

    @app.get(prefix + "/readiness", response_model=ProductionReadinessResponse)
    def readiness():
        return service.readiness()

    @app.post(prefix + "/jobs", response_model=VisaFormJob)
    def submit(payload: VisaFormReadRequest):
        try:
            return service.submit(payload)
        except TimeoutError as error:
            raise HTTPException(429, str(error)) from error
        except RuntimeError as error:
            raise HTTPException(503, str(error)) from error

    @app.get(prefix + "/jobs/{job_id}", response_model=VisaFormReadResponse)
    def collect(job_id: str):
        try:
            return service.collect(job_id)
        except KeyError as error:
            raise HTTPException(404, str(error)) from error
        except TimeoutError as error:
            raise HTTPException(504, str(error)) from error
        except (RuntimeError, ValueError) as error:
            raise HTTPException(502, str(error)) from error

    return app


app = create_visa_form_app()
