"""Route dependencies for the shared clients created in the lifespan (app/main.py). Tests override them."""

from fastapi import Request

from app.ai.service import AIService
from app.fetchers.service import AppService
from app.storage.objects import ObjectStorage
from app.workers.queue import JobQueue


def get_app_service(request: Request) -> AppService:
    return request.app.state.app_service


def get_object_storage(request: Request) -> ObjectStorage:
    return request.app.state.storage


def get_job_queue(request: Request) -> JobQueue:
    return request.app.state.job_queue


def get_ai_service(request: Request) -> AIService:
    return request.app.state.ai_service
