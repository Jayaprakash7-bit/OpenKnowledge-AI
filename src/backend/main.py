import asyncio
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.generation.rag_generator import RAGGenerator


@asynccontextmanager
async def lifespan(app: FastAPI):

    with ThreadPoolExecutor(max_workers=1) as worker:

        loop = asyncio.get_running_loop()

        app.state.worker = worker

        app.state.generator = await loop.run_in_executor(
            worker,
            RAGGenerator
        )

        yield


app = FastAPI(
    title="OpenKnowledge AI",
    version="1.0.0",
    lifespan=lifespan
)


class QuestionRequest(BaseModel):

    question: str = Field(min_length=1, max_length=2000)

    organization: Literal[
        "all",
        "python",
        "fastapi",
        "pytorch",
        "scikit-learn"
    ] = "all"


@app.get("/")
def home():
    return {"name": "OpenKnowledge AI", "status": "online"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/organizations")
def organizations():

    return {
        "organizations": [
            "all",
            "python",
            "fastapi",
            "pytorch",
            "scikit-learn"
        ]
    }


@app.post("/ask")
async def ask(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty"
        )

    try:

        loop = asyncio.get_running_loop()

        return await loop.run_in_executor(
            app.state.worker,
            app.state.generator.generate,
            question,
            request.organization
        )

    except Exception as error:

        print(type(error).__name__)

        raise HTTPException(
            status_code=503,
            detail="Unable to generate an answer"
        ) from error