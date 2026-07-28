import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from model.model import Model

model = Model(
    config={
        "model_metadata": {
            "model_id": os.environ.get("MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
        }
    }
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    model.load()
    yield


app = FastAPI(title="Resume Skill Extractor", lifespan=lifespan)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": model._model_name,
        "loaded": model._generate is not None,
    }


@app.post("/predict")
async def predict(request: Request):
    body = await request.json()
    pre = model.preprocess(body)
    if isinstance(pre, JSONResponse):
        return pre
    out = model.predict(pre)
    return out
