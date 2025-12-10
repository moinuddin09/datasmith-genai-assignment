# app/main.py
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pathlib import Path

app = FastAPI(title="DataSmith GenAI Assignment MVP")

# Mount static files at root /static and serve index at /
app.mount("/static", StaticFiles(directory="static"), name="static")

# import router
from app.routes import router as processing_router
app.include_router(processing_router)

# Simple root redirect to static index.html
@app.get("/", response_class=HTMLResponse)
def root():
    index_path = Path("static") / "index.html"
    if index_path.exists():
        return index_path.read_text(encoding="utf-8")
    return "<html><body><h3>Static index not found</h3></body></html>"
