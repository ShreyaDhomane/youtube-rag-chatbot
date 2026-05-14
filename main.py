from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi.responses import HTMLResponse

from rag import create_vector_db, ask_question

app = FastAPI()

# Allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Store chat history
chat_history = []


class VideoRequest(BaseModel):
    url: str


class QuestionRequest(BaseModel):
    question: str


@app.get("/", response_class=HTMLResponse)
def home():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.post("/load")
def load_video(data: VideoRequest):

    result = create_vector_db(data.url)

    return {
        "message": result
    }

@app.post("/ask")
def ask(data: QuestionRequest):
    answer = ask_question(data.question, chat_history)

    chat_history.append({
        "question": data.question,
        "answer": answer
    })

    return {"answer": answer}