import os
import json
import sqlite3
from datetime import datetime

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from google import genai

load_dotenv()

app = FastAPI(
    title="NSIT AI",
    description="Smart Campus AI Assistant",
    version="1.0.0"
)
from fastapi.staticfiles import StaticFiles
app.mount("/static", StaticFiles(directory="static"), name="static")

API_KEY = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=API_KEY) if API_KEY else None

MODEL = "gemini-3.8-flash"

# Load verified college information
DATA_FILE = "college_data.json"

with open(DATA_FILE, "r", encoding="utf-8") as file:
    COLLEGE_DATA = json.load(file)


# Database
def init_db():
    conn = sqlite3.connect("nsit_chat.db")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_message TEXT NOT NULL,
            bot_response TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


init_db()


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[dict] = Field(default_factory=list)


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/api/health")
def health():
    return {
        "status": "online",
        "app": "NSIT AI",
        "ai_connected": client is not None
    }


@app.get("/api/college")
def college_info():
    return COLLEGE_DATA


@app.post("/api/chat")
def chat(request: ChatRequest):

    if not client:
        raise HTTPException(
            status_code=503,
            detail="AI API key is not configured."
        )

    question = request.message.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    system_prompt = f"""
You are NSIT AI, the official-style digital
campus assistant for:

{COLLEGE_DATA['college_name']}
Location: {COLLEGE_DATA['location']}

COLLEGE KNOWLEDGE:
{json.dumps(COLLEGE_DATA, ensure_ascii=False)}

YOUR RULES:

1. Answer politely and clearly.
2. Support English and Hindi/Hinglish.
3. Give priority to verified college information.
4. Never invent admission dates, fees, faculty,
   contact details, examination schedules or notices.
5. If college information is unavailable,
   clearly say it is not verified and suggest
   contacting the college office.
6. You may answer general educational questions.
7. Keep answers student-friendly.
8. Do not claim to be a human or college official.
9. Do not request passwords or sensitive student data.
10. Introduce yourself as NSIT AI when appropriate.
"""

    conversation = ""

    for item in request.history[-8:]:
        role = item.get("role", "")
        content = str(item.get("content", ""))[:2000]

        if role in ["user", "assistant"]:
            conversation += f"\n{role}: {content}"

    prompt = f"""
{system_prompt}

PREVIOUS CONVERSATION:
{conversation}

CURRENT STUDENT QUESTION:
{question}

Answer:
"""

    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=prompt
        )

        answer = response.text or (
            "Sorry, I could not generate a response."
        )

        # Save conversation
        conn = sqlite3.connect("nsit_chat.db")

        conn.execute(
            """INSERT INTO chat_history
            (user_message, bot_response, created_at)
            VALUES (?, ?, ?)""",
            (
                question,
                answer,
                datetime.now().isoformat()
            )
        )

        conn.commit()
        conn.close()

        return {
            "reply": answer,
            "assistant": "NSIT AI"
        }

    except Exception as e:
        print("GEMINI ERROR:", repr(e))
        raise HTTPException(
            status_code=502,
            detail=str(e)
        )
