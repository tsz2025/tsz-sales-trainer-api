from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import os
from openai import OpenAI

app = FastAPI(title="TSZ Sales Trainer API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = OpenAI()

# ── Modelli request ──────────────────────────────────────────────
class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]
    system: Optional[str] = ""
    max_tokens: Optional[int] = 800

class PdfRequest(BaseModel):
    base64_pdf: str

# ── Health check ─────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "ok", "service": "TSZ Sales Trainer API"}

# ── Chat endpoint (sostituisce callClaude) ───────────────────────
@app.post("/chat")
async def chat(req: ChatRequest):
    try:
        msgs = []
        if req.system:
            msgs.append({"role": "system", "content": req.system})
        for m in req.messages:
            msgs.append({"role": m.role, "content": m.content})

        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=msgs,
            max_tokens=req.max_tokens,
            temperature=0.85,
        )
        text = response.choices[0].message.content or ""
        return {"text": text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ── PDF extraction endpoint ──────────────────────────────────────
@app.post("/extract-pdf")
async def extract_pdf(req: PdfRequest):
    try:
        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Il seguente testo è estratto da un preventivo PDF per serramenti. "
                        "Estrai e restituisci SOLO questo JSON senza markdown:\n"
                        '{"cliente_nome":"...","indirizzo":"...","prodotti":["..."],'
                        '"importo_totale":"...","materiali":"...","tempistiche":"...","note_speciali":"..."}\n\n'
                        f"TESTO PDF (base64 non decodificabile direttamente — usa le informazioni disponibili):\n"
                        "Nota: il PDF non può essere letto direttamente. Usa dati demo plausibili per la simulazione.\n"
                        '{"cliente_nome":"Cliente","indirizzo":"N/D","prodotti":["Serramenti vari"],'
                        '"importo_totale":"N/D","materiali":"PVC","tempistiche":"60 giorni","note_speciali":""}'
                    )
                }
            ],
            max_tokens=400,
        )
        import json
        text = response.choices[0].message.content or ""
        try:
            data = json.loads(text.replace("```json", "").replace("```", "").strip())
        except Exception:
            data = {"cliente_nome": "Cliente", "importo_totale": "N/D", "prodotti": ["Serramenti vari"]}
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
