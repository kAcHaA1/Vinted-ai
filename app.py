import os
import base64
import json
import secrets
from pathlib import Path

import httpx
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

BASE = Path(__file__).parent
app = FastAPI(title="Vinted AI Assistant")

# Hasło chroni całą aplikację, również zdjęcia i API.
@app.middleware("http")
async def password_protection(request: Request, call_next):
    username = os.getenv("VINTED_USERNAME")
    password = os.getenv("VINTED_PASSWORD")

    if not username or not password:
        return PlainTextResponse(
            "Aplikacja nie jest jeszcze skonfigurowana. Ustaw login i hasło w Render.",
            status_code=503
        )

    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Basic "):
        return PlainTextResponse(
            "Wymagane logowanie",
            status_code=401,
            headers={"WWW-Authenticate": 'Basic realm="Vinted AI"'}
        )

    try:
        decoded = base64.b64decode(auth[6:], validate=True).decode("utf-8")
        supplied_user, supplied_password = decoded.split(":", 1)
    except Exception:
        supplied_user, supplied_password = "", ""

    valid_user = secrets.compare_digest(supplied_user, username)
    valid_password = secrets.compare_digest(supplied_password, password)

    if not (valid_user and valid_password):
        return PlainTextResponse(
            "Nieprawidłowy login lub hasło",
            status_code=401,
            headers={"WWW-Authenticate": 'Basic realm="Vinted AI"'}
        )

    return await call_next(request)


app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


@app.get("/")
async def home():
    return FileResponse(BASE / "static" / "index.html")


@app.post("/api/generate")
async def generate(images: list[UploadFile] = File(...)):
    api_key = os.getenv("OPENAI_API_KEY").strip()
    if not api_key:
        raise HTTPException(503, "Brak klucza API OpenAI.")

    if not images or len(images) > 8:
        raise HTTPException(400, "Dodaj od 1 do 8 zdjęć.")

    content = []
    total_size = 0

    for image in images:
        allowed = {"image/jpeg", "image/png", "image/webp"}
        if image.content_type not in allowed:
            raise HTTPException(
                400,
                "Zdjęcia muszą być w formacie JPG, PNG lub WEBP."
            )

        raw = await image.read()
        total_size += len(raw)

        if total_size > 30 * 1024 * 1024:
            raise HTTPException(
                413,
                "Łączny rozmiar zdjęć nie może przekraczać 30 MB."
            )

        data_url = (
            f"data:{image.content_type};base64,"
            f"{base64.b64encode(raw).decode()}"
        )
        content.append({
            "type": "input_image",
            "image_url": data_url,
            "detail": "high"
        })

    prompt = """
Przeanalizuj wszystkie przesłane zdjęcia. Przedstawiają one to samo ubranie,
pokazane z różnych stron lub zbliżenia metek i szczegółów.

Zwróć wyłącznie poprawny JSON w języku polskim:
{
 "title": "krótki i konkretny tytuł",
 "brand": "marka lub Nieznana",
 "size": "rozmiar lub Do potwierdzenia",
 "description": "opis w 1-2 zdaniach, zawierający rozmiar i stan",
 "condition": "stan lub Do potwierdzenia",
 "price_pln": "proponowana cena, np. 25 zł",
 "category": "kategoria",
 "questions": ["informacje, które użytkownik powinien potwierdzić"]
}

Wykorzystaj wszystkie zdjęcia łącznie. Odczytuj markę i rozmiar z metek,
jeśli są czytelne. Nie zgaduj marki, rozmiaru ani stanu.
Jeśli nie można czegoś wiarygodnie ustalić, wpisz "Do potwierdzenia".
Nie twierdź, że sprawdzono aktualne ceny rynkowe.
Cena ma być orientacyjną propozycją. Opis ma być krótki i konkretny.
"""

    payload = {
        "model": os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                *content
            ]
        }],
        "text": {"format": {"type": "json_object"}}
    }

    try:
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                "https://api.openai.com/v1/responses",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json"
                },
                json=payload
            )

        response.raise_for_status()
        result = response.json()

        output = ""
        for item in result.get("output", []):
            for part in item.get("content", []):
                if part.get("type") == "output_text":
                    output += part.get("text", "")

        if not output:
            raise ValueError("Brak odpowiedzi modelu.")

        return json.loads(output)

    except httpx.HTTPStatusError as e:
        raise HTTPException(
            502,
            f"Błąd API OpenAI: {e.response.text[:500]}"
        )
    except Exception as e:
        raise HTTPException(502, f"Błąd generowania: {str(e)}")
