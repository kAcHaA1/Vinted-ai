import os, base64, json
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import httpx

BASE = Path(__file__).parent
app = FastAPI(title="Vinted AI Assistant")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")

@app.get("/")
async def home():
    return FileResponse(BASE / "static" / "index.html")

@app.post("/api/generate")
async def generate(image: UploadFile = File(...)):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(503, "Brak klucza API OpenAI.")

    allowed = {"image/jpeg", "image/png", "image/webp"}
    if image.content_type not in allowed:
        raise HTTPException(400, "Dodaj zdjęcie JPG, PNG lub WEBP.")

    raw = await image.read()
    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(413, "Zdjęcie jest za duże. Limit 15 MB.")

    data_url = f"data:{image.content_type};base64,{base64.b64encode(raw).decode()}"

    prompt = """
Przeanalizuj zdjęcie ubrania do oferty Vinted. Zwróć wyłącznie poprawny JSON:
{
 "title": "krótki tytuł po polsku",
 "brand": "marka lub Nieznana",
 "size": "rozmiar lub Do potwierdzenia",
 "description": "opis w 1-2 zdaniach, zawierający rozmiar i stan",
 "condition": "stan lub Do potwierdzenia",
 "price_pln": "proponowana cena, np. 25 zł",
 "category": "kategoria",
 "questions": ["co użytkownik powinien potwierdzić"]
}
Nie zgaduj marki, rozmiaru ani stanu. Jeśli metka jest nieczytelna, wpisz
Do potwierdzenia. Nie oceniaj stanu, jeśli nie można go wiarygodnie
zobaczyć na zdjęciu. Cena jest orientacyjna, nie twierdź, że sprawdzono
ceny rynkowe. Bez hashtagów i ozdobników.
"""

    payload = {
        "model": os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_image", "image_url": data_url, "detail": "high"}
            ]
        }],
        "text": {"format": {"type": "json_object"}}
    }

    try:
        async with httpx.AsyncClient(timeout=90) as client:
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
        raise HTTPException(502, f"Błąd API OpenAI: {e.response.text[:500]}")
    except Exception as e:
        raise HTTPException(502, f"Błąd generowania: {str(e)}")
