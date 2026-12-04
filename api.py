
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import json

from contract_app import load_contracts
from answer_generation import generate_answer


app = FastAPI(
    title="Contract Intelligence API",
    description="Contract search and RAG question-answering system",
    version="1.0.0"
)

# Load contract data once when the API starts
df = load_contracts()


class SearchRequest(BaseModel):
    question: str


class AskRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {
        "message": "Contract Intelligence API is running",
        "contracts_loaded": len(df)
    }


@app.get("/contracts/stats")
def contract_stats():
    return {
        "total_contracts": len(df),
        "automatic_renewal_contracts": int(
            df["auto_renew_verified"].isin(["yes", "true", "1"]).sum()
        ),
        "contracts_with_90_day_notice": int(
            (df["notice_period_days"] == 90).sum()
        ),
        "contracts_expiring_in_2027": int(
            (df["expiration_date"].dt.year == 2027).sum()
        )
    }


@app.post("/contracts/search")
def search_contracts(request: SearchRequest):
    question = request.question.strip().lower()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Please enter a search question."
        )

    result = df.copy()
    filter_applied = False

    # Filter verified automatic-renewal contracts
    if "automatic renewal" in question or "auto-renew" in question:
        result = result[
            result["auto_renew_verified"].isin(["yes", "true", "1"])
        ]
        filter_applied = True

    # Filter contracts requiring exactly 90 days' notice
    if "90 days" in question or "90-day" in question:
        result = result[result["notice_period_days"] == 90]
        filter_applied = True

    # Filter contracts expiring in 2027
    if "2027" in question and (
        "expire" in question or "expiration" in question
    ):
        result = result[result["expiration_date"].dt.year == 2027]
        filter_applied = True

    if not filter_applied:
        raise HTTPException(
            status_code=400,
            detail="This endpoint supports automatic renewal, 90-day notice, and 2027 expiry filters. Use /ask for other questions."
        )

    # Convert DataFrame into JSON-compatible records
    records = json.loads(
        result.to_json(orient="records", date_format="iso")
    )

    return {
        "total_matching_contracts": len(result),
        "contracts": records
    }


@app.post("/ask")
def ask_contract_question(request: AskRequest):
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    try:
        answer = generate_answer(question)

        return {
            "question": question,
            "answer": answer
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error generating answer: {str(e)}"
        )
