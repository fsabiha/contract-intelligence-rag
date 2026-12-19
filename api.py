import logging
import json
import re
import os
import secrets

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Header, Depends
from pydantic import BaseModel, Field

from contract_app import load_contracts
from answer_generation import generate_answer
from input_guard import validate_input


# --------------------------------------------------
# LOGGING
# --------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --------------------------------------------------
# API KEY AUTHENTICATION
# --------------------------------------------------

load_dotenv()
API_KEY = os.getenv("API_KEY")


def verify_api_key(x_api_key: str = Header(default="")):

    if not API_KEY:
        logger.error("API_KEY is not configured.")
        raise HTTPException(
            status_code=500,
            detail="API authentication is not configured."
        )

    if not secrets.compare_digest(x_api_key, API_KEY):
        logger.warning(
            "Security event: API authentication failed. "
            "Missing or invalid API key."
        )
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key."
        )
# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Contract Intelligence API",
    description="Secure Contract Search and RAG Question Answering",
    version="2.0.0"
)


# --------------------------------------------------
# LOAD CONTRACT DATA
# --------------------------------------------------

df = load_contracts()

# Standardize date column
df["expiration_date"] = pd.to_datetime(
    df["expiration_date"],
    errors="coerce"
)

# Standardize notice period
df["notice_period_days"] = pd.to_numeric(
    df["notice_period_days"],
    errors="coerce"
)

# Standardize automatic renewal values
df["auto_renew_verified"] = (
    df["auto_renew_verified"]
    .astype(str)
    .str.strip()
    .str.lower()
)


# --------------------------------------------------
# REQUEST VALIDATION
# --------------------------------------------------

class SearchRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=1000
    )


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=1000
    )


def validate_question(question: str) -> str:
    try:
        return validate_input(question)

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    question = question.strip()

    # Gate 1: Empty question
    if not question:
        raise HTTPException(
            status_code=400,
            detail="Please enter a valid question."
        )

    # Gate 2: Maximum length
    if len(question) > 1000:
        raise HTTPException(
            status_code=400,
            detail="Question exceeds the maximum allowed length."
        )

    # Gate 3: Reject null bytes and control characters
    if any(
        ord(char) < 32 and char not in "\t\n\r"
        for char in question
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid characters detected in the question."
        )

    return question


# --------------------------------------------------
# HOME ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Contract Intelligence API is running",
        "contracts_loaded": len(df),
        "version": "2.0.0"
    }


# --------------------------------------------------
# CONTRACT STATISTICS
# --------------------------------------------------

@app.get("/contracts/stats")
def contract_stats(api_key: str = Depends(verify_api_key)):

    return {
        "total_contracts": len(df),

        "automatic_renewal_contracts": int(
            df["auto_renew_verified"].isin(
                ["yes", "true", "1"]
            ).sum()
        ),

        "contracts_with_90_day_notice": int(
            (df["notice_period_days"] == 90).sum()
        ),

        "contracts_expiring_in_2027": int(
            (df["expiration_date"].dt.year == 2027).sum()
        )
    }


# --------------------------------------------------
# STRUCTURED SEARCH GATE
# --------------------------------------------------

@app.post("/contracts/search")
def search_contracts(
    request: SearchRequest,
    api_key: str = Depends(verify_api_key)
):

    question = validate_question(request.question)

    result = df.copy()
    filter_applied = False

    # Automatic renewal filter
    if (
        "automatic renewal" in question
        or "auto-renew" in question
    ):

        result = result[
            result["auto_renew_verified"].isin(
                ["yes", "true", "1"]
            )
        ]

        filter_applied = True

    # 90-day notice filter
    if (
        "90 days" in question
        or "90-day" in question
    ):

        result = result[
            result["notice_period_days"] == 90
        ]

        filter_applied = True

    # Expiration year filter
    if (
        re.search(r"\b2027\b", question)
        and (
            "expire" in question
            or "expiration" in question
        )
    ):

        result = result[
            result["expiration_date"].dt.year == 2027
        ]

        filter_applied = True

    # Unsupported structured query
    if not filter_applied:

        raise HTTPException(
            status_code=400,
            detail=(
                "This endpoint supports automatic renewal, "
                "90-day notice and 2027 expiry filters. "
                "Use /ask for other contract questions."
            )
        )

    # Convert records to JSON-compatible output
    records = json.loads(
        result.to_json(
            orient="records",
            date_format="iso"
        )
    )

    return {
        "total_matching_contracts": len(result),
        "contracts": records
    }


# --------------------------------------------------
# RAG QUESTION ANSWERING GATE
# --------------------------------------------------

@app.post("/ask")
def ask_contract_question(
    request: AskRequest,
    api_key: str = Depends(verify_api_key)
):

    question = validate_question(request.question)

    try:

        result = generate_answer(question)

        return {
            "question": question,
            "answer": result["answer"],
            "sources": result.get("sources", []),
            "status": result.get("status", "unknown")
        }

    except Exception:
        logger.exception("Contract API request failed.")

        raise HTTPException(
            status_code=500,
            detail="Unable to process your question currently."
        )
