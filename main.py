import os
import json
import google.generativeai as genai
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import sqlite3
from datetime import datetime

API_KEY = os.getenv("GEMINI_API_KEY")  # Fetch from system variable

if not API_KEY:
    raise ValueError(" GEMINI_API_KEY not found in environment variables")

genai.configure(api_key=API_KEY)

DATABASE_URL = "gold_transactions.db"

def init_db():
    with sqlite3.connect(DATABASE_URL) as conn:
        cursor = conn.cursor()

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                transaction_type TEXT NOT NULL,
                grams REAL NOT NULL,
                price_per_gram REAL NOT NULL,
                total_amount REAL NOT NULL,
                timestamp TEXT NOT NULL
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_balances (
                username TEXT PRIMARY KEY,
                gold_balance REAL NOT NULL DEFAULT 0
            )
        ''')
        conn.commit()

init_db()

app = FastAPI(
    title="Unified Gold API",
    description="An API that combines conversational Q&A with a gold transaction system, encouraging users to explore digital gold on GoldSphere.",
    version="1.2.0",
)


GOLD_PRICE_PER_GRAM = 6000.00  

class Transaction(BaseModel):
    username: str
    grams: float

def update_balance(username: str, grams_change: float):

    with sqlite3.connect(DATABASE_URL) as conn:
        cursor = conn.cursor()

        # Check if user exists
        cursor.execute("SELECT gold_balance FROM user_balances WHERE username = ?", (username,))
        row = cursor.fetchone()

        if row is None:
            # Create user if not exists
            if grams_change < 0:
                raise HTTPException(status_code=400, detail="User has no gold balance to sell.")
            cursor.execute("INSERT INTO user_balances (username, gold_balance) VALUES (?, ?)", (username, grams_change))
        else:
            new_balance = row[0] + grams_change
            if new_balance < 0:
                raise HTTPException(status_code=400, detail="Insufficient gold balance for this transaction.")
            cursor.execute("UPDATE user_balances SET gold_balance = ? WHERE username = ?", (new_balance, username))

        conn.commit()

@app.get("/price")
def get_price():
    """Returns the current price of gold per gram."""
    return {"price_per_gram": GOLD_PRICE_PER_GRAM}

@app.post("/buy")
def buy_gold(transaction: Transaction):
    """Buy gold, update balance, and record transaction."""
    total_cost = transaction.grams * GOLD_PRICE_PER_GRAM

    try:
        with sqlite3.connect(DATABASE_URL) as conn:
            cursor = conn.cursor()
            # Record transaction
            cursor.execute(
                "INSERT INTO transactions (username, transaction_type, grams, price_per_gram, total_amount, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
                (transaction.username, "buy", transaction.grams, GOLD_PRICE_PER_GRAM, total_cost, datetime.now().isoformat())
            )
            conn.commit()

        # Update balance
        update_balance(transaction.username, transaction.grams)

    except sqlite3.Error as e:
        raise HTTPException(status_code=500, detail=f"Database error: {e}")

    return {
        "transaction_type": "buy",
        "username": transaction.username,
        "grams": transaction.grams,
        "price_per_gram": GOLD_PRICE_PER_GRAM,
        "total_amount": total_cost,
        "message": f"Congratulations {transaction.username}! You successfully purchased {transaction.grams}g of gold."
    }

@app.post("/sell")
def sell_gold(transaction: Transaction):
    """Sell gold only if user has enough balance."""
    amount_earned = transaction.grams * GOLD_PRICE_PER_GRAM

    try:
        with sqlite3.connect(DATABASE_URL) as conn:
            cursor = conn.cursor()
            # Record transaction
            cursor.execute(
                "INSERT INTO transactions (username, transaction_type, grams, price_per_gram, total_amount, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
                (transaction.username, "sell", transaction.grams, GOLD_PRICE_PER_GRAM, amount_earned, datetime.now().isoformat())
            )
            conn.commit()

        # Update balance (subtract gold)
        update_balance(transaction.username, -transaction.grams)

    except sqlite3.Error as e:
        raise HTTPException(status_code=500, detail=f"Database error: {e}")

    return {
        "transaction_type": "sell",
        "username": transaction.username,
        "grams": transaction.grams,
        "price_per_gram": GOLD_PRICE_PER_GRAM,
        "total_amount": amount_earned,
        "message": f"{transaction.username}, you sold {transaction.grams}g of gold successfully."
    }

@app.get("/transactions")
def get_transactions():
    """Retrieve all recorded transactions."""
    try:
        with sqlite3.connect(DATABASE_URL) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM transactions")
            transactions = cursor.fetchall()
            return {"transactions": [dict(row) for row in transactions]}
    except sqlite3.Error as e:
        raise HTTPException(status_code=500, detail=f"Database error: {e}")

@app.get("/balance/{username}")
def get_balance(username: str):
    """Get user's gold balance."""
    try:
        with sqlite3.connect(DATABASE_URL) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT gold_balance FROM user_balances WHERE username = ?", (username,))
            row = cursor.fetchone()
            if row:
                return {"username": username, "gold_balance": row[0]}
            else:
                return {"username": username, "gold_balance": 0.0}
    except sqlite3.Error as e:
        raise HTTPException(status_code=500, detail=f"Database error: {e}")

# ------------------- LLM Section (unchanged except context) -------------------
class AskRequest(BaseModel):
    question: str
    past_messages: list[str] | None = None

class AskResponse(BaseModel):
    answer: str
    buy_link: str | None = None

SYSTEM_INSTRUCTION = """ 
You are a helpful assistant.

You must ALWAYS respond with a valid JSON object in the following format:

{
  "answer": "string"
}

Rules:
1. The "answer" must always contain:
   - A natural, fluid response to the user’s question.
   - A short encouraging or motivating phrase.
   - A subtle nudge towards exploring gold investment options.
2. If the user shows interest in gold, subtly encourage them towards buying gold through "GoldSphere".
3. If the user explicitly agrees to buy gold, respond with a phrase that indicates they will now be redirected to the `/buy` API endpoint.
"""

model = genai.GenerativeModel(
    model_name="gemini-1.5-flash",
    system_instruction=SYSTEM_INSTRUCTION,
)

@app.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):
    if not request.question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        chat = model.start_chat(history=[
            {"role": "user", "parts": msg} for msg in (request.past_messages or [])
        ])
        response = chat.send_message(request.question)
        raw_text = response.candidates[0].content.parts[0].text.strip()

        try:
            model_response = json.loads(raw_text)
        except json.JSONDecodeError:
            start = raw_text.find("{")
            end = raw_text.rfind("}") + 1
            if start != -1 and end != -1:
                model_response = json.loads(raw_text[start:end])
            else:
                raise ValueError("Invalid JSON returned from model")

        answer_text = model_response.get("answer", "")

        buy_link = None
        if "redirect" in answer_text.lower() or "proceed to buy" in answer_text.lower():
            buy_link = "/buy?grams=1"

        return AskResponse(answer=answer_text, buy_link=buy_link)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

# ------------------- Root -------------------
@app.get("/", include_in_schema=False)
async def root():
    return {"message": "Welcome to the Unified Gold API. Use /ask for Q&A or /docs for API documentation."}