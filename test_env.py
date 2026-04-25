import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

token = os.getenv("TELEGRAM_BOT_TOKEN")
ticker = os.getenv("DEFAULT_TICKER")

print(f"Token: {token[:10]}..." if token else "Token: Not found")
print(f"Default Ticker: {ticker}")
