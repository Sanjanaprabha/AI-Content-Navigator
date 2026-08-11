import os
from dotenv import load_dotenv

load_dotenv()

Api_KEY = os.getenv("OPENAI_API_KEY")

if not Api_KEY:
    raise ValueError("OPENAI_API_KEY is not set")