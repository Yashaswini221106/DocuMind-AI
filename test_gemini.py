
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

# Find the .env file
env_path = Path(__file__).with_name(".env")

print("Checking .env file...")

if not env_path.exists():
    print("ERROR: .env file is missing!")
    exit()

# Load API key
load_dotenv(dotenv_path=env_path)

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("ERROR: Gemini API key not found!")
    print("Check the variable name inside .env")
    exit()

print("API key found successfully!")

try:
    client = genai.Client(api_key=api_key)

    print("Connecting to Gemini...")

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents="Explain Python in three simple sentences."
    )

    print("\nGemini Response:")
    print(response.text)

    client.close()

except Exception as error:
    print("Connection failed:")
    print(error)
