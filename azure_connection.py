

import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv(override=True)

endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
api_key = os.getenv("AZURE_OPENAI_API_KEY")
deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")

# Validate configuration
if not endpoint or not api_key or not deployment:
    raise ValueError("Missing Azure configuration")

# Initialize Azure OpenAI v1 client
client = OpenAI(
    api_key=api_key,
    base_url=f"{endpoint.rstrip('/')}/openai/v1/"
)

print("Azure client initialized successfully!")

try:
    response = client.chat.completions.create(
        model=deployment,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful contract analysis assistant."
            },
            {
                "role": "user",
                "content": "What is an automatic renewal clause?"
            }
        ],
        temperature=0
    )

    print("\nAZURE OPENAI CONNECTION SUCCESSFUL")
    print("\nResponse:")
    print(response.choices[0].message.content)

except Exception as e:
    print("\nAzure API request failed:")
    print(type(e).__name__, str(e))
