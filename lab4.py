import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables from .env file
load_dotenv()

MODEL = "gemini-3.6-flash"

# Automatically picks up GOOGLE_API_KEY from environment
client = genai.Client()

def ask_llm(user_prompt, system_prompt="You are a helpful assistant.",
            temperature=0.7, max_tokens=500):
    
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=temperature,
        max_output_tokens=max_tokens
    )
    
    response = client.models.generate_content(
        model=MODEL,
        contents=user_prompt,
        config=config
    )
    
    if hasattr(response, 'usage_metadata'):
        print("Token Usage:", response.usage_metadata)
        
    return response.text

# Test call
answer = ask_llm("Tell me about capitalism.")
print("\nResponse:")
print(answer)