import requests
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
import streamlit as st

# Load environment variables (for API keys)
load_dotenv()


# Function to use Groq API to find source
def find_source_with_groq(text):
    """
    Use Groq's API to attempt to find the source of the article.
    Returns the likely source if found, or a message if not found.
    """
    try:
        # Get the Groq API key from environment variables
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            return "Groq API key not configured. Please set up your GROQ_API_KEY environment variable."

        # Set up headers for Groq API request
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

        # Prepare the API call payload
        # Adjust the model name based on what's available in Groq
        payload = {
            "model": "llama3-70b-8192",  # Use the appropriate Groq model
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful assistant that identifies the source of news articles. You should only return the source information if you're reasonably confident. If you can't identify the source with confidence, state that clearly.",
                },
                {
                    "role": "user",
                    "content": f"Can you identify the likely source of this news article? Return only the source name and URL if you can identify it, or explain that you cannot determine the source with confidence. Article: {text[:1500]}...",
                },
            ],
            "temperature": 0.2,  # Lower temperature for more focused responses
        }

        # Make the API call to Groq
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=30,
        )

        if response.status_code == 200:
            source_info = response.json()["choices"][0]["message"]["content"]
            return source_info
        else:
            return (
                f"Error contacting Groq API: {response.status_code} - {response.text}"
            )

    except Exception as e:
        return f"Error using Groq API: {e}"


# Main function to verify article source
def verify_article_source(text):
    """
    Verify the source of an article using Groq API.
    """

    # Use Groq API
    groq_source = find_source_with_groq(text)

    # Check if Groq couldn't determine the source
    uncertain_phrases = [
        "cannot determine",
        "cannot identify",
        "not confident",
        "unable to",
        "insufficient information",
        "error",
    ]

    if any(phrase in groq_source.lower() for phrase in uncertain_phrases):
        return {
            "source_found": False,
            "source": "Unknown",
            "method": "generative_ai",
            "confidence": "low",
            "details": groq_source,
        }
    else:
        return {
            "source_found": True,
            "source": groq_source,
            "method": "generative_ai",
            "confidence": "medium",
        }
