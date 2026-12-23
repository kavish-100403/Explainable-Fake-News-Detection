import requests
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
import streamlit as st

# Load environment variables (for API keys)
load_dotenv()


# Groq retires models regularly: https://console.groq.com/docs/deprecations
# Set GROQ_MODEL in .env to switch models without editing the code.
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


class SourceLookupError(Exception):
    """Raised when the Groq API could not be used to look up a source."""


# Function to use Groq API to find source
def find_source_with_groq(text):
    """
    Use Groq's API to attempt to find the source of the article and analyze its credibility.
    Returns the model's response text. Raises SourceLookupError if the request fails.
    """
    try:
        # Get the Groq API key from environment variables
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise SourceLookupError(
                "Groq API key not configured. Please set up your GROQ_API_KEY environment variable."
            )

        # Set up headers for Groq API request
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

        # Extract a reasonable sample of text (first ~1500 chars for efficiency)
        text_sample = text[:1500] + ("..." if len(text) > 1500 else "")

        # Create a more robust system prompt
        system_prompt = """You are an expert fact-checker and source verification specialist who helps identify the origins of news articles and assess their credibility.
        
Your primary tasks are:
1. Identify the original source of the provided news article by analyzing its content, style, and any mentioned attributions
2. Search your knowledge for information about this source and its reputation
3. Analyze the content for markers of credibility or potential misinformation
4. Provide a structured, evidence-based assessment

IMPORTANT GUIDELINES:
- Be specific about sources - provide names of publications, agencies, or authors when possible
- Consider whether the content matches the known reporting style and topics of the claimed source
- Look for factual inconsistencies, exaggerated claims, or emotionally manipulative language
- For likely authentic news, identify the specific publication and any available attribution
- For potential misinformation, explain specific red flags or inconsistencies detected
- If you cannot determine the source with confidence, clearly state this fact

RESPOND ONLY WITH A JSON OBJECT IN THIS STRUCTURE:
{
  "source_name": "Name of publication/outlet or 'Unknown'",
  "source_url": "Associated website if known or 'Unknown'",
  "source_reliability": "High/Medium/Low/Unknown",
  "authenticity_assessment": "Likely authentic/Potentially misleading/Cannot determine",
  "reasoning": "Detailed explanation of your assessment with specific evidence from the text",
  "red_flags": "List any concerning elements if applicable, otherwise 'None detected'"
}"""

        # Create a more specific user prompt
        user_prompt = f"""Analyze this news article and determine its original source. Then assess whether it appears to be authentic reporting or potential misinformation.

News article text:
"{text_sample}"

Provide your complete analysis following the required response structure. If the information matches a known news outlet's reporting style and content, identify that source. If you detect any signs of misinformation such as emotional manipulation, false claims, or inappropriate style for news reporting, explain these issues in detail."""

        # Prepare the API call payload
        payload = {
            "model": os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            "temperature": 0.2,  # Lower temperature for more focused responses
            "max_tokens": 2048,  # Allow a detailed response
            "response_format": {"type": "json_object"},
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
            raise SourceLookupError(
                f"Error contacting Groq API: {response.status_code} - {response.text}"
            )

    except SourceLookupError:
        raise
    except Exception as e:
        raise SourceLookupError(f"Error using Groq API: {e}") from e


# Main function to verify article source
def verify_article_source(text):
    """
    Verify the source of an article using Groq API.
    Returns a structured dict with source information and analysis.
    """
    # Use Groq API
    try:
        groq_response = find_source_with_groq(text)
    except SourceLookupError as e:
        return {
            "source_found": False,
            "source": "Unknown",
            "method": "generative_ai",
            "confidence": "low",
            "details": str(e),
            "authenticity": "Cannot determine",
            "red_flags": "Unable to assess",
        }

    try:
        # Try to parse the response as JSON
        import json
        import re

        # Extract JSON if it's within a code block or directly in text
        json_match = re.search(r"{.*}", groq_response, re.DOTALL)
        if json_match:
            source_data = json.loads(json_match.group(0))

            # Check if we have the expected JSON structure
            if (
                "source_name" in source_data
                and "authenticity_assessment" in source_data
            ):
                source_found = source_data["source_name"] != "Unknown"
                source_text = f"{source_data['source_name']}"
                if source_data.get("source_url", "Unknown") != "Unknown":
                    source_text += f" ({source_data['source_url']})"

                reliability = source_data.get("source_reliability", "Unknown").lower()
                confidence = "low"
                if reliability == "high":
                    confidence = "high"
                elif reliability == "medium":
                    confidence = "medium"

                # Models may return red flags as a list instead of a string
                red_flags = source_data.get("red_flags") or "None detected"
                if isinstance(red_flags, list):
                    red_flags = "; ".join(str(flag) for flag in red_flags)

                return {
                    "source_found": source_found,
                    "source": source_text,
                    "method": "generative_ai",
                    "confidence": confidence,
                    "details": source_data.get("reasoning", ""),
                    "authenticity": source_data.get("authenticity_assessment", ""),
                    "red_flags": red_flags,
                }

        # Fallback to text parsing if JSON parsing fails
        uncertain_phrases = [
            "cannot determine",
            "cannot identify",
            "not confident",
            "unable to",
            "insufficient information",
            "error",
            "unknown",
        ]

        if any(phrase in groq_response.lower() for phrase in uncertain_phrases):
            return {
                "source_found": False,
                "source": "Unknown",
                "method": "generative_ai",
                "confidence": "low",
                "details": groq_response,
                "authenticity": "Cannot determine",
                "red_flags": "Unable to assess",
            }
        else:
            return {
                "source_found": True,
                "source": groq_response[:100] + "..."
                if len(groq_response) > 100
                else groq_response,
                "method": "generative_ai",
                "confidence": "medium",
                "details": groq_response,
                "authenticity": "See details",
                "red_flags": "See details",
            }
    except Exception as e:
        # If anything goes wrong with parsing, return the raw response
        return {
            "source_found": True,
            "source": groq_response[:100] + "..."
            if len(groq_response) > 100
            else groq_response,
            "method": "generative_ai",
            "confidence": "medium",
            "details": groq_response,
            "error": str(e),
        }
