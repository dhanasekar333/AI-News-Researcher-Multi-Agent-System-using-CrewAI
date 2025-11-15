"""
Reusable Gemini LLM for CrewAI - Copy this file to your project as llm.py

Usage:
    from llm import llm
    
    agent = Agent(
        role="Your Role",
        llm=llm,
        ...
    )
"""

import os
from dotenv import load_dotenv
from crewai.llms.base_llm import BaseLLM
import google.generativeai as genai

load_dotenv()

# Configure Gemini API
api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or os.getenv("MY_GEMINI_API_KEY")
if not api_key:
    raise ValueError("Please set GOOGLE_API_KEY, GEMINI_API_KEY, or MY_GEMINI_API_KEY in your .env file")
genai.configure(api_key=api_key)

# Disable CrewAI's auto-detection for other providers
os.environ["OPENAI_API_KEY"] = "dummy"
os.environ["ANTHROPIC_API_KEY"] = "dummy"


class GeminiLLM(BaseLLM):
    """Simple Gemini LLM wrapper for CrewAI"""
    
    def __init__(self, model_name="gemini-2.0-flash", **kwargs):
        super().__init__(model=model_name, **kwargs)
        self.model = genai.GenerativeModel(model_name)
    
    def call(self, prompt, **kwargs):
        """Convert CrewAI prompt format and call Gemini API"""
        # Extract text from prompt (handles string, list, or dict formats)
        if isinstance(prompt, list):
            prompt_text = "\n".join(
                msg.get('content', msg.get('text', str(msg))) if isinstance(msg, dict) else str(msg)
                for msg in prompt
            )
        elif isinstance(prompt, dict):
            prompt_text = prompt.get('content', prompt.get('text', str(prompt)))
        else:
            prompt_text = str(prompt)
        
        response = self.model.generate_content(prompt_text)
        return response.text


# Initialize LLM instance - change model_name to use different Gemini models
# Available models: gemini-2.0-flash, gemini-2.5-flash, gemini-2.5-pro, etc.
llm = GeminiLLM(model_name="gemini-2.0-flash")

