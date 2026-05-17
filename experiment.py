import time
import os
from dotenv import load_dotenv
import google.genai as genai
from google.genai import types
from configs import PROFILES, api_kwargs

load_dotenv()

MODEL = "gemini-3.1-flash-lite"
API_KEY_ENV = "GOOGLE_API_KEY"

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer concisely and directly. "
    "Do not add disclaimers or meta-commentary."
)

_client: genai.Client | None = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        api_key = os.environ.get(API_KEY_ENV)
        if not api_key:
            raise EnvironmentError(f"{API_KEY_ENV} environment variable is not set.")
        _client = genai.Client(api_key=api_key)
    return _client


def run_experiment(prompt: str, profiles: dict = PROFILES) -> list[dict]:
    """
    Run `prompt` through each parameter profile and return a list of result dicts.

    Each result contains:
      profile_name, description, params, output, input_tokens,
      output_tokens, cache_read_tokens, latency_ms
    """
    client = _get_client()
    results = []

    for name, profile in profiles.items():
        kwargs = api_kwargs(profile)

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            **kwargs,
        )

        start = time.monotonic()
        response = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=config,
        )
        latency_ms = round((time.monotonic() - start) * 1000)

        usage = response.usage_metadata
        results.append(
            {
                "profile_name": name,
                "description": profile.get("description", ""),
                "params": kwargs,
                "output": response.text or "",
                "input_tokens": usage.prompt_token_count or 0,
                "output_tokens": usage.candidates_token_count or 0,
                "cache_read_tokens": 0,
                "latency_ms": latency_ms,
            }
        )

    return results
