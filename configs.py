PROFILES = {
    "deterministic": {
        "description": "Zero temperature — same output every run. Use for classification, extraction, facts.",
        "temperature": 0.0,
        "top_p": 1.0,
        "max_output_tokens": 256,
    },
    "production_safe": {
        "description": "Very low randomness — stable, consistent. Good for customer-facing APIs.",
        "temperature": 0.2,
        "top_p": 0.9,
        "max_output_tokens": 512,
    },
    "balanced": {
        "description": "Middle ground — reliable yet slightly varied. General-purpose default.",
        "temperature": 0.7,
        "top_p": 0.95,
        "max_output_tokens": 512,
    },
    "creative": {
        "description": "Higher variance — good for content generation and summarization.",
        "temperature": 1.2,
        "top_p": 1.0,
        "max_output_tokens": 1024,
    },
    "max_creative": {
        "description": "Maximum randomness — diverse, surprising outputs. Use for brainstorming.",
        "temperature": 2.0,
        "top_p": 1.0,
        "max_output_tokens": 1024,
    },
    "top_k_constrained": {
        "description": "Vocabulary-limited via top_k=40. Reduces rare-token surprises.",
        "temperature": 0.7,
        "top_p": 1.0,
        "top_k": 40,
        "max_output_tokens": 512,
    },
}

# Keys that map directly to Google GenerateContentConfig (exclude 'description')
_API_KEYS = {"temperature", "top_p", "top_k", "max_output_tokens"}


def api_kwargs(profile: dict) -> dict:
    """Strip non-API keys and return only what GenerateContentConfig accepts."""
    return {k: v for k, v in profile.items() if k in _API_KEYS}
