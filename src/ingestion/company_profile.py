import os
import json
import logging
import anthropic
from pydantic import BaseModel, ValidationError
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Load .env variables (including ANTHROPIC_API_KEY)
load_dotenv()

# Upper bound of the answer; a one-sentence description takes less than 100 tokens
MAX_OUTPUT_TOKENS = 1_000

CACHE_FILE = os.path.join('data', 'processed', 'company_profiles_cache.json')

# Descriptions returned when no profile could be generated; never cached
FALLBACK_DESCRIPTIONS = (
    "No description available.",
    "Error fetching description.",
    "Failed to parse description.",
)

class CompanyProfile(BaseModel):
    full_name: str
    description: str

def load_cache() -> dict:
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load company profile cache: {e}")
    return {}

def save_cache(cache: dict):
    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    try:
        with open(CACHE_FILE, 'w', encoding='utf-8') as f:
            json.dump(cache, f, indent=2)
    except Exception as e:
        logger.error(f"Failed to save company profile cache: {e}")

def fetch_company_profile(ticker: str, company_name: str, model: str) -> dict:
    """
    Fetches a brief description using Claude given the ticker and known company name.
    Utilizes a local cache to avoid redundant API calls.

    Args:
        ticker (str): Ticker symbol.
        company_name (str): Known company name.
        model (str): Claude model id (`company_profile_model` in config/settings.yaml).

    Returns:
        dict: {"full_name": str, "description": str}
    """
    cache = load_cache()
    if ticker in cache:
        return cache[ticker]
        
    api_key = os.environ.get('ANTHROPIC_API_KEY')
    if not api_key:
        logger.warning(f"ANTHROPIC_API_KEY not found. Cannot fetch profile for {ticker}.")
        return {"full_name": company_name, "description": "No description available."}
        
    try:
        client = anthropic.Anthropic(api_key=api_key)
        
        prompt = f"Provide a 1-sentence brief description for the German stock '{company_name}' (Ticker symbol '{ticker}')."
        
        response = client.messages.create(
            model=model,
            max_tokens=MAX_OUTPUT_TOKENS,
            thinking={'type': 'disabled'},
            messages=[{'role': 'user', 'content': prompt}],
            output_config={
                'format': {'type': 'json_schema', 'schema': anthropic.transform_schema(CompanyProfile)},
            },
        )
        text = ''.join(block.text for block in response.content if block.type == 'text')

        try:
            profile_data = CompanyProfile.model_validate_json(text).model_dump()
            profile_data['full_name'] = company_name # Enforce the known correct name
        except ValidationError:
            logger.error(f"Failed to parse Claude response for {ticker} (stop reason {response.stop_reason}): {text}")
            return {"full_name": company_name, "description": "Failed to parse description."}
            
        # Cache and save
        cache[ticker] = profile_data
        save_cache(cache)
        
        return profile_data
        
    except anthropic.APIError as e:
        logger.error(f"Error fetching company profile for {ticker} from Claude: {e}")
        return {"full_name": company_name, "description": "Error fetching description."}
