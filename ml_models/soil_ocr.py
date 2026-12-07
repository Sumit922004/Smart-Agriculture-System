import base64
import json
import re
import requests
from config import Config


def extract_soil_values_from_image(image_bytes, mime_type='image/jpeg'):
    """
    Send a photographed Soil Health Card / soil test report to Gemini's
    vision model and extract N, P, K and pH as structured values, so a
    farmer can photograph their existing paper report instead of typing
    numbers in by hand.

    Requires GEMINI_API_KEY (the same key already used by the chatbot) to
    be configured. Returns {'error': <message>} if the key is missing or
    extraction fails for any reason -- callers should fall back to manual
    entry rather than blocking on this.
    """
    api_key = Config.GEMINI_API_KEY
    if not api_key:
        return {'error': 'Soil report scanning needs a Gemini API key configured on the server (GEMINI_API_KEY). Please enter values manually below.'}

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={api_key}"
    headers = {'Content-Type': 'application/json'}

    prompt = (
        "This is a photo of an Indian Soil Health Card or a soil testing lab report. "
        "Read the values for Nitrogen (N), Phosphorus (P), Potassium (K) -- typically in kg/ha or mg/kg -- "
        "and Soil pH. "
        "Respond with ONLY a JSON object and nothing else, in exactly this shape: "
        '{"N": <number or null>, "P": <number or null>, "K": <number or null>, "ph": <number or null>, "notes": "<short note, e.g. about units, or empty string>"}. '
        "Use null for any field that is not visible or not present on the report. "
        "If the image is clearly not a soil report, set all four fields to null and explain briefly in notes."
    )

    image_b64 = base64.b64encode(image_bytes).decode('utf-8')

    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": mime_type, "data": image_b64}}
            ]
        }]
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=25)
        if response.status_code != 200:
            print(f"Gemini Vision API returned error code {response.status_code}: {response.text}")
            return {'error': 'The vision model could not process this image right now. Please enter values manually.'}

        result = response.json()
        text = result['candidates'][0]['content']['parts'][0]['text']

        cleaned = text.strip()
        if cleaned.startswith('```'):
            cleaned = re.sub(r'^```(json)?', '', cleaned).strip()
            cleaned = cleaned.rstrip('`').strip()

        parsed = json.loads(cleaned)

        n, p, k, ph = parsed.get('N'), parsed.get('P'), parsed.get('K'), parsed.get('ph')
        if n is None and p is None and k is None and ph is None:
            return {'error': parsed.get('notes') or "Couldn't read any soil values from this image. Please enter values manually."}

        return {
            'N': n,
            'P': p,
            'K': k,
            'ph': ph,
            'notes': parsed.get('notes', '')
        }
    except (KeyError, IndexError):
        return {'error': "Couldn't parse a response from the vision model. Please enter values manually."}
    except json.JSONDecodeError:
        return {'error': "The vision model's response wasn't valid data. Please enter values manually."}
    except requests.exceptions.RequestException as e:
        print(f"Gemini Vision API request failed: {e}")
        return {'error': 'Network error while contacting the vision model. Please enter values manually.'}
