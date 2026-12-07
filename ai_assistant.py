import requests
import json
import re
import os
from config import Config

# Detailed local expert farming QA database
LOCAL_QA = [
    {
        'keywords': [r'hello', r'hi', r'hey', r'greetings', r'good morning', r'good afternoon'],
        'response': "Hello! I am your AI Farming Assistant. I can help you with crop advice, soil health, fertilizer application, leaf disease management, and yield optimization. What would you like to ask today?"
    },
    {
        'keywords': [r'who are you', r'what can you do', r'help', r'capabilities'],
        'response': "I am an AI Farming Assistant specialized in agronomy and smart agriculture. Here is what I can do:\n\n"
                    "1. **Crop Health**: Explain symptoms of Blight, Rust, or Rot and suggest organic/chemical treatments.\n"
                    "2. **Fertilizer Info**: Advise on Nitrogen, Phosphorus, Potassium (NPK) deficiencies and recommend Urea, DAP, or MOP.\n"
                    "3. **Soil Management**: Help you adjust soil pH, improve drainage, or choose a soil type.\n"
                    "4. **Smart Tips**: Give crop-specific tips (e.g., Rice water levels, Cotton spacing).\n\n"
                    "Feel free to ask questions like: *'How do I treat tomato blight?'* or *'What does nitrogen deficiency look like?'*"
    },
    {
        'keywords': [r'blight', r'early blight', r'late blight', r'tomato blight', r'potato blight'],
        'response': "### Leaf Blight Management Guide\n\n"
                    "Blight is a fungal disease caused by *Alternaria solani* (Early Blight) or *Phytophthora infestans* (Late Blight). It is common in potatoes and tomatoes.\n\n"
                    "**1. Symptoms:**\n"
                    "- **Early Blight**: Concentric dark spots ('target-board' appearance) on older, lower leaves.\n"
                    "- **Late Blight**: Large water-soaked black spots with white velvet fuzzy undersides under humid conditions. Can destroy plants in days.\n\n"
                    "**2. Organic Treatment:**\n"
                    "- Spray copper fungicides or bio-fungicides containing *Bacillus subtilis*.\n"
                    "- Prune lower branches to prevent soil spores from splashing onto leaves. Mulch heavily.\n\n"
                    "**3. Chemical Treatment:**\n"
                    "- Apply protective fungicides like **Chlorothalonil** or **Mancozeb** weekly under rainy conditions.\n\n"
                    "**4. Prevention:**\n"
                    "- Practice a strict 3-year crop rotation (avoid planting tomatoes next to potatoes).\n"
                    "- Use drip irrigation instead of overhead sprinklers to keep foliage dry."
    },
    {
        'keywords': [r'rust', r'common rust', r'apple rust', r'cedar rust', r'leaf rust'],
        'response': "### Rust Disease Management Guide\n\n"
                    "Rust is a fungal disease characterized by dry, powdery, orange or cinnamon-brown pustules on leaf surfaces, common in corn, wheat, and apple trees.\n\n"
                    "**1. Symptoms:**\n"
                    "- Small orange-brown spots on leaves that rupture and release wind-borne spores.\n"
                    "- Yellowing of foliage and premature leaf drop.\n\n"
                    "**2. Control Methods:**\n"
                    "- **Organic**: Spray neem oil, sulfur sprays, or copper soaps at the first sign of rust.\n"
                    "- **Chemical**: Apply triazole or strobilurin fungicides (e.g., **Propiconazole** or **Azoxystrobin**).\n\n"
                    "**3. Prevention:**\n"
                    "- Plant resistant hybrids (this is the most effective approach).\n"
                    "- Clear host plants (e.g., clear wild cedars within 2 miles of apple orchards to disrupt the Cedar Apple Rust life cycle)."
    },
    {
        'keywords': [r'npk', r'nitrogen', r'phosphorus', r'potassium', r'deficiency', r'low nitrogen', r'low phosphorus', r'low potassium'],
        'response': "### Soil Nutrient (NPK) Deficiency Guide\n\n"
                    "**1. Nitrogen (N) Deficiency:**\n"
                    "- *Symptoms*: Slow growth and uniform yellowing of older, lower leaves (chlorosis).\n"
                    "- *Solution*: Apply **Urea** (46% N) or organic options like blood meal, fish emulsion, or well-rotted manure.\n\n"
                    "**2. Phosphorus (P) Deficiency:**\n"
                    "- *Symptoms*: Dark green leaves developing purple or bronze margins; poor root systems and delayed flowering.\n"
                    "- *Solution*: Apply **DAP** (Diammonium Phosphate) or organic bone meal and rock phosphate.\n\n"
                    "**3. Potassium (K) Deficiency:**\n"
                    "- *Symptoms*: Scorching, yellowing, or curling of leaf margins ('tip burn'). Stems become weak and lodging-prone.\n"
                    "- *Solution*: Apply **MOP** (Muriate of Potash / Potassium Chloride) or organic wood ash and kelp meal."
    },
    {
        'keywords': [r'ph', r'soil ph', r'acidic soil', r'alkaline soil', r'increase ph', r'decrease ph', r'lower ph', r'raise ph'],
        'response': "### Soil pH Management Guide\n\n"
                    "Most agricultural crops thrive in neutral-to-slightly-acidic soil (**pH 6.0 to 7.0**). Extreme pH levels block nutrient absorption.\n\n"
                    "**1. How to raise pH (Acidic Soils < 6.0):**\n"
                    "- Apply agricultural lime (calcium carbonate) or dolomite lime. Wood ash can also be used in small quantities.\n\n"
                    "**2. How to lower pH (Alkaline/Basic Soils > 7.5):**\n"
                    "- Apply agricultural sulfur or iron sulfate. Adding organic matter like peat moss or compost also lowers pH over time.\n\n"
                    "**3. Testing Recommendation:**\n"
                    "- Always perform a soil test before applying amendments to avoid nutrient toxicity."
    },
    {
        'keywords': [r'rice', r'paddy', r'rice tips'],
        'response': "### Rice Cultivation Advice\n\n"
                    "- **Water management**: Keep standing water (2-5 cm) during the vegetative and flowering stages. Drain the field 10-15 days before harvest.\n"
                    "- **NPK Needs**: Rice requires a ratio of approximately 80:40:40 kg/ha. Apply nitrogen in split doses (basal, tillering, and panicle initiation).\n"
                    "- **Common Pests**: Stem borer and brown plant hopper. Practice crop rotation and water drainage to break pest cycles."
    },
    {
        'keywords': [r'cotton', r'cotton tips'],
        'response': "### Cotton Cultivation Advice\n\n"
                    "- **Soil**: Black cotton soils (regur) are ideal because they retain moisture.\n"
                    "- **NPK Needs**: Cotton is a heavy feeder (120:60:20 kg/ha). Nitrogen is vital; split applications prevent excessive vegetative growth.\n"
                    "- **Spacing**: Maintain a spacing of 60x30 cm or 90x45 cm to ensure good air circulation and reduce pest pressure (like pink bollworm)."
    },
    {
        'keywords': [r'rotation', r'crop rotation'],
        'response': "### Importance of Crop Rotation\n\n"
                    "Crop rotation is the practice of growing different crops in the same area across sequential seasons. It is highly recommended because:\n\n"
                    "1. **Breaks Pest Cycles**: Many pests and fungi target specific families (e.g., tomato blight fungi). Planting a different family (e.g., legumes) starves the pathogen.\n"
                    "2. **Replenishes Nitrogen**: Legumes (chickpeas, beans, lentils) host nitrogen-fixing bacteria in their roots, naturally fertilizing the soil for subsequent cereal crops (rice, corn).\n"
                    "3. **Improves Soil Structure**: Alternating deep-rooted crops (like cotton) with shallow-rooted crops (like wheat) prevents soil compaction."
    }
]

# Words too common to say what a question is about.
STOPWORDS = {'a', 'an', 'the', 'is', 'are', 'was', 'be', 'to', 'of', 'in', 'on', 'for', 'and', 'or', 'my', 'me', 'i',
             'it', 'this', 'that', 'what', 'which', 'how', 'why', 'when', 'do', 'does', 'can', 'should', 'with',
             'about', 'from', 'at', 'by', 'you', 'your', 'good', 'best', 'tell', 'please'}


def find_relevant_document(query):
    """
    Scans local agri_documents.json database to retrieve relevant government
    schemes or guidelines based on keyword overlap (TF-IDF equivalent).
    """
    docs_path = os.path.join(os.path.dirname(__file__), 'agri_documents.json')
    if not os.path.exists(docs_path):
        return None
        
    try:
        with open(docs_path, 'r', encoding='utf-8') as f:
            docs = json.load(f)
    except Exception as e:
        print(f"Error reading RAG documents: {e}")
        return None
        
    query_words = set(re.findall(r'\w+', query.lower())) - STOPWORDS
    best_doc = None
    best_score = 0

    for doc in docs:
        score = 0
        # Direct keyword match gives heavy weight (whole words, so 'ph' doesn't match 'phosphorus')
        for kw in doc['keywords']:
            if re.search(r'\b' + re.escape(kw.lower()) + r'\b', query.lower()):
                score += 15
                
        # Word overlap in title and content
        title_words = set(re.findall(r'\w+', doc['title'].lower()))
        content_words = set(re.findall(r'\w+', doc['content'].lower()))
        
        score += len(query_words.intersection(title_words)) * 4
        score += len(query_words.intersection(content_words)) * 1
        
        if score > best_score and score >= 6:
            best_score = score
            best_doc = doc
            
    return best_doc

def query_gemini_api(prompt, api_key, rag_context=""):
    """
    Query the Gemini API using REST, injecting RAG context if available.
    """
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={api_key}"
    headers = {'Content-Type': 'application/json'}
    
    system_instruction = (
        "You are an expert AI Farming Assistant. Answer the user's agricultural question, "
        "disease management query, or farming recommendation request. Provide practical, "
        "easy-to-understand, and professional farming guidance. Use bullet points and markdown "
        "formatting where appropriate. Keep answers concise."
    )
    
    # Prepend RAG document reference to the prompt
    final_prompt = prompt
    if rag_context:
        final_prompt = f"{rag_context}\nAnswer the question using the provided context when applicable.\nQuestion: {prompt}"
        
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": f"{system_instruction}\n\n{final_prompt}"}
                ]
            }
        ]
    }
    
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=10)
        if response.status_code == 200:
            result = response.json()
            text = result['candidates'][0]['content']['parts'][0]['text']
            return text
        else:
            print(f"Gemini API returned error code {response.status_code}: {response.text}")
            return None
    except Exception as e:
        print(f"Gemini API Exception: {str(e)}")
        return None

def get_chatbot_response(user_message):
    """
    Main chatbot handler: Checks local RAG document database, then falls back 
    to Gemini or LOCAL_QA keyword matching.
    """
    msg_lower = user_message.lower().strip()
    
    # 1. Search local RAG documents
    relevant_doc = find_relevant_document(user_message)
    rag_context = ""
    if relevant_doc:
        rag_context = f"Context Reference:\nDocument: {relevant_doc['title']}\nDetails: {relevant_doc['content']}\n\n"
        
    # 2. Try Gemini API if key is present
    api_key = Config.GEMINI_API_KEY
    if api_key:
        api_response = query_gemini_api(user_message, api_key, rag_context)
        if api_response:
            return api_response
            
    # 3. Local Fallback - Match RAG document directly if no Gemini key
    if relevant_doc:
        return f"### Local Reference: {relevant_doc['title']}\n\n{relevant_doc['content']}\n\n*Note: This information is fetched from indexed agricultural government guidelines.*"
        
    # 4. Local Fallback - Match keywords in LOCAL_QA
    for item in LOCAL_QA:
        for pattern in item['keywords']:
            if re.search(r'\b' + pattern + r'\b', msg_lower):  # whole words: 'hi' must not match 'which'
                return item['response']
                
    # 5. Default response when no keywords match
    return (
        "I understand you are asking about agricultural practices. While I didn't match specific "
        "keywords, here are general steps for success:\n\n"
        "- Ensure your **soil pH** is between 6.0 and 7.0.\n"
        "- Check **NPK levels**: add Nitrogen for leaves, Phosphorus for roots, and Potassium for strength.\n"
        "- Keep leaves dry by watering at the base to prevent fungal spots.\n"
        "- Tell me more details or ask about: *Blight, Rust, pH levels, NPK, Crop Rotation, Rice, or Cotton*.\n"
        "- You can also ask about **Government schemes** (e.g. *PM-KISAN*, *Solar pumps*, *Crop Insurance*, *Drip Irrigation*)."
    )

def translate_text(text, target_lang):
    """
    Translate text using deep-translator GoogleTranslator.
    Supported target_lang: 'en', 'hi', 'kn', 'mr'
    If translation fails or target_lang is 'en', returns original text.
    """
    if not target_lang or target_lang == 'en':
        return text
        
    try:
        from deep_translator import GoogleTranslator
        translated = GoogleTranslator(source='auto', target=target_lang).translate(text)
        return translated
    except Exception as e:
        print(f"Translation error: {e}")
        return text
