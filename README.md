# AgriSmart AI — Smart Agriculture System

A farm-advice web app for Indian farmers, built with **Python, Flask and machine learning**.
Every answer comes from real public data (weather, mandi prices, government crop statistics,
official cost and scheme data) and shows where it came from, how it was tested, and its limits.
It works in **10 Indian languages**, with voice input and read-aloud.

## What it does

| Feature | What the farmer gets |
|---|---|
| **Weather action alerts** | From the live 5-day forecast for the farmer's own farm: when *not* to spray (rain or wind), the next good spraying window, heavy rain, hold urea, skip irrigation, frost, heat, fungal risk. On the dashboard and by SMS/WhatsApp. |
| **Crop disease alerts** | Published infection rules on the forecast (late blight — Hutton criteria, rice blast, wheat yellow rust, grape downy mildew "10-10-24") plus outbreaks reported by 3+ nearby farmers. |
| **Which crop earns most here** | Crops actually grown near the farm, ranked by expected profit per acre = predicted yield × harvest-time mandi price − official CACP cost of production, with a bad-season figure. |
| **Crop recommendation** | Suitable crops for a location from real district crop statistics, climate and soil pH. |
| **Yield prediction** | District yield model on the location's typical season weather, with a likely range. |
| **Leaf disease detection** | Photo → disease, with symptoms, treatment, and how many nearby farmers found the same. |
| **Best mandi to sell at** | Live Agmarknet prices from nearby mandis, net of transport cost, plus a 6-month price outlook. |
| **Fertilizer plan** | Transparent rule from the farmer's soil test (N, P, K) and the crop's needs, with official fertilizer prices. |
| **Government scheme guide** | 11 central schemes (PM-KISAN, PMFBY, KCC, PM-KMY, PM-KUSUM, Per Drop More Crop, …) with a 5-question eligibility check; every fact checked against the official page. |
| **"Why this answer?" + "Was this correct?"** | Each result explains its data and tested accuracy, and farmers rate it, building a public track record. |
| **10 languages + voice** | English, Hindi, Marathi, Kannada, Telugu, Tamil, Gujarati, Punjabi, Bengali, Malayalam. Alerts are hand-written in every language; page text is translated with numbers protected; "Listen" reads results aloud. |
| Also | Crop calendar, crop insurance premium calculator, expense & profit ledger, farmer marketplace, chatbot, PDF reports. |

## Models and how they were tested

All evaluations use data the model never saw (held-out districts or later time periods),
compared against a simple baseline:

| Model | Data | Result on unseen data |
|---|---|---|
| Crop suitability (XGBoost) | Govt. of India district crop statistics 2005–2015, 650 districts, NASA POWER climate | **89%** of top-3 picks really grown in unseen districts (always-popular baseline: 69%) |
| District yield (XGBoost) | 179,909 district-season records, 1997–2015 + season weather | **21.3%** median error (district-average baseline: 36.1%) |
| Leaf disease (EfficientNet-B0 features) | 12,293 PlantVillage + field photos, 12 classes | **84%** on real field photos (89% when the crop is known) |
| Price outlook | Monthly Agmarknet mandi prices 2015–2026, 25 crops | **15.5%** error at 3 months (no-change baseline: 19.4%) |

## Data sources

- **OpenWeatherMap** — current weather and 5-day forecast
- **data.gov.in / Agmarknet** — live and historical mandi prices; CACP cost of production and MSP
- **Govt. of India district-wise crop production statistics** — yields and crops grown per district
- **NASA POWER**, **Open-Meteo** — historical climate; **FAO EcoCrop** — crop requirements
- **OpenStreetMap** (Photon, Nominatim) — village search, including names typed in Indian scripts
- **Official scheme portals** (pmkisan.gov.in, pmfby.gov.in, myscheme.gov.in, …) — scheme facts, dated

## Tech stack

Python · Flask · SQLite · XGBoost · scikit-learn · PyTorch / torchvision · pandas ·
Bootstrap 5 · Leaflet · Chart.js · gTTS · Web Speech API · Flask-WTF (CSRF) · Flask-Limiter

## Run it locally

```bash
git clone https://github.com/Sumit922004/Smart-Agriculture-System.git
cd Smart-Agriculture-System
python -m venv venv
venv\Scripts\activate            # Windows  (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env           # then add your keys (all optional)
python app.py                    # open http://127.0.0.1:5000
```

API keys go in `.env` (never committed). Every integration is optional — without a key the
related feature says so instead of showing made-up data:

| Key | Used for |
|---|---|
| `OPENWEATHER_API_KEY` | Weather and alerts |
| `DATA_GOV_API_KEY` | Mandi prices, official costs |
| `TWILIO_*` | SMS / WhatsApp alerts |
| `GEMINI_API_KEY` | Chatbot answers, soil-card photo reading |

Useful scripts:

```bash
python system_check.py             # tests every data connection and model
python send_daily_alerts.py --dry-run   # the daily SMS/WhatsApp alert job
python check_translations.py       # opens every page in every language
```

The training data downloaders and training scripts are in `ml_models/data_prep/` and
`ml_models/train_*.py`. For deployment see [DEPLOY.md](DEPLOY.md).

## Limits (stated in the app too)

- District crop statistics end in 2015; today's yields are probably somewhat higher.
- The leaf scanner knows 12 disease classes of apple, maize, potato and tomato.
- Price outlooks are statistical projections with a range, not guarantees.
- Advice is a guide: the app points farmers to their Krishi Vigyan Kendra and the
  Kisan Call Centre (1800-180-1551) before acting on it.
