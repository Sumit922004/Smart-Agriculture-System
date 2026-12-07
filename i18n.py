"""
Languages, page translation and voice for AgriSmart AI.

Three kinds of text, three treatments:
  * Weather action alerts are hand-written in every language (ml_models/alert_i18n.py),
    because machine translation flips instructions ("hold urea" became "apply urea").
  * Words that matter most are hand-written in translations/glossary.json and always win.
  * Everything else on a page (labels, help text, model results) is machine-translated
    once through Google Translate and kept in translations/<lang>.json, so a page is only
    slow the first time anyone opens it in a language. Numbers are swapped for markers
    before translating and the ORIGINAL digits are put back afterwards, so a price, dose or
    date can never be altered by the translator, and "Yield 24.5 t/ha" and "Yield 31 t/ha"
    share one cached translation.

translate_html() walks a rendered page and translates its visible text and the
placeholder / title / alt / aria-label attributes. It never touches <script>, <style>,
<code>, <pre>, <textarea>, form values, or anything marked translate="no" / class="notranslate".
"""
import hashlib
import html
import json
import os
import re
import threading
import time
from collections import OrderedDict

import requests

LANGUAGES = OrderedDict([
    ('en', 'English'), ('hi', 'हिन्दी'), ('mr', 'मराठी'), ('kn', 'ಕನ್ನಡ'), ('te', 'తెలుగు'),
    ('ta', 'தமிழ்'), ('gu', 'ગુજરાતી'), ('pa', 'ਪੰਜਾਬੀ'), ('bn', 'বাংলা'), ('ml', 'മലയാളം'),
])
ENGLISH_NAMES = {'en': 'English', 'hi': 'Hindi', 'mr': 'Marathi', 'kn': 'Kannada', 'te': 'Telugu',
                 'ta': 'Tamil', 'gu': 'Gujarati', 'pa': 'Punjabi', 'bn': 'Bengali', 'ml': 'Malayalam'}
# Browser speech-recognition locales (voice input).
SPEECH_LOCALES = {code: f'{code}-IN' for code in LANGUAGES}

# Shown at the foot of every translated page. Hand-written, never machine-translated.
MT_NOTICE = {
    'hi': 'इस पेज का कुछ हिस्सा मशीन से अनुवादित है। संख्याएँ और मात्राएँ नहीं बदली गई हैं; मौसम अलर्ट हाथ से लिखे गए हैं। कुछ अजीब लगे तो English में देखें।',
    'mr': 'या पानाचा काही भाग यंत्राद्वारे भाषांतरित आहे. आकडे आणि प्रमाण बदललेले नाहीत; हवामान सूचना स्वतः लिहिलेल्या आहेत. काही विचित्र वाटल्यास English मध्ये पहा.',
    'kn': 'ಈ ಪುಟದ ಕೆಲವು ಭಾಗ ಯಂತ್ರದಿಂದ ಅನುವಾದಗೊಂಡಿದೆ. ಸಂಖ್ಯೆಗಳು ಮತ್ತು ಪ್ರಮಾಣಗಳು ಬದಲಾಗಿಲ್ಲ; ಹವಾಮಾನ ಎಚ್ಚರಿಕೆಗಳನ್ನು ಕೈಯಿಂದ ಬರೆಯಲಾಗಿದೆ. ಏನಾದರೂ ವಿಚಿತ್ರವೆನಿಸಿದರೆ English ನಲ್ಲಿ ನೋಡಿ.',
    'te': 'ఈ పేజీలో కొంత భాగం యంత్రం ద్వారా అనువదించబడింది. సంఖ్యలు మరియు పరిమాణాలు మారలేదు; వాతావరణ హెచ్చరికలు చేతితో రాయబడ్డాయి. ఏదైనా వింతగా అనిపిస్తే English లో చూడండి.',
    'ta': 'இந்தப் பக்கத்தின் சில பகுதிகள் இயந்திரம் மூலம் மொழிபெயர்க்கப்பட்டவை. எண்களும் அளவுகளும் மாற்றப்படவில்லை; வானிலை எச்சரிக்கைகள் கையால் எழுதப்பட்டவை. ஏதேனும் விசித்திரமாகத் தோன்றினால் English இல் பாருங்கள்.',
    'gu': 'આ પાનાનો કેટલોક ભાગ મશીન દ્વારા અનુવાદિત છે. આંકડા અને જથ્થા બદલાયા નથી; હવામાન ચેતવણીઓ હાથે લખેલી છે. કંઈ અજુગતું લાગે તો English માં જુઓ.',
    'pa': 'ਇਸ ਪੰਨੇ ਦਾ ਕੁਝ ਹਿੱਸਾ ਮਸ਼ੀਨ ਦੁਆਰਾ ਅਨੁਵਾਦਿਤ ਹੈ। ਅੰਕ ਅਤੇ ਮਾਤਰਾਵਾਂ ਨਹੀਂ ਬਦਲੀਆਂ ਗਈਆਂ; ਮੌਸਮ ਚੇਤਾਵਨੀਆਂ ਹੱਥ ਨਾਲ ਲਿਖੀਆਂ ਹਨ। ਕੁਝ ਅਜੀਬ ਲੱਗੇ ਤਾਂ English ਵਿੱਚ ਦੇਖੋ।',
    'bn': 'এই পাতার কিছু অংশ যন্ত্রের সাহায্যে অনূদিত। সংখ্যা ও পরিমাণ বদলানো হয়নি; আবহাওয়া সতর্কতা হাতে লেখা। কিছু অদ্ভুত লাগলে English-এ দেখুন।',
    'ml': 'ഈ പേജിന്റെ ചില ഭാഗങ്ങൾ യന്ത്രം ഉപയോഗിച്ച് വിവർത്തനം ചെയ്തതാണ്. സംഖ്യകളും അളവുകളും മാറ്റിയിട്ടില്ല; കാലാവസ്ഥാ മുന്നറിയിപ്പുകൾ കൈകൊണ്ട് എഴുതിയതാണ്. എന്തെങ്കിലും വിചിത്രമായി തോന്നിയാൽ English ൽ നോക്കുക.',
}

# Messages that JavaScript shows (status lines, alerts). Translated server-side into
# window.I18N so the browser never has to call a translator.
JS_STRINGS = [
    'Saving...', 'Thank you! Your answer was saved. You can change it anytime.', 'Could not save.',
    'Could not save. Please try again.', 'Choose Yes, Partly or No first.', 'Saved. Thank you!',
    'Sending...', 'Sent!', 'Network error. Please try again.', 'Please choose a photo first.',
    'Reading report...', 'Filled:', 'Please double-check before submitting.',
    'Could not read any values from this photo. Please enter them manually.',
    'Network error while scanning. Please try again or enter values manually.',
    'Your browser does not support voice input. Please try Chrome or Edge.',
    'Could not understand a number. Please say the number clearly.',
    'Analyzing query...', 'Sorry, I encountered an error. Please check your network connection.',
    'Listen', 'Voice is not available right now. Please try again.',
    'Selected:', 'Searching…', 'No matching place. Check the spelling, try a nearby town, or use the map.',
    'Place search is unavailable right now. You can still use the map.', 'Your browser cannot share its location.',
    'Finding your location…', 'Location permission was denied. Type a place name instead.', 'My current location',
    'Press Enter to search',
]

ROOT = os.path.dirname(os.path.abspath(__file__))
TRANSLATIONS_DIR = os.path.join(ROOT, 'translations')
TTS_CACHE_DIR = os.path.join(ROOT, 'ml_models', 'datasets', '_cache', 'tts')
MT_URL = 'https://translate.googleapis.com/translate_a/single'
HEADERS = {'User-Agent': 'AgriSmartAI/1.0 (+farm advisory app)'}
BATCH_CHARS = 3500
NUMBER = re.compile(r'\d+(?:[.,]\d+)*')
MARKER_BASE = 7301  # numbers become 7301, 7302, ... while being translated
# Translators sometimes return a language's own digits (Marathi ६.०); markers are matched in ASCII.
INDIC_DIGITS = {zero + i: str(i) for zero in (0x0966, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0BE6, 0x0C66, 0x0CE6, 0x0D66)
                for i in range(10)}

_lock = threading.RLock()
_catalogue = {}       # lang -> {english template: translation}, persisted
_dirty = set()
_glossary = None
_mt_down_until = 0.0  # after a network failure, stop trying for a while so pages stay fast


def norm(text):
    return ' '.join(text.split())


def needs_translation(text):
    """True for text that is mostly English letters (so already-translated text, numbers,
    symbols and units on their own are left alone)."""
    latin = len(re.findall(r'[A-Za-z]', text))
    if latin < 2 or not re.search(r'[A-Za-z]{2}', text):
        return False
    return latin > len(re.findall(r'[ऀ-෿]', text))


def glossary():
    global _glossary
    if _glossary is None:
        path = os.path.join(TRANSLATIONS_DIR, 'glossary.json')
        try:
            with open(path, encoding='utf-8') as f:
                raw = json.load(f)
        except (OSError, ValueError):
            raw = {}
        _glossary = {norm(k): v for k, v in raw.items() if not k.startswith('_')}
    return _glossary


def _catalogue_for(lang):
    with _lock:
        if lang not in _catalogue:
            try:
                with open(os.path.join(TRANSLATIONS_DIR, f'{lang}.json'), encoding='utf-8') as f:
                    _catalogue[lang] = json.load(f)
            except (OSError, ValueError):
                _catalogue[lang] = {}
        return _catalogue[lang]


def save():
    """Write any newly machine-translated strings to translations/<lang>.json."""
    with _lock:
        for lang in list(_dirty):
            os.makedirs(TRANSLATIONS_DIR, exist_ok=True)
            path = os.path.join(TRANSLATIONS_DIR, f'{lang}.json')
            tmp = path + '.tmp'
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(dict(sorted(_catalogue[lang].items())), f, ensure_ascii=False, indent=0)
            os.replace(tmp, path)
            _dirty.discard(lang)


def _template(text):
    """'Apply 50 kg on 12 Jan' -> ('Apply 7301 kg on 7302 Jan', ['50', '12'])."""
    numbers = NUMBER.findall(text)
    count = iter(range(MARKER_BASE, MARKER_BASE + len(numbers)))
    return NUMBER.sub(lambda m: str(next(count)), text), numbers


def _fill(translated, numbers):
    """Put the original numbers back; None if the translator lost or duplicated a marker."""
    translated = translated.translate(INDIC_DIGITS)
    for i, n in enumerate(numbers):
        marker = re.compile(r'(?<!\d)' + str(MARKER_BASE + i) + r'(?!\d)')
        if len(marker.findall(translated)) != 1:
            return None
        translated = marker.sub(n, translated)
    return translated


def _known(text, lang):
    g = glossary().get(text)
    if g and g.get(lang):
        return g[lang]
    tpl, numbers = _template(text)
    g = glossary().get(tpl)
    hit = g.get(lang) if g else None
    if not hit:
        hit = _catalogue_for(lang).get(tpl)
    return _fill(hit, numbers) if hit is not None else None


def _remember(template, translated, lang):
    with _lock:
        _catalogue_for(lang)[template] = translated
        _dirty.add(lang)


def _google(text, target, source='en', timeout=8):
    r = requests.post(MT_URL, params={'client': 'gtx', 'sl': source, 'tl': target, 'dt': 't'},
                      data={'q': text}, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    return ''.join(seg[0] for seg in r.json()[0] if seg[0])


def _machine_translate(texts, lang, deadline):
    """Translate many short strings in as few requests as possible. Returns {text: translation}
    for the ones that succeeded before the deadline."""
    global _mt_down_until
    out = {}
    batch, size = [], 0
    batches = []
    for t in texts:
        if batch and size + len(t) + 1 > BATCH_CHARS:
            batches.append(batch)
            batch, size = [], 0
        batch.append(t)
        size += len(t) + 1
    if batch:
        batches.append(batch)
    for b in batches:
        left = deadline - time.time()
        if left <= 0.5 or time.time() < _mt_down_until:
            break
        try:
            lines = _google('\n'.join(b), lang, timeout=min(10, left)).split('\n')
            if len(lines) == len(b):
                out.update({src: norm(tr) for src, tr in zip(b, lines) if tr.strip()})
            else:  # the translator merged or split lines; fall back to one by one
                for src in b:
                    if deadline - time.time() <= 0.5:
                        break
                    out[src] = norm(_google(src, lang, timeout=min(6, deadline - time.time())))
        except requests.HTTPError as e:
            # 429 = Google's free endpoint is rate-limiting us; back off for 10 minutes.
            _mt_down_until = time.time() + (600 if e.response is not None and e.response.status_code == 429 else 120)
            break
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError):
            _mt_down_until = time.time() + 120
            break
    return out


def translate_many(texts, lang, budget=8.0):
    """Translate English strings into `lang`. Anything that can't be translated in time
    comes back unchanged (English), never garbled."""
    if lang == 'en' or lang not in LANGUAGES:
        return list(texts)
    keys = [norm(t) for t in texts]
    missing = sorted({_template(k)[0] for k in keys if needs_translation(k) and _known(k, lang) is None})
    if missing:
        for tpl, tr in _machine_translate(missing, lang, time.time() + budget).items():
            if _fill(tr, _template(tpl)[1]) is not None:  # keep only translations that kept every number
                _remember(tpl, tr.translate(INDIC_DIGITS), lang)
        save()
    result = []
    for original, k in zip(texts, keys):
        tr = _known(k, lang) if needs_translation(k) else None
        result.append(tr if tr is not None else original)
    return result


def translate(text, lang, budget=8.0):
    return translate_many([text], lang, budget)[0] if text else text


def to_english(text, budget=6.0):
    """For understanding a farmer's typed or spoken question (chatbot keyword matching)."""
    global _mt_down_until
    if not text or needs_translation(text) or time.time() < _mt_down_until:
        return text
    try:
        return _google(text, 'en', source='auto', timeout=budget)
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 429:
            _mt_down_until = time.time() + 600
        return text
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError):
        return text


def js_strings(lang):
    return dict(zip(JS_STRINGS, translate_many(JS_STRINGS, lang)))


# ---------- page translation ----------

_TAG = re.compile(r'<!--.*?-->|<![^>]*>|<[^>]+>', re.S)
_TAG_NAME = re.compile(r'<\s*(/)?\s*([a-zA-Z][a-zA-Z0-9-]*)')
_ATTR = re.compile(r'''(\s(?:placeholder|title|aria-label|alt)\s*=\s*)(?:"([^"]*)"|'([^']*)')''', re.I)
_NO_TRANSLATE = re.compile(r'''\btranslate\s*=\s*["']?no\b|\bclass\s*=\s*["'][^"']*\bnotranslate\b''', re.I)
_EDGES = re.compile(r'^(\s*)(.*?)(\s*)$', re.S)
VOID = {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'source', 'track', 'wbr'}
SKIP = {'script', 'style', 'textarea', 'code', 'pre', 'svg', 'noscript'}


def _walk(page):
    """Split a page into pieces, marking the text nodes and attributes to translate.
    Returns (pieces, wanted strings)."""
    pieces, wanted = [], []
    skip = []  # stack of [tag name, nesting depth] for regions left untranslated

    def text_piece(raw):
        core = norm(html.unescape(raw))
        if not skip and needs_translation(core):
            pieces.append(('text', raw, core))
            wanted.append(core)
        else:
            pieces.append(raw)

    pos = 0
    for m in _TAG.finditer(page):
        if m.start() > pos:
            text_piece(page[pos:m.start()])
        pos = m.end()
        tag = m.group(0)
        tm = _TAG_NAME.match(tag)
        if not tm:
            pieces.append(tag)
            continue
        closing, name = tm.group(1), tm.group(2).lower()
        if closing:
            if skip and skip[-1][0] == name:
                skip[-1][1] -= 1
                if skip[-1][1] == 0:
                    skip.pop()
            pieces.append(tag)
            continue
        self_closing = tag.endswith('/>') or name in VOID
        if skip:
            if skip[-1][0] == name and not self_closing:
                skip[-1][1] += 1
            pieces.append(tag)
            continue
        if not self_closing and (name in SKIP or _NO_TRANSLATE.search(tag)):
            skip.append([name, 1])
            pieces.append(tag)
            continue
        values = [norm(html.unescape(a.group(2) if a.group(2) is not None else a.group(3))) for a in _ATTR.finditer(tag)]
        values = [v for v in values if needs_translation(v)]
        if values:
            pieces.append(('attr', tag, None))
            wanted.extend(values)
        else:
            pieces.append(tag)
    if pos < len(page):
        text_piece(page[pos:])
    return pieces, wanted


def english_left(page, lang):
    """Text on a translated page that is still English and has no translation yet -- used by
    check_translations.py. (Translations that rightly keep a name like 'OpenWeatherMap' or
    'NPK' in Latin letters are not counted.)"""
    done = {_template(norm(v))[0] for v in _catalogue_for(lang).values()}
    done |= {_template(norm(row[lang]))[0] for row in glossary().values() if row.get(lang)}
    return [t for t in dict.fromkeys(_walk(page)[1]) if _template(t)[0] not in done]


def translate_html(page, lang, budget=8.0):
    if lang == 'en' or lang not in LANGUAGES:
        return page
    pieces, wanted = _walk(page)
    if not wanted:
        return page
    unique = list(dict.fromkeys(wanted))
    table = dict(zip(unique, translate_many(unique, lang, budget)))

    def attr_sub(a):
        value = norm(html.unescape(a.group(2) if a.group(2) is not None else a.group(3)))
        return f'{a.group(1)}"{html.escape(table.get(value, value), quote=True)}"'

    out = []
    for p in pieces:
        if isinstance(p, str):
            out.append(p)
        elif p[0] == 'text':
            lead, _, trail = _EDGES.match(p[1]).groups()
            tr = table.get(p[2], p[2])
            out.append(p[1] if tr == p[2] else lead + html.escape(tr, quote=False) + trail)
        else:
            out.append(_ATTR.sub(attr_sub, p[1]))
    return ''.join(out)


# ---------- voice ----------

def speech_mp3(text, lang):
    """Path to an mp3 of `text` read aloud in `lang` (Google text-to-speech via gTTS).
    Cached on disk, so repeating the same advice costs nothing."""
    from gtts import gTTS
    os.makedirs(TTS_CACHE_DIR, exist_ok=True)
    path = os.path.join(TTS_CACHE_DIR, hashlib.sha1(f'{lang}|{text}'.encode('utf-8')).hexdigest() + '.mp3')
    if not os.path.exists(path):
        tmp = path + '.tmp'
        gTTS(text=text, lang=lang, slow=False, timeout=20).save(tmp)
        os.replace(tmp, path)
    return path
