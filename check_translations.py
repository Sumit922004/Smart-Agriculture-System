"""
Language check: opens every page of the app in every language (including result pages,
with sample inputs) and reports English text left untranslated. Also checks that the
hand-written alert text and footer notice exist for every language.

The first run fills the translation cache (translations/<lang>.json) through Google
Translate, so it needs internet and takes a few minutes; later runs are offline and fast.

    python check_translations.py            # all languages
    python check_translations.py hi mr      # just these
Exit code 1 if anything is missing.
"""
import os
import re
import sqlite3
import sys

os.environ.setdefault('SECRET_KEY', 'translation-check-only')

import app as appmod  # noqa: E402
import i18n  # noqa: E402
from ml_models.alert_i18n import ALERT_TEXT, MONTHS, WEEKDAYS  # noqa: E402

USER = 'i18ncheck_local'
PAGES_PUBLIC = ['/login', '/register']
PAGES_GET = ['/dashboard', '/fields', '/crop-recommendation', '/crop-calendar', '/fertilizer-recommendation',
             '/yield-prediction', '/disease-prediction', '/disease-map', '/price-prediction', '/weather',
             '/insurance-calculator', '/ledger', '/marketplace', '/notification-settings', '/history',
             '/system-status', '/chatbot', '/crop-profit', '/schemes']
NASHIK = {'latitude': '20.0', 'longitude': '73.79', 'location_name': 'Nashik, Maharashtra'}
PAGES_POST = [
    ('/crop-recommendation', {'nitrogen': 90, 'phosphorus': 42, 'potassium': 43, 'temperature': 25, 'humidity': 80,
                              'ph': 6.5, 'rainfall': 200, **NASHIK}),
    ('/fertilizer-recommendation', {'crop': 'Rice', 'soil_type': 'Loamy', 'nitrogen': 20, 'phosphorus': 15, 'potassium': 40}),
    ('/yield-prediction', {'crop': 'Rice', 'area': 2, 'rainfall': 900, 'temperature': 27, 'humidity': 75,
                           'fertilizer': 120, 'season': 'Kharif', **NASHIK}),
    ('/price-prediction', {'crop': 'onion', 'month': 1, 'year': 2027, 'quantity': 20, 'fuel_price': 95, 'mileage': 12,
                           'max_km': 150, 'lat': '20.0', 'lon': '73.79', **NASHIK}),
    ('/insurance-calculator', {'crop': 'Rice', 'area': 2, 'season': 'Kharif'}),
    ('/weather', {'location': 'Nashik, Maharashtra', 'lat': '20.0', 'lon': '73.79'}),
    ('/crop-profit', {'season': 'Rabi', 'acres': 2, **NASHIK}),
]


def static_checks():
    problems = []
    en = ALERT_TEXT['en']
    for lang in i18n.LANGUAGES:
        if lang == 'en':
            continue
        if lang not in ALERT_TEXT or set(ALERT_TEXT[lang]) != set(en):
            problems.append(f'{lang}: weather alert text missing or incomplete')
        else:
            for k in en:
                for i in (0, 1):
                    if set(re.findall(r'{(\w+)}', ALERT_TEXT[lang][k][i])) != set(re.findall(r'{(\w+)}', en[k][i])):
                        problems.append(f'{lang}: alert "{k}" has different placeholders from English')
        if len(WEEKDAYS.get(lang, [])) != 7 or len(MONTHS.get(lang, [])) != 12:
            problems.append(f'{lang}: weekday/month names missing')
        if not i18n.MT_NOTICE.get(lang):
            problems.append(f'{lang}: machine-translation notice missing')
    for term, row in i18n.glossary().items():
        missing = [l for l in i18n.LANGUAGES if l != 'en' and not row.get(l)]
        if missing:
            problems.append(f'glossary "{term}" missing {", ".join(missing)}')
    return problems


def main(langs):
    problems = static_checks()
    app = appmod.app
    app.config['WTF_CSRF_ENABLED'] = False
    app.config['RATELIMIT_ENABLED'] = False
    c = app.test_client()
    c.post('/register', data={'username': USER, 'email': f'{USER}@example.test', 'password': 'Chk#2026xyz',
                              'confirm_password': 'Chk#2026xyz'})
    c.post('/login', data={'username_or_email': USER, 'password': 'Chk#2026xyz'})
    try:
        for lang in langs:
            c.get(f'/change-language/{lang}')
            visitor = app.test_client()  # logged out, for the login and register pages
            visitor.get(f'/change-language/{lang}')
            total, worst = 0, []
            pages = ([('PUBLIC', u, None) for u in PAGES_PUBLIC] + [('GET', u, None) for u in PAGES_GET]
                     + [('POST', u, d) for u, d in PAGES_POST])
            for method, url, data in pages:
                r = (visitor.get(url) if method == 'PUBLIC' else c.get(url) if method == 'GET'
                     else c.post(url, data=data))
                if r.status_code >= 500:
                    problems.append(f'{lang}: {method} {url} returned {r.status_code}')
                    continue
                left = i18n.english_left(r.get_data(as_text=True), lang)
                total += len(left)
                if left:
                    worst.append(f'{method} {url}: {len(left)} (e.g. {left[0][:60]!r})')
            js_left = [s for s, t in i18n.js_strings(lang).items() if t == s]
            status = 'OK' if not total and not js_left else f'{total} English strings left, {len(js_left)} JS messages'
            print(f'{lang} {i18n.ENGLISH_NAMES[lang]:<9} {status}')
            for w in worst:
                print('     ', w)
            if total or js_left:
                problems.append(f'{lang}: untranslated text (rerun when online to fill the cache)')
        c.get('/change-language/en')
    finally:
        con = sqlite3.connect(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'agri_system.db'))
        uid = [x[0] for x in con.execute('SELECT id FROM users WHERE username=?', (USER,))]
        if uid:
            for (tb,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
                if 'user_id' in [x[1] for x in con.execute(f'PRAGMA table_info({tb})')]:
                    con.execute(f'DELETE FROM {tb} WHERE user_id=?', (uid[0],))
            con.execute('DELETE FROM users WHERE id=?', (uid[0],))
            con.commit()
        con.close()
    for p in problems:
        print('PROBLEM:', p)
    print('All languages OK' if not problems else f'{len(problems)} problem(s)')
    return 1 if problems else 0


if __name__ == '__main__':
    wanted = sys.argv[1:] or [l for l in i18n.LANGUAGES if l != 'en']
    sys.exit(main(wanted))
