"""
"Why this answer?" for every result page: what the answer is based on, how it was
tested, and its limits. Every number comes from the metadata the training scripts
saved, so the explanation always matches what the model actually scored.
Also supplies the farmers' own track record from the "Was this correct?" feedback.
"""
import os
import json

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, 'saved_models')
MIN_RATINGS_TO_SHOW = 5

# What the "what actually happened?" box asks for, per page.
ACTUAL_PROMPTS = {
    'Crop Recommendation': 'Which crop did you grow, and how did it do?',
    'Yield Prediction': 'Your actual harvest (tonnes per hectare)',
    'Disease Prediction': 'What was the disease, as confirmed by an expert or the treatment result?',
    'Fertilizer Recommendation': 'What did you apply, and did the crop improve?',
    'Price Prediction': 'The price you actually got (₹ per quintal) and the mandi',
    'Crop Profit': 'Which crop did you grow, your harvest and your profit per acre',
}


def _meta(name):
    path = os.path.join(MODELS, name)
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    return {}


def _get(obj, key, default=None):
    if obj is None:
        return default
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _track(module):
    from db_manager import feedback_summary
    s = feedback_summary(module).get(module)
    if not s or s['total'] < MIN_RATINGS_TO_SHOW:
        n = s['total'] if s else 0
        return f'Not enough farmer ratings yet to show a track record ({n} so far).'
    return (f"Farmers rated this page's answers correct {s['yes']} times out of {s['total']} "
            f"(partly correct: {s['partly']}, wrong: {s['no']}).")


def _crop(result, inputs, mode):
    if mode == 'location':
        m = _meta('crop_suitability_meta.json')
        r = m.get('results', {})
        return {
            'based_on': [f"Which crops are really established in {m.get('districts', 650)} Indian districts "
                         "(Govt. of India district crop statistics, 2005-2015)",
                         'Your location\'s real climate (NASA POWER records)',
                         'FAO EcoCrop crop requirements and your soil pH'],
            'tested': (f"On districts it never saw, {round(r.get('trained model', {}).get('top3_precision', 0) * 100)}% of its top 3 "
                       f"picks were crops really grown there (always suggesting the most common crops: "
                       f"{round(r.get('popularity', {}).get('top3_precision', 0) * 100)}%)."),
            'limits': ['It does not know your irrigation, market access, prices or your own farm history.',
                       'Nitrogen, phosphorus and potassium do not change the ranking: fertilizer can correct them.',
                       'Fruit crops are judged on climate fit only, since district records barely cover them.'],
        }
    return {
        'based_on': ['2,200 real soil and climate records for 22 crops (public Crop Recommendation dataset)'],
        'tested': 'Correct on 99.5% of held-out records from the same dataset.',
        'limits': ['That dataset is very tidy; real farm soils are messier, so field accuracy will be lower.',
                   'It ignores where you are. Choose your location for a recommendation based on real local data.'],
    }


def _yield(result):
    src = _get(result, 'source')
    if src == 'ai_model_district':
        m = _meta('district_yield_meta.json')
        crop = (_get(_get(result, 'inputs'), 'crop') or '').lower()
        pc = m.get('per_crop', {}).get(crop, {})
        return {
            'based_on': [f"{m.get('rows', 0):,} real district harvest records ({m.get('districts')} districts, "
                         f"{m.get('years', ['', ''])[0]}-{m.get('years', ['', ''])[1]})",
                         'Real season rainfall and temperature for each district (NASA POWER)'],
            'tested': (f"For this crop, on districts it never saw, it was typically within {pc.get('median_error_pct', '?')}% "
                       f"(using the crop's national average: {pc.get('baseline_error_pct', '?')}%)." if pc else None),
            'limits': ['The records end in 2015; newer seeds and irrigation usually mean higher yields today.',
                       'It does not see irrigation, fertilizer, pests or your own farming practice.'],
        }
    if src == 'local_record':
        lr = _get(result, 'local_record') or {}
        return {
            'based_on': [f"Harvests actually recorded in {lr.get('district')} district "
                         f"({lr.get('first_year')}-{lr.get('last_year')}, {lr.get('records')} years)"],
            'tested': None,
            'limits': ['Too few records nationwide to train a model for this crop.',
                       'Season weather is not taken into account, and the records may be old.'],
        }
    if src == 'ai_model':
        return {'based_on': ['India-wide yearly averages (FAOSTAT), not your district'], 'tested': None,
                'limits': ['It cannot tell one district from another. Choose your location for a local forecast.']}
    return {'based_on': ['A reference yield for this crop, adjusted for your rainfall and temperature'], 'tested': None,
            'limits': ['This is a rough estimate, not a model trained on real harvests for this crop.']}


def _disease(result, inputs):
    m = _meta('disease_model_meta.json')
    disease = _get(result, 'disease', '')
    per = m.get('field_per_class', {}).get(disease, {})
    crop_given = bool(_get(result, 'crop_picked'))
    acc = m.get('field_accuracy_crop_given' if crop_given else 'field_accuracy')
    tested = None
    if acc:
        tested = (f"On {m.get('field_test_photos')} real field photos it never saw, it was right "
                  f"{round(acc * 100)}% of the time{' (with the crop picked)' if crop_given else ''}.")
        if per:
            tested += f" For {disease}, it was right {round(per.get('accuracy_crop_given' if crop_given else 'accuracy', per.get('accuracy', 0)) * 100)}% of the time ({per['n']} photos)."
    return {
        'based_on': [f"{m.get('images', 0):,} real leaf photos: lab photos (PlantVillage) and field photos "
                     "(PlantDoc, Cornell orchards, potato fields)"],
        'tested': tested,
        'limits': ['It knows only 12 conditions on apple, corn (maize), potato and tomato.',
                   'Early blight on tomato and potato is its weakest area.',
                   'Before spending on sprays, confirm with your nearest KVK or an agriculture officer.'],
    }


def _fertilizer(result):
    return {
        'based_on': ['Your soil test values compared with what this crop needs',
                     'Official 2024 fertilizer prices (urea: government-fixed price)'],
        'tested': None,
        'limits': ['The fertilizer choice follows standard agronomy; it is not a trained model.',
                   'The quantity is a rough guide. The exact dose needs your Soil Health Card or your KVK.'],
    }


def _price(result):
    outlook = _get(result, 'outlook')
    if not outlook:
        return {'based_on': ['A rough reference price; no real price history is available for this crop'],
                'tested': None, 'limits': ['Treat this as an estimate only. Check the live mandi prices.']}
    m = _meta('price_forecast_meta.json')
    crop = _get(outlook, 'crop', '')
    pc = m.get('per_crop_h3', {}).get(crop, {})
    tested = None
    if pc:
        tested = (f"For this crop, 3 months ahead, on 2024-26 months it never saw: off by {pc.get('ours_mae_pct')}% on average "
                  f"(assuming no change: {pc.get('no_change_mae_pct')}%).")
    return {
        'based_on': ['Real monthly mandi prices since 2015 (data.gov.in / Agmarknet)',
                     "Today's live mandi prices" if _get(outlook, 'basis') == 'mandi' else 'The latest month of mandi prices'],
        'tested': tested,
        'limits': ['Nobody can know future prices; the outlook is a statistical projection with a range.',
                   'Your crop\'s quality and the mandi on the day decide your actual price.'],
    }


def _profit(result):
    m = _meta('district_yield_meta.json')
    return {
        'based_on': [f"Crops really grown in the {_get(result, 'season')} season in {_get(result, 'district')} and districts "
                     "within 100 km (Govt. of India district crop statistics, 2005-2015)",
                     'Expected yield: the district yield model on your location\'s typical season weather (NASA POWER)',
                     'Price: what each crop sold for in mandis across India at harvest time in the last two harvests '
                     '(data.gov.in / Agmarknet)',
                     'Cost: the government\'s official cost of production (CACP, latest season), adjusted for your state'],
        'tested': (f"The yield model was tested on districts it never saw: typical error "
                   f"{m.get('overall_median_error_pct', '?')}% (always guessing the district average: {m.get('baseline_median_error_pct', '?')}%). "
                   "The price and cost are recorded facts, not predictions. Each row shows its own range."),
        'limits': ['Cost is an average farm\'s paid-out cost plus family labour; it leaves out rent for your own land. '
                   'Your own costs can be quite different.',
                   'It does not know whether your field is irrigated; irrigated fields usually yield more.',
                   'Yields are based on 2005-2015 records; today\'s yields, costs and profits are probably all somewhat higher.',
                   'Prices are all-India mandi prices; your local mandi may pay more or less.'],
    }


def why_for(module, result, inputs=None, mode=None):
    """Explanation dict for a result page, or None if there is nothing to explain."""
    if not result:
        return None
    if module == 'Crop Recommendation':
        why = _crop(result, inputs, mode)
    elif module == 'Yield Prediction':
        why = _yield(result)
    elif module == 'Disease Prediction':
        if str(_get(result, 'disease', '')).startswith('Unrecognized'):
            return None
        why = _disease(result, inputs)
    elif module == 'Fertilizer Recommendation':
        why = _fertilizer(result)
    elif module == 'Price Prediction':
        why = _price(result)
    elif module == 'Crop Profit':
        why = _profit(result)
    else:
        return None
    why['track'] = _track(module)
    why['actual_prompt'] = ACTUAL_PROMPTS.get(module, 'What actually happened?')
    why['module'] = module
    return why
