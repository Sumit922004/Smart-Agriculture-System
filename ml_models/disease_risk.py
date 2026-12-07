"""
Weather that favours a specific crop disease, from the farm's real 5-day / 3-hour forecast.
These are published infection-risk rules, not predictions that the disease is present:

  late_blight    potato, tomato. Hutton criteria (AHDB Potatoes, UK, 2017, which replaced
                 the Smith Period): two consecutive days, each with a minimum temperature of
                 at least 10 C and at least 6 hours of relative humidity >= 90%.
  rice_blast     rice. Blast spreads in long humid spells at 20-30 C (IRRI Rice Knowledge
                 Bank): 12 hours or more in a row at >= 90% humidity and 20-30 C.
  wheat_rust     wheat, December-March. Yellow (stripe) rust infects in cool, moist weather
                 (ICAR-IIWBR advisories, 10-20 C with dew): two or more days with 6+ hours at
                 >= 90% humidity and 8-18 C.
  downy_mildew   grapes. The "10-10-24" rule for primary infection: at least 10 mm of rain
                 in a day with the temperature staying at or above 10 C.

Forecast humidity is for the air near the ground, not the leaf surface, so these are risk
warnings. Each alert says so.
"""
from datetime import timedelta

RULE_CROPS = {
    'late_blight': {'potato', 'tomato'},
    'rice_blast': {'rice'},
    'wheat_rust': {'wheat'},
    'downy_mildew': {'grapes'},
}
RUST_MONTHS = (12, 1, 2, 3)


def _by_day(slots):
    days = {}
    for s in slots:
        days.setdefault(s['time'].date(), []).append(s)
    return days


def disease_risk_alerts(slots, now, crops):
    """Alert dicts in the weather_alerts shape ({'kind', 'severity', 'text_key', 'params'})
    for the crops given. Only future slots count."""
    crops = set(crops or ())
    slots = [s for s in slots if s['time'] > now]
    days = _by_day(slots)
    dates = sorted(days)
    out = []

    def add(key, crop_set, **params):
        if crops & crop_set:
            out.append({'kind': 'disease_risk', 'severity': 'warning', 'text_key': key, 'params': params})

    if crops & RULE_CROPS['late_blight']:
        hutton = [d for d in dates if min(s['tmin'] for s in days[d]) >= 10
                  and sum(s['humidity'] >= 90 for s in days[d]) * 3 >= 6]
        for d in hutton:
            if d + timedelta(days=1) in hutton:
                add('late_blight', RULE_CROPS['late_blight'], day=d)
                break

    if crops & RULE_CROPS['rice_blast']:
        run, start = 0, None
        for s in slots:
            if s['humidity'] >= 90 and 20 <= s['temp'] <= 30:
                run, start = run + 1, start or s['time']
                if run * 3 >= 12:
                    add('rice_blast', RULE_CROPS['rice_blast'], when=start, hours=run * 3)
                    break
            else:
                run, start = 0, None

    if crops & RULE_CROPS['wheat_rust']:
        cool = [d for d in dates if d.month in RUST_MONTHS
                and sum(s['humidity'] >= 90 and 8 <= s['temp'] <= 18 for s in days[d]) * 3 >= 6]
        if len(cool) >= 2:
            add('wheat_rust', RULE_CROPS['wheat_rust'], day=cool[0], days=len(cool))

    if crops & RULE_CROPS['downy_mildew']:
        for d in dates:
            rain = sum(s['rain'] for s in days[d])
            if rain >= 10 and min(s['tmin'] for s in days[d]) >= 10:
                add('downy_mildew', RULE_CROPS['downy_mildew'], day=d, mm=round(rain))
                break
    return out
