from datetime import datetime, timedelta

# Growth-stage timelines for annual / single-cycle field crops, expressed as
# {day offset from sowing: stage}. Day counts are standard Indian-agriculture
# averages for the crop under normal conditions — real timing shifts with
# variety, soil, and weather, so stages are shown as a guide, not a guarantee.
#
# Perennial tree/vine crops (mango, coconut, coffee, etc.) are deliberately
# excluded — "days since sowing" doesn't apply to a crop that takes years to
# first bear fruit and then fruits annually. Those need an orchard-care
# calendar, not a sowing-to-harvest one; PERENNIAL_CROPS below is checked
# before generating a timeline so the caller can show an honest message
# instead of a fabricated one.

CROP_GROWTH_STAGES = {
    'rice': [
        (0, 'Nursery / Transplanting', ['Prepare and transplant nursery seedlings', 'Puddle and level the field']),
        (20, 'Tillering', ['Apply first nitrogen split (urea)', 'Maintain 2-5cm standing water']),
        (55, 'Panicle Initiation', ['Apply second nitrogen split', 'Scout for stem borer and leaf folder']),
        (80, 'Flowering', ['Maintain consistent water level', 'Watch for neck blast in humid weather']),
        (100, 'Grain Filling', ['Begin reducing water gradually', 'Guard against birds/rodents as grain fills']),
        (130, 'Harvest', ['Drain field 10-15 days before harvest', 'Harvest when ~80% of grains turn golden']),
    ],
    'maize': [
        (0, 'Sowing', ['Sow at 60x20cm spacing', 'Apply basal NPK dose']),
        (25, 'Vegetative (Knee-high)', ['First top-dress of nitrogen', 'Inter-cultivate to control weeds']),
        (55, 'Tasseling / Silking', ['Second nitrogen top-dress', 'Ensure adequate soil moisture — critical stage']),
        (75, 'Grain Filling', ['Monitor for fall armyworm', 'Maintain irrigation through milk stage']),
        (100, 'Maturity / Harvest', ['Harvest when husks turn brown and kernels harden']),
    ],
    'chickpea': [
        (0, 'Sowing', ['Sow with seed treatment (Rhizobium/fungicide)', 'Ensure good seed-to-soil contact']),
        (25, 'Vegetative', ['Light irrigation if soil is dry', 'Weed once at 30-35 days']),
        (55, 'Flowering', ['Watch for pod borer (Helicoverpa)', 'Avoid waterlogging']),
        (80, 'Pod Filling', ['Protective spray if pod borer is active', 'Reduce irrigation as pods mature']),
        (110, 'Harvest', ['Harvest when plants turn yellow-brown and pods rattle']),
    ],
    'kidneybeans': [
        (0, 'Sowing', ['Sow at recommended spacing', 'Apply basal fertilizer dose']),
        (20, 'Vegetative', ['First weeding/earthing up', 'Light irrigation as needed']),
        (45, 'Flowering', ['Avoid moisture stress during flowering', 'Scout for pod borer']),
        (65, 'Pod Development', ['Maintain even soil moisture', 'Watch for anthracnose in wet weather']),
        (95, 'Harvest', ['Harvest when pods dry and rattle']),
    ],
    'pigeonpeas': [
        (0, 'Sowing', ['Sow with wide row spacing for a long-duration crop', 'Apply basal fertilizer']),
        (40, 'Vegetative', ['Weed at 30 and 60 days', 'Light irrigation during dry spells']),
        (100, 'Flowering', ['Scout for pod borer and pod fly', 'Avoid nitrogen excess late season']),
        (140, 'Pod Filling', ['Protective spray if pod borer pressure is high']),
        (170, 'Harvest', ['Harvest in 2-3 pickings as pods mature (uneven ripening is normal)']),
    ],
    'mothbeans': [
        (0, 'Sowing', ['Broadcast or line-sow in light, well-drained soil']),
        (20, 'Vegetative', ['Minimal input crop — one light weeding usually enough']),
        (40, 'Flowering', ['Avoid waterlogging — this crop tolerates drought, not standing water']),
        (60, 'Pod Filling', ['Watch for yellow mosaic virus in humid conditions']),
        (80, 'Harvest', ['Harvest when pods turn brown and brittle']),
    ],
    'mungbean': [
        (0, 'Sowing', ['Sow with Rhizobium seed treatment', 'Apply light basal dose']),
        (15, 'Vegetative', ['First weeding around 15-20 days']),
        (35, 'Flowering', ['Avoid moisture stress — short flowering window']),
        (50, 'Pod Filling', ['Scout for yellow mosaic virus and whitefly']),
        (70, 'Harvest', ['Pick pods as they mature — mungbean ripens unevenly, 2-3 pickings typical']),
    ],
    'blackgram': [
        (0, 'Sowing', ['Sow with seed treatment', 'Apply basal fertilizer dose']),
        (20, 'Vegetative', ['Weed at 20-25 days']),
        (40, 'Flowering', ['Avoid waterlogging during flowering']),
        (60, 'Pod Filling', ['Watch for yellow mosaic virus']),
        (85, 'Harvest', ['Harvest when 80% of pods turn black/brown']),
    ],
    'lentil': [
        (0, 'Sowing', ['Sow into residual moisture (rabi crop)', 'Apply basal fertilizer']),
        (30, 'Vegetative', ['One light irrigation if very dry']),
        (70, 'Flowering', ['Watch for aphids and pod borer']),
        (100, 'Pod Filling', ['Avoid excess irrigation — promotes vegetative growth over pods']),
        (120, 'Harvest', ['Harvest when pods turn brown and leaves shed']),
    ],
    'cotton': [
        (0, 'Sowing', ['Sow at recommended spacing for variety', 'Apply basal fertilizer']),
        (35, 'Vegetative / Squaring', ['First nitrogen top-dress', 'Begin regular pink bollworm monitoring']),
        (65, 'Flowering', ['Second nitrogen split', 'Maintain consistent irrigation — flowering is moisture-sensitive']),
        (100, 'Boll Development', ['Continue pest scouting (bollworm, whitefly)', 'Avoid moisture stress']),
        (140, 'Boll Opening / First Picking', ['Begin picking as bolls open', 'Pick in dry conditions to avoid staining']),
        (170, 'Final Picking', ['Complete remaining pickings over following weeks']),
    ],
    'jute': [
        (0, 'Sowing', ['Broadcast or line-sow in well-prepared, moist soil']),
        (30, 'Vegetative', ['Thin seedlings, first weeding']),
        (60, 'Elongation', ['Top-dress nitrogen', 'Maintain adequate soil moisture for fibre growth']),
        (90, 'Flowering', ['Best fibre quality comes from harvesting before full flowering']),
        (110, 'Harvest', ['Cut plants, retting in water to separate fibre']),
    ],
    'watermelon': [
        (0, 'Sowing', ['Sow on raised beds/ridges with good drainage']),
        (20, 'Vine Growth', ['Train vines, apply first fertigation']),
        (40, 'Flowering', ['Ensure pollinator activity (bees) during flowering']),
        (60, 'Fruit Development', ['Maintain even irrigation to avoid fruit cracking']),
        (85, 'Harvest', ['Harvest when the tendril nearest the fruit dries and the ground spot yellows']),
    ],
    'muskmelon': [
        (0, 'Sowing', ['Sow on raised beds with good drainage']),
        (20, 'Vine Growth', ['Train vines, first fertigation']),
        (40, 'Flowering', ['Ensure pollinator activity during flowering']),
        (65, 'Fruit Development', ['Maintain even irrigation, avoid water stress near harvest']),
        (90, 'Harvest', ['Harvest at "full slip" — fruit separates easily from the vine']),
    ],
    'banana': [
        (0, 'Planting', ['Plant healthy sword suckers or tissue-culture plantlets']),
        (90, 'Vegetative Growth', ['Regular fertigation', 'Remove excess suckers, keep one follower']),
        (180, 'Flowering / Bunch Emergence', ['Prop plants to prevent lodging once bunch emerges']),
        (240, 'Fruit Filling', ['Bag bunches to protect from pests/sunscald', 'Maintain irrigation']),
        (300, 'Harvest', ['Harvest when fingers fill out and turn light green/angles round off']),
    ],
    'papaya': [
        (0, 'Planting', ['Transplant healthy seedlings, ensure good drainage (papaya hates waterlogging)']),
        (90, 'Vegetative Growth', ['Regular fertigation', 'Stake young plants in windy areas']),
        (150, 'Flowering', ['Identify and remove excess male plants (keep ~10% for pollination)']),
        (210, 'Fruit Development', ['Maintain consistent irrigation and nutrition']),
        (270, 'Harvest', ['Harvest when fruit shows first yellow streaks; ripens further off the plant']),
    ],
    'wheat': [
        (0, 'Sowing', ['Sow at recommended seed rate and row spacing', 'Apply basal fertilizer dose']),
        (25, 'Crown Root Initiation', ['First irrigation and nitrogen top-dress — the single most critical stage for wheat']),
        (55, 'Tillering', ['Second nitrogen split', 'Weed control before tillers set']),
        (75, 'Jointing / Stem Elongation', ['Irrigate at this stage if moisture is short']),
        (100, 'Flowering / Heading', ['Avoid moisture stress — directly affects grain count']),
        (130, 'Harvest', ['Harvest when grain moisture drops and stalks turn golden-brown']),
    ],
    'barley': [
        (0, 'Sowing', ['Sow into well-prepared, moist seedbed', 'Apply basal fertilizer dose']),
        (20, 'Tillering', ['First nitrogen top-dress', 'Weed control']),
        (50, 'Jointing', ['Irrigate if soil moisture is low — barley is more drought-tolerant than wheat but still responds']),
        (75, 'Heading / Flowering', ['Avoid excess nitrogen late — promotes lodging and hurts malting quality']),
        (110, 'Harvest', ['Harvest when grain hardens and moisture drops below storage threshold']),
    ],
    'sugarcane': [
        (0, 'Planting', ['Plant healthy 2-3 budded setts in furrows', 'Treat setts with fungicide before planting']),
        (45, 'Germination / Sprouting', ['Maintain consistent moisture for even sprouting', 'Gap-fill where setts failed']),
        (120, 'Tillering', ['First major nitrogen split', 'Earth up around the base']),
        (200, 'Grand Growth (Stem Elongation)', ['Heaviest water and nutrient demand of the whole crop', 'Support/prop canes to prevent lodging']),
        (300, 'Maturity / Ripening', ['Reduce irrigation to concentrate sugar content']),
        (330, 'Harvest', ['Harvest when sucrose content peaks — test a sample cane if unsure']),
    ],
    'tobacco': [
        (0, 'Transplanting', ['Transplant healthy seedlings from the nursery bed', 'Ensure good drainage']),
        (25, 'Vegetative Establishment', ['First nitrogen top-dress', 'Maintain consistent moisture']),
        (55, 'Topping', ['Remove the flower bud (topping) to redirect growth into leaf size and quality']),
        (90, 'Leaf Maturation', ['Begin priming (harvesting) lower leaves as they ripen, working upward']),
        (130, 'Final Harvest', ['Complete priming of upper leaves', 'Begin curing immediately after each priming']),
    ],
    'groundnut': [
        (0, 'Sowing', ['Sow with Rhizobium seed treatment (groundnut fixes its own nitrogen)', 'Ensure loose, well-drained soil for pegging']),
        (25, 'Vegetative Growth', ['Light earthing-up begins ahead of pegging']),
        (50, 'Flowering & Pegging', ['Ensure calcium (gypsum) availability — critical for pod filling, not just N/P/K']),
        (80, 'Pod Development', ['Maintain consistent soil moisture — pods form underground and are sensitive to drought here']),
        (110, 'Harvest', ['Harvest when inner shell veins darken; avoid harvesting too early or too late']),
    ],
}

# Perennial tree/vine crops: multi-year establishment, then annual fruiting
# cycles. Not modeled here — shown to the user with an honest explanation
# instead of inventing a "sowing to harvest" timeline that doesn't apply.
PERENNIAL_CROPS = {'pomegranate', 'mango', 'grapes', 'apple', 'orange', 'coconut', 'coffee'}


def is_perennial(crop):
    return crop.lower().strip() in PERENNIAL_CROPS


def has_calendar_support(crop):
    return crop.lower().strip() in CROP_GROWTH_STAGES


def get_calendar_tasks(crop, sowing_date):
    """
    Build the full growth-stage timeline for a crop from its sowing date,
    tagging each stage as done / today / upcoming relative to the current date.
    `sowing_date` is a date object or an ISO 'YYYY-MM-DD' string.
    """
    crop_lower = crop.lower().strip()
    stages = CROP_GROWTH_STAGES.get(crop_lower)
    if not stages:
        return None

    if isinstance(sowing_date, str):
        sowing_date = datetime.strptime(sowing_date, '%Y-%m-%d').date()

    today = datetime.now().date()
    timeline = []
    for day_offset, stage_name, tasks in stages:
        stage_date = sowing_date + timedelta(days=day_offset)
        if stage_date < today:
            status = 'done'
        elif stage_date == today:
            status = 'today'
        else:
            status = 'upcoming'
        timeline.append({
            'stage': stage_name,
            'date': stage_date,
            'day_offset': day_offset,
            'tasks': tasks,
            'status': status,
            'days_away': (stage_date - today).days
        })
    return timeline


def get_next_task(crop, sowing_date):
    """Return the nearest not-yet-done stage (today or upcoming), or None if the
    whole timeline is already in the past (harvest has passed)."""
    timeline = get_calendar_tasks(crop, sowing_date)
    if not timeline:
        return None
    for stage in timeline:
        if stage['status'] in ('today', 'upcoming'):
            return stage
    return None
