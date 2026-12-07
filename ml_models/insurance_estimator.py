from ml_models.price_prediction import CROP_BASE_PRICES

# Approximate typical yield (tonnes/hectare), used only to derive an indicative
# Sum Insured for the estimator below. Real PMFBY Sum Insured figures come from
# the state-notified "Scale of Finance" per crop/district, which this app does
# not have access to — treat these numbers as illustrative, not official.
TYPICAL_YIELD_TONNES_PER_HA = {
    'rice': 3.5, 'maize': 3.0, 'chickpea': 1.2, 'kidneybeans': 1.5,
    'pigeonpeas': 1.0, 'mothbeans': 0.6, 'mungbean': 0.7, 'blackgram': 0.8,
    'lentil': 1.0, 'pomegranate': 12.0, 'banana': 35.0, 'mango': 8.0,
    'grapes': 20.0, 'watermelon': 25.0, 'muskmelon': 18.0, 'apple': 12.0,
    'orange': 10.0, 'papaya': 40.0, 'coconut': 8.0, 'cotton': 1.8,
    'jute': 2.2, 'coffee': 0.9
}

# Crops classed as "commercial/horticultural" for PMFBY premium purposes —
# these carry a 5% farmer premium cap regardless of season.
COMMERCIAL_CROPS = {
    'cotton', 'jute', 'coffee', 'pomegranate', 'banana', 'mango', 'grapes',
    'watermelon', 'muskmelon', 'apple', 'orange', 'papaya', 'coconut'
}

# PMFBY farmer premium rate caps (% of Sum Insured)
FARMER_RATE_KHARIF = 0.02
FARMER_RATE_RABI = 0.015
FARMER_RATE_COMMERCIAL = 0.05

# Indicative actuarial premium rates by category, used only to illustrate the
# size of the government subsidy. Actual actuarial rates are set per crop/
# district by the insurer (AIC/empanelled companies) and vary considerably.
ACTUARIAL_RATE_BY_CATEGORY = {
    'Kharif Food & Oilseed Crop': 0.09,
    'Rabi Food & Oilseed Crop': 0.07,
    'Annual Commercial / Horticultural Crop': 0.12,
}


def estimate_pmfby_premium(crop, area_hectares, season):
    """
    Produce an indicative PMFBY (Pradhan Mantri Fasal Bima Yojana) premium
    breakdown for a crop/area/season, using the scheme's published farmer
    premium caps. Sum Insured is approximated from typical yield x market
    price since real Scale-of-Finance tables are not available to this app.
    """
    crop_lower = crop.lower().strip()
    season_lower = season.lower().strip()

    base_price_per_quintal = CROP_BASE_PRICES.get(crop_lower, 3000)
    typical_yield_tonnes = TYPICAL_YIELD_TONNES_PER_HA.get(crop_lower, 2.0)

    # Sum Insured per hectare = typical yield (in quintals) x base price/quintal
    sum_insured_per_ha = (typical_yield_tonnes * 10) * base_price_per_quintal
    sum_insured = round(sum_insured_per_ha * area_hectares, 2)

    if crop_lower in COMMERCIAL_CROPS:
        farmer_rate = FARMER_RATE_COMMERCIAL
        category = 'Annual Commercial / Horticultural Crop'
    elif season_lower == 'rabi':
        farmer_rate = FARMER_RATE_RABI
        category = 'Rabi Food & Oilseed Crop'
    else:
        farmer_rate = FARMER_RATE_KHARIF
        category = 'Kharif Food & Oilseed Crop'

    farmer_premium = round(sum_insured * farmer_rate, 2)

    actuarial_rate = ACTUARIAL_RATE_BY_CATEGORY[category]
    actuarial_premium = round(sum_insured * actuarial_rate, 2)
    government_subsidy = round(max(actuarial_premium - farmer_premium, 0), 2)
    subsidy_pct = round((government_subsidy / actuarial_premium) * 100, 1) if actuarial_premium else 0

    return {
        'crop': crop.capitalize(),
        'season': season.capitalize(),
        'category': category,
        'area_hectares': area_hectares,
        'sum_insured': sum_insured,
        'sum_insured_per_ha': round(sum_insured_per_ha, 2),
        'farmer_premium_rate_pct': round(farmer_rate * 100, 2),
        'farmer_premium': farmer_premium,
        'actuarial_premium_rate_pct': round(actuarial_rate * 100, 2),
        'actuarial_premium': actuarial_premium,
        'government_subsidy': government_subsidy,
        'subsidy_pct_of_actuarial': subsidy_pct
    }
