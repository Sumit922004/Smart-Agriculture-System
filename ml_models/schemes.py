"""
Government scheme guide: central schemes for farmers, with who can apply, and a simple
eligibility check from a few answers.

Every fact here was read on the scheme's official page on CHECKED (sources below). Where an
official page did not state a figure (SMAM subsidy %, PKVY amount per hectare), the guide
does not give one and sends the farmer to the official office instead. Rules change: each
card shows the date it was checked and links to the source.
"""
CHECKED = '29 Oct 2026'
TWO_HA_ACRES = 4.94  # 2 hectares, the small/marginal farmer limit used by several schemes

# answers: land ('own' | 'tenant' | 'none'), acres (float or None), age (int or None),
#          tax (bool: paid income tax last year), govt (bool: government employee or
#          pensioner with Rs 10,000+/month, or a professional like doctor/lawyer/CA),
#          social (bool: member of NPS / ESIC / EPFO)
YES, MAYBE, NO = 'yes', 'maybe', 'no'


def _pm_kisan(a):
    if a['land'] != 'own':
        return NO, 'Only for families with farmland in their own name.'
    if a['tax'] or a['govt']:
        return NO, 'Income tax payers, government employees/pensioners (Rs 10,000+ pension) and practising professionals are excluded.'
    return YES, 'You own farmland and are not in an excluded group.'


def _pmfby(a):
    if a['land'] == 'none':
        return NO, 'For farmers growing a crop, on own or rented land.'
    return YES, 'Open to all farmers growing notified crops, including tenants and sharecroppers.'


def _kcc(a):
    if a['land'] == 'none':
        return MAYBE, 'Mainly for cultivators; groups (SHG/JLG) of landless farmers can also apply.'
    return YES, 'Owner farmers, tenants, oral lessees and sharecroppers can all apply.'


def _shc(a):
    if a['land'] == 'none':
        return NO, 'For farmers with land to test.'
    return YES, 'Available to all farmers.'


def _pm_kmy(a):
    if a['land'] != 'own':
        return NO, 'Needs cultivable land in your name in the land records.'
    if a['acres'] is not None and a['acres'] > TWO_HA_ACRES:
        return NO, 'Only for small and marginal farmers (up to 2 hectares, about 4.9 acres).'
    if a['age'] is not None and not 18 <= a['age'] <= 40:
        return NO, 'You must join between age 18 and 40.'
    if a['social']:
        return NO, 'Not for members of NPS, ESIC or EPFO.'
    if a['tax'] or a['govt']:
        return NO, 'Higher-income groups (as in PM-KISAN) are excluded.'
    if a['age'] is None or a['acres'] is None:
        return MAYBE, 'Possible: needs age 18-40 and land up to 2 hectares.'
    return YES, 'Age 18-40 with up to 2 hectares in your name.'


def _pdmc(a):
    if a['land'] == 'none':
        return NO, 'For farmers installing drip or sprinkler on their field.'
    if a['land'] == 'tenant':
        return MAYBE, 'Open to all farmers, but on rented land the office may ask for the owner\'s consent or a long lease.'
    if a['acres'] is not None and a['acres'] <= TWO_HA_ACRES:
        return YES, 'As a small/marginal farmer you can get 55% of the cost.'
    return YES, 'Farmers with more than 2 hectares get 45% of the cost.'


def _kusum(a):
    if a['land'] == 'none':
        return NO, 'For farmers with land and an irrigation need.'
    return MAYBE, 'Run by your state; pumps are given within a yearly state quota.'


def _enam(a):
    if a['land'] == 'none':
        return MAYBE, 'For anyone who sells farm produce in an e-NAM mandi.'
    return YES, 'Any farmer who sells produce can register, free.'


def _aif(a):
    return MAYBE, 'Only if you plan to build storage, grading, processing or similar on or near your farm.'


def _smam(a):
    if a['land'] == 'none':
        return MAYBE, 'Mainly for cultivators; groups can set up Custom Hiring Centres.'
    return MAYBE, 'Open to farmers; the state decides yearly quotas and selection (often by lottery).'


def _pkvy(a):
    if a['land'] == 'none':
        return NO, 'For farmers converting their land to organic.'
    if a['acres'] is not None and a['acres'] > TWO_HA_ACRES:
        return NO, 'Maximum land holding is 2 hectares (about 4.9 acres).'
    return MAYBE, 'Joined as a group (cluster) through your state; up to 2 hectares per farmer.'


SCHEMES = [
    {
        'key': 'pm_kisan', 'name': 'PM-KISAN (Pradhan Mantri Kisan Samman Nidhi)', 'tag': 'Income support', 'icon': 'fa-indian-rupee-sign',
        'rule': _pm_kisan,
        'gives': ['₹6,000 a year, paid in three instalments of ₹2,000 straight to your bank account.'],
        'who': ['Farmer families (husband, wife, minor children) with farmland in their name.',
                'Not for: institutional landholders; current/former constitutional post holders, ministers, MPs, MLAs, mayors, '
                'district panchayat chairpersons; serving or retired government employees (except Group D / MTS); pensioners '
                'with ₹10,000+ a month; people who paid income tax last year; practising doctors, engineers, lawyers, CAs, architects.'],
        'how': ['Register on the PM-KISAN website ("New Farmer Registration") or the PM-KISAN app, or at a Common Service Centre (CSC).',
                'eKYC is compulsory (OTP, biometric at CSC, or face authentication in the app).',
                'Check your instalments any time with "Know Your Status".'],
        'docs': ['Aadhaar', 'Bank account linked to Aadhaar', 'Land record'],
        'note': 'Payments are on hold for some cases under verification, e.g. land bought after 1 Feb 2019, or two members of one family receiving it.',
        'contact': 'Helpdesk query form and Kisan eMitra chatbot on the website',
        'url': 'https://pmkisan.gov.in/', 'source': 'https://pmkisan.gov.in/',
    },
    {
        'key': 'pmfby', 'name': 'PMFBY (Pradhan Mantri Fasal Bima Yojana): crop insurance', 'tag': 'Insurance', 'icon': 'fa-shield-heart',
        'rule': _pmfby,
        'gives': ['Pays for crop loss from drought, dry spells, flood, storms, hail, landslide, fire, lightning, pests and diseases.',
                  'Also covers sowing prevented by bad weather, local losses like hail on your field, and loss within 14 days after harvest '
                  'while the crop dries in the field (cyclone or unseasonal rain).',
                  'You pay at most 2% of the sum insured for kharif food grains and oilseeds, 1.5% for rabi, and 5% for commercial '
                  'and horticultural crops. The government pays the rest.'],
        'who': ['All farmers growing a notified crop in a notified area, including tenants and sharecroppers.',
                'Not covered: damage by animals, theft, war, riots.'],
        'how': ['Enrol through your bank, a Common Service Centre, an insurance agent, or yourself on the PMFBY website before your state\'s last date for the season.',
                'Report crop loss quickly: call 14447 (Krishi Rakshak helpline) or use the Crop Insurance app.'],
        'docs': ['Aadhaar', 'Bank account', 'Land record or tenancy/sowing certificate', 'Sowing details'],
        'note': 'Use the premium calculator on the PMFBY website, or the Crop Insurance page in this app.',
        'contact': 'Helpline 14447 · WhatsApp 7065514447',
        'url': 'https://pmfby.gov.in/', 'source': 'https://pmfby.gov.in/faq',
    },
    {
        'key': 'kcc', 'name': 'Kisan Credit Card (KCC)', 'tag': 'Loan', 'icon': 'fa-credit-card',
        'rule': _kcc,
        'gives': ['Crop loans and farm credit from a bank in one card, for seeds, fertilizer, post-harvest costs, household needs and farm equipment.',
                  'With the government\'s interest support and on-time repayment, short-term crop loans cost about 4% a year.'],
        'who': ['Owner farmers (single or joint), tenant farmers, oral lessees and sharecroppers.',
                'Self Help Groups or Joint Liability Groups of farmers.'],
        'how': ['Apply at your bank branch or on your bank\'s website ("Kisan Credit Card"). The bank replies in a few working days.',
                'PM-KISAN farmers can also download a simple KCC form from the PM-KISAN website.'],
        'docs': ['Filled form and 2 photos', 'ID and address proof (Aadhaar, voter ID, etc.)', 'Land record certified by revenue authorities',
                 'Crops grown and area', 'Security documents for larger loan limits, as the bank asks'],
        'contact': 'Your bank branch',
        'url': 'https://www.myscheme.gov.in/schemes/kcc', 'source': 'https://www.myscheme.gov.in/schemes/kcc',
    },
    {
        'key': 'pm_kmy', 'name': 'PM Kisan Maandhan Yojana (PM-KMY): farmer pension', 'tag': 'Pension', 'icon': 'fa-person-cane',
        'rule': _pm_kmy,
        'gives': ['A pension of at least ₹3,000 a month from age 60.',
                  'The government adds the same amount as you contribute each month.',
                  'If you die, your spouse gets 50% as family pension. You can exit early and get your contributions back with interest.'],
        'who': ['Small and marginal farmers with up to 2 hectares in the land records (name in records as on 1 Aug 2019), aged 18 to 40 when joining.',
                'Not for members of NPS, ESIC or EPFO, those in PM-SYM or PM Vyapari Maandhan, or the higher-income groups excluded from PM-KISAN.'],
        'how': ['Visit your nearest Common Service Centre (CSC). Pay the first contribution in cash there; after that it is paid monthly from your bank account.',
                'The monthly amount is worked out from your age when you join.'],
        'docs': ['Aadhaar', 'Savings bank account (or PM-KISAN account) with IFSC'],
        'contact': 'Nearest Common Service Centre',
        'url': 'https://www.myscheme.gov.in/schemes/pmkmdy', 'source': 'https://www.myscheme.gov.in/schemes/pmkmdy',
    },
    {
        'key': 'pdmc', 'name': 'Per Drop More Crop (drip & sprinkler subsidy)', 'tag': 'Irrigation', 'icon': 'fa-droplet',
        'rule': _pdmc,
        'gives': ['Subsidy for drip or sprinkler irrigation: 55% of the cost for small and marginal farmers (up to 2 hectares), 45% for other farmers.',
                  'Up to 5 hectares per farmer, paid by Direct Benefit Transfer to your bank account.',
                  'Also support for farm ponds, water harvesting and water lifting when linked to micro-irrigation.'],
        'who': ['All farmers. Only BIS-marked systems qualify.'],
        'how': ['Contact your Block or District Agriculture Office (through your Gram Panchayat) or call the Kisan Call Centre, 1800-180-1551.',
                'Collect and submit the application form; install with an approved company or yourself.'],
        'docs': ['Aadhaar', 'Bank account', 'Land record'],
        'note': 'Since 2022-23 it runs as part of PM-RKVY.',
        'contact': 'Kisan Call Centre 1800-180-1551 · Block/District Agriculture Office',
        'url': 'https://pdmc.da.gov.in/', 'source': 'https://www.myscheme.gov.in/schemes/pmksypdmc',
    },
    {
        'key': 'kusum', 'name': 'PM-KUSUM (solar pumps for farmers)', 'tag': 'Solar pump', 'icon': 'fa-solar-panel',
        'rule': _kusum,
        'gives': ['Central subsidy of up to 30% (50% in some states/areas) of the cost of a standalone solar pump, or to solarise your existing grid-connected pump.',
                  'Farmers can also put up a solar power plant of up to 2 MW on barren or fallow land and sell the electricity to the local power company.'],
        'who': ['Farmers, through the department your state has named for the scheme.'],
        'how': ['Apply only through your state\'s official agency (agriculture, energy or renewable energy department).',
                'Beware of fake PM-KUSUM websites that ask for registration fees: the ministry has named several.'],
        'docs': ['Aadhaar', 'Bank account', 'Land record', 'Details of your existing pump (for solarisation)'],
        'contact': 'Toll-free 1800-180-3333 (MNRE)',
        'url': 'https://pmkusum.mnre.gov.in/', 'source': 'https://pmkusum.mnre.gov.in/',
    },
    {
        'key': 'shc', 'name': 'Soil Health Card', 'tag': 'Soil test', 'icon': 'fa-flask',
        'rule': _shc,
        'gives': ['A free or low-cost test of your soil, with fertilizer and soil-correction advice for your field, so you buy only what the soil needs.'],
        'who': ['All farmers.'],
        'how': ['Ask your District or Block Agriculture Officer for a soil test and card. An agent collects the sample from your field.',
                'Then use the Fertilizer Guide in this app with your card\'s N, P, K and pH values.'],
        'docs': ['Aadhaar', 'Land details'],
        'contact': 'District / Block Agriculture Officer',
        'url': 'https://soilhealth.dac.gov.in/', 'source': 'https://www.myscheme.gov.in/schemes/rkvyshfshc',
    },
    {
        'key': 'enam', 'name': 'e-NAM (National Agriculture Market)', 'tag': 'Selling', 'icon': 'fa-store',
        'rule': _enam,
        'gives': ['Sell in e-NAM mandis online to more buyers, with transparent bidding and live prices of nearby mandis.',
                  'Payment straight to your bank account (RTGS, NEFT, UPI); some states allow part in cash.'],
        'who': ['Any farmer selling produce in an e-NAM mandi. Registration is free.'],
        'how': ['Register on the e-NAM website or app (type "Farmer", choose your mandi), or at the mandi gate entry.',
                'The mandi (APMC) approves you and sends your permanent login.'],
        'docs': ['Name, address, mobile number', 'Bank passbook or cancelled cheque', 'Any government ID'],
        'contact': 'Toll-free 1800-270-0224',
        'url': 'https://enam.gov.in/', 'source': 'https://enam.gov.in/stakeholders-Involved/farmers',
    },
    {
        'key': 'aif', 'name': 'Agriculture Infrastructure Fund (AIF)', 'tag': 'Storage loan', 'icon': 'fa-warehouse',
        'rule': _aif,
        'gives': ['3% a year interest subsidy on bank loans up to ₹2 crore per project, for up to 7 years.',
                  'Credit guarantee (CGTMSE) on loans up to ₹2 crore, with the fee paid by the government.'],
        'who': ['Individual farmers, FPOs, cooperatives, agri-entrepreneurs and others, for projects like warehouses, cold storage, '
                'sorting/grading, ripening chambers, primary processing, custom hiring centres or polyhouses. Tractors are not covered for individuals.'],
        'how': ['Apply on the AIF portal and through your bank. The scheme runs until 2032-33.'],
        'docs': ['Project report', 'KYC documents', 'Land/lease papers for the project site'],
        'contact': 'AIF portal and your bank',
        'url': 'https://agriinfra.dac.gov.in/', 'source': 'https://agriinfra.dac.gov.in/Home/SchemeOverview',
    },
    {
        'key': 'smam', 'name': 'Farm machinery subsidy (SMAM)', 'tag': 'Machinery', 'icon': 'fa-tractor',
        'rule': _smam,
        'gives': ['Subsidy on farm machinery and implements, or to set up a Custom Hiring Centre. Centre and state share the cost.',
                  'Subsidy rates depend on the machine and your category; check them in the official subsidy calculator before buying.'],
        'who': ['Farmers registered on the DBT agriculture machinery portal with Aadhaar e-KYC; states set yearly quotas.'],
        'how': ['Register and apply on the official portal for one implement; choose a dealer; the dealer uploads the bill.',
                'Apply afresh each year: last year\'s waiting list is not carried forward.'],
        'docs': ['Aadhaar (e-KYC)', 'Bank account', 'Land record'],
        'contact': 'support-agrimech@gov.in',
        'url': 'https://agrimachinery.nic.in/', 'source': 'https://agrimachinery.nic.in/Index/Index',
    },
    {
        'key': 'pkvy', 'name': 'Paramparagat Krishi Vikas Yojana (PKVY): organic farming', 'tag': 'Organic', 'icon': 'fa-leaf',
        'rule': _pkvy,
        'gives': ['Support to switch to organic farming in a farmer group (cluster), with low-cost PGS-India organic certification and market linkages.'],
        'who': ['Farmers with up to 2 hectares, joining through a cluster or group.'],
        'how': ['Contact your state\'s regional council for organic farming (through the District Agriculture Office); clusters are included in the state\'s yearly plan.'],
        'docs': ['Aadhaar', 'Land record', 'Bank account'],
        'note': 'The amount per hectare is set in the scheme guidelines; ask the agriculture office for the current figure.',
        'contact': 'District Agriculture Office',
        'url': 'https://pgsindia-ncof.gov.in/', 'source': 'https://www.myscheme.gov.in/schemes/pkvy',
    },
]

ORDER = {YES: 0, MAYBE: 1, NO: 2}


def check(answers):
    """Every scheme with (verdict, reason) for these answers, likely ones first."""
    out = []
    for s in SCHEMES:
        verdict, reason = s['rule'](answers)
        out.append({**{k: v for k, v in s.items() if k != 'rule'}, 'verdict': verdict, 'reason': reason})
    return sorted(out, key=lambda s: ORDER[s['verdict']])


def parse_answers(form):
    """Answers from a submitted form, tolerating blanks."""
    def num(name, kind):
        try:
            v = kind(form.get(name, ''))
            return v if v >= 0 else None
        except (TypeError, ValueError):
            return None
    land = form.get('land')
    return {
        'land': land if land in ('own', 'tenant', 'none') else 'own',
        'acres': num('acres', float), 'age': num('age', int),
        'tax': form.get('tax') == 'yes', 'govt': form.get('govt') == 'yes', 'social': form.get('social') == 'yes',
    }
