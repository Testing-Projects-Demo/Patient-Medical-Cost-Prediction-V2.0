"""
config.py
---------
Central configuration for the Hospital Management & Medical Cost Prediction System.
"""

# ── File Paths ─────────────────────────────────────────
RAW_DATA_PATH       = 'healthcare_dataset.csv'
PROCESSED_DATA_PATH = 'processed_data.csv'
MODEL_PATH          = 'patient_cost_model.keras'
RF_MODEL_PATH       = 'rf_model.pkl'
SCALER_PATH         = 'scaler.pkl'
FEATURES_PATH       = 'selected_features.pkl'
IMG_DIR             = 'img'
LAB_REPORTS_DIR     = 'lab_reports'

# ── CSV Storage Files ──────────────────────────────────
PATIENTS_CSV        = 'patients.csv'
LAB_REPORTS_CSV     = 'lab_reports.csv'
INVENTORY_CSV       = 'inventory.csv'
INSURANCE_CSV       = 'insurance_claims.csv'
ICU_CSV             = 'icu_beds.csv'

# ── Role-based Login Credentials ──────────────────────
# Format: username → { password, role, name }
USERS = {
    'admin':      {'password': 'admin123',   'role': 'Admin',          'name': 'Dr. Admin'},
    'doctor1':    {'password': 'doctor123',  'role': 'Doctor',         'name': 'Dr. Priya Sharma'},
    'doctor2':    {'password': 'doc456',     'role': 'Doctor',         'name': 'Dr. Arjun Menon'},
    'reception1': {'password': 'recep123',   'role': 'Receptionist',   'name': 'Kavitha R.'},
    'reception2': {'password': 'recep456',   'role': 'Receptionist',   'name': 'Suresh K.'},
    'labtech1':   {'password': 'lab123',     'role': 'Lab Technician', 'name': 'Ramesh Lab'},
    'labtech2':   {'password': 'lab456',     'role': 'Lab Technician', 'name': 'Meena Lab'},
}

# ── Role → Pages they can access ──────────────────────
ROLE_PAGES = {
    'Admin': [
        '🏠 Dashboard',
        '🔮 Predict & Register',
        '🗂️ Patient Records',
        '🧪 Lab Reports',
        '💊 Drug Interaction',
        '🧬 Disease Risk',
        '🏥 ICU Bed Tracker',
        '📉 Readmission Risk',
        '📦 Medicine Inventory',
        '🏦 Insurance Claims',
        '📊 Data Analysis',
        '📈 Model Report',
    ],
    'Doctor': [
        '🔮 Predict & Register',
        '🗂️ Patient Records',
        '🧪 Lab Reports',
        '💊 Drug Interaction',
        '🧬 Disease Risk',
        '🏥 ICU Bed Tracker',
        '📉 Readmission Risk',
    ],
    'Receptionist': [
        '🔮 Predict & Register',
        '🗂️ Patient Records',
        '🏦 Insurance Claims',
        '🏥 ICU Bed Tracker',
    ],
    'Lab Technician': [
        '🗂️ Patient Records',
        '🧪 Lab Reports',
    ],
}

# ── Dataset Values ─────────────────────────────────────
MEDICAL_CONDITIONS  = ['Arthritis', 'Asthma', 'Cancer', 'Diabetes', 'Hypertension', 'Obesity']
INSURANCE_PROVIDERS = ['Aetna', 'Blue Cross', 'Cigna', 'Medicare', 'UnitedHealthcare']
BLOOD_TYPES         = ['A+', 'A-', 'B+', 'B-', 'O+', 'O-', 'AB+', 'AB-']
ADMISSION_TYPES     = ['Elective', 'Emergency', 'Urgent']
TEST_RESULTS        = ['Normal', 'Inconclusive', 'Abnormal']
GENDERS             = ['Male', 'Female']
ROOM_TYPES          = ['General Ward', 'Semi-Private', 'Private', 'ICU']
MEDICATIONS         = ['Aspirin', 'Ibuprofen', 'Lipitor', 'Paracetamol', 'Penicillin']

# ── Auto Stay & Room per Condition ─────────────────────
CONDITION_STAY_DAYS = {
    'Arthritis':    5,
    'Asthma':       4,
    'Cancer':       14,
    'Diabetes':     7,
    'Hypertension': 4,
    'Obesity':      3,
}
CONDITION_ROOM_TYPE = {
    'Arthritis':    'General Ward',
    'Asthma':       'Semi-Private',
    'Cancer':       'Private',
    'Diabetes':     'Semi-Private',
    'Hypertension': 'General Ward',
    'Obesity':      'General Ward',
}

# ── Real Clinical Medications per Disease ──────────────
CONDITION_MEDICATIONS = {
    'Arthritis': [
        'Methotrexate (DMARD)', 'Hydroxychloroquine (DMARD)', 'Sulfasalazine (DMARD)',
        'Naproxen (NSAID)', 'Diclofenac (NSAID)', 'Celecoxib (COX-2 inhibitor)',
        'Prednisolone (Corticosteroid)', 'Etanercept (Biologic)',
        'Adalimumab (Biologic)', 'Leflunomide (DMARD)',
    ],
    'Asthma': [
        'Salbutamol (SABA inhaler)', 'Formoterol (LABA inhaler)', 'Salmeterol (LABA inhaler)',
        'Budesonide (ICS inhaler)', 'Fluticasone (ICS inhaler)', 'Beclomethasone (ICS inhaler)',
        'Montelukast (Leukotriene antagonist)', 'Ipratropium (Anticholinergic)',
        'Theophylline (Methylxanthine)', 'Prednisolone (Oral corticosteroid)',
    ],
    'Cancer': [
        'Doxorubicin (Anthracycline chemo)', 'Paclitaxel (Taxane chemo)',
        'Cisplatin (Platinum chemo)', 'Cyclophosphamide (Alkylating chemo)',
        'Fluorouracil (Antimetabolite chemo)', 'Tamoxifen (Hormonal therapy)',
        'Anastrozole (Aromatase inhibitor)', 'Trastuzumab (Targeted therapy)',
        'Rituximab (Monoclonal antibody)', 'Imatinib (Tyrosine kinase inhibitor)',
    ],
    'Diabetes': [
        'Metformin (Biguanide)', 'Glibenclamide (Sulfonylurea)', 'Glipizide (Sulfonylurea)',
        'Sitagliptin (DPP-4 inhibitor)', 'Vildagliptin (DPP-4 inhibitor)',
        'Empagliflozin (SGLT-2 inhibitor)', 'Dapagliflozin (SGLT-2 inhibitor)',
        'Liraglutide (GLP-1 agonist)', 'Insulin Glargine (Long-acting insulin)',
        'Insulin Aspart (Rapid-acting insulin)',
    ],
    'Hypertension': [
        'Amlodipine (Calcium channel blocker)', 'Nifedipine (Calcium channel blocker)',
        'Enalapril (ACE inhibitor)', 'Ramipril (ACE inhibitor)',
        'Losartan (ARB)', 'Telmisartan (ARB)',
        'Hydrochlorothiazide (Thiazide diuretic)', 'Furosemide (Loop diuretic)',
        'Atenolol (Beta-blocker)', 'Metoprolol (Beta-blocker)',
    ],
    'Obesity': [
        'Orlistat (Lipase inhibitor)', 'Liraglutide 3mg (GLP-1 agonist)',
        'Semaglutide (GLP-1 agonist)', 'Phentermine (Appetite suppressant)',
        'Topiramate (Anticonvulsant / weight loss)', 'Naltrexone/Bupropion (Combination)',
        'Metformin (Off-label, insulin sensitiser)', 'Atorvastatin (Statin — for comorbid lipids)',
        'Canagliflozin (SGLT-2 — for comorbid diabetes)',
        'Levothyroxine (If hypothyroid-related obesity)',
    ],
}

# ── Risk Scores ────────────────────────────────────────
RISK_MAP = {
    'Cancer': 3, 'Diabetes': 2, 'Hypertension': 2,
    'Obesity': 1, 'Arthritis': 1, 'Asthma': 1
}
TEST_RESULT_MAP = {'Normal': 0, 'Inconclusive': 1, 'Abnormal': 2}

# ── Age Group Bins ─────────────────────────────────────
AGE_BINS   = [0, 18, 35, 50, 65, 100]
AGE_LABELS = ['Child', 'Young Adult', 'Adult', 'Senior', 'Elder']
AGE_MIN, AGE_MAX = 13, 89

# ── Columns to Drop ───────────────────────────────────
COLUMNS_TO_DROP = ['Name', 'Room Number', 'Doctor', 'Hospital',
                   'Date of Admission', 'Discharge Date']
SCALE_COLUMNS   = ['Age', 'Length of Stay', 'Risk Score']
ONEHOT_COLUMNS  = ['Blood Type', 'Medical Condition', 'Insurance Provider',
                   'Admission Type', 'Medication', 'Age Group']

# ── Model Parameters ───────────────────────────────────
RANDOM_STATE = 42; TEST_SIZE = 0.30; VAL_SIZE = 0.50
BATCH_SIZE = 32; MAX_EPOCHS = 100; LEARNING_RATE = 0.001
EARLY_STOP_PATIENCE = 10; REDUCE_LR_PATIENCE = 5
REDUCE_LR_FACTOR = 0.5; MIN_LR = 1e-6; NUM_FEATURES = 20
NN_LAYERS = [128, 64, 32, 16]; DROPOUT_RATE = [0.3, 0.2, 0.1]
RF_N_ESTIMATORS = 100; RF_MAX_DEPTH = 8
GB_N_ESTIMATORS = 200; GB_LEARNING_RATE = 0.05; GB_MAX_DEPTH = 4

# ── App Settings ───────────────────────────────────────
APP_TITLE = "Hospital Management System"
APP_ICON  = "🏥"
APP_LAYOUT = "wide"
STAY_MIN = 1; STAY_MAX = 30; STAY_DEFAULT = 3

# ── Drug Interaction Database ──────────────────────────
# Known dangerous combinations — for checker page
DRUG_INTERACTIONS = {
    ('Warfarin', 'Aspirin'):              ('HIGH',   'Increased bleeding risk — avoid combination'),
    ('Warfarin', 'Ibuprofen'):            ('HIGH',   'Severe bleeding risk — contraindicated'),
    ('Metformin', 'Furosemide'):          ('MEDIUM', 'Risk of lactic acidosis — monitor closely'),
    ('Metformin', 'Alcohol'):             ('HIGH',   'Lactic acidosis risk — avoid alcohol'),
    ('Enalapril', 'Losartan'):            ('MEDIUM', 'Dual RAAS blockade — hypotension risk'),
    ('Enalapril', 'Potassium'):           ('MEDIUM', 'Hyperkalaemia risk — monitor potassium'),
    ('Atenolol', 'Verapamil'):            ('HIGH',   'Severe bradycardia / heart block risk'),
    ('Methotrexate', 'Ibuprofen'):        ('HIGH',   'Methotrexate toxicity — avoid NSAIDs'),
    ('Methotrexate', 'Aspirin'):          ('HIGH',   'Methotrexate toxicity — avoid NSAIDs'),
    ('Cisplatin', 'Furosemide'):          ('HIGH',   'Nephrotoxicity and ototoxicity increased'),
    ('Paclitaxel', 'Ketoconazole'):       ('MEDIUM', 'Increased paclitaxel levels — dose adjust'),
    ('Fluticasone', 'Ketoconazole'):      ('MEDIUM', 'Increased corticosteroid exposure'),
    ('Theophylline', 'Ciprofloxacin'):    ('HIGH',   'Theophylline toxicity — seizure risk'),
    ('Amlodipine', 'Simvastatin'):        ('MEDIUM', 'Increased statin levels — myopathy risk'),
    ('Tamoxifen', 'Paroxetine'):          ('HIGH',   'Reduced tamoxifen efficacy'),
    ('Insulin Glargine', 'Alcohol'):      ('HIGH',   'Severe hypoglycaemia risk'),
    ('Liraglutide', 'Insulin Aspart'):    ('MEDIUM', 'Enhanced hypoglycaemic effect — reduce dose'),
    ('Prednisolone', 'Ibuprofen'):        ('MEDIUM', 'Increased GI bleed risk'),
    ('Doxorubicin', 'Trastuzumab'):       ('HIGH',   'Cardiotoxicity risk — cardiac monitoring needed'),
    ('Furosemide', 'Gentamicin'):         ('HIGH',   'Ototoxicity risk — avoid combination'),
}

# ── Symptoms → Likely Conditions map ──────────────────
SYMPTOM_CONDITIONS = {
    'Joint pain':        {'Arthritis': 0.85, 'Obesity': 0.30},
    'Morning stiffness': {'Arthritis': 0.90, 'Hypertension': 0.10},
    'Swollen joints':    {'Arthritis': 0.80, 'Obesity': 0.20},
    'Shortness of breath': {'Asthma': 0.85, 'Cancer': 0.40, 'Obesity': 0.50},
    'Wheezing':          {'Asthma': 0.95, 'Cancer': 0.20},
    'Chest tightness':   {'Asthma': 0.80, 'Hypertension': 0.60, 'Cancer': 0.30},
    'Unexplained weight loss': {'Cancer': 0.90, 'Diabetes': 0.40},
    'Persistent fatigue': {'Cancer': 0.75, 'Diabetes': 0.70, 'Arthritis': 0.50},
    'Lump or swelling':  {'Cancer': 0.88},
    'Excessive thirst':  {'Diabetes': 0.92, 'Obesity': 0.40},
    'Frequent urination': {'Diabetes': 0.90, 'Hypertension': 0.20},
    'Blurred vision':    {'Diabetes': 0.80, 'Hypertension': 0.60},
    'Slow wound healing': {'Diabetes': 0.85},
    'Headache':          {'Hypertension': 0.80, 'Cancer': 0.30},
    'Dizziness':         {'Hypertension': 0.75, 'Diabetes': 0.40},
    'Nosebleeds':        {'Hypertension': 0.70},
    'Flushing':          {'Hypertension': 0.65, 'Obesity': 0.40},
    'Excess body weight': {'Obesity': 0.95},
    'Sleep apnoea':      {'Obesity': 0.85},
    'Joint pain from weight': {'Obesity': 0.80, 'Arthritis': 0.60},
}

# ── Lab Test Reference Ranges ─────────────────────────
LAB_REFERENCE = {
    'Haemoglobin (g/dL)':     {'min': 12.0, 'max': 17.5, 'unit': 'g/dL'},
    'WBC Count (×10³/μL)':    {'min': 4.0,  'max': 11.0, 'unit': '×10³/μL'},
    'Platelet Count (×10³/μL)':{'min': 150,  'max': 400,  'unit': '×10³/μL'},
    'Blood Glucose (mg/dL)':  {'min': 70,   'max': 140,  'unit': 'mg/dL'},
    'HbA1c (%)':              {'min': 4.0,  'max': 5.7,  'unit': '%'},
    'Creatinine (mg/dL)':     {'min': 0.6,  'max': 1.2,  'unit': 'mg/dL'},
    'Urea (mg/dL)':           {'min': 7,    'max': 20,   'unit': 'mg/dL'},
    'Sodium (mEq/L)':         {'min': 136,  'max': 145,  'unit': 'mEq/L'},
    'Potassium (mEq/L)':      {'min': 3.5,  'max': 5.0,  'unit': 'mEq/L'},
    'Total Cholesterol (mg/dL)': {'min': 0, 'max': 200,  'unit': 'mg/dL'},
    'LDL Cholesterol (mg/dL)': {'min': 0,  'max': 100,  'unit': 'mg/dL'},
    'HDL Cholesterol (mg/dL)': {'min': 40, 'max': 999,  'unit': 'mg/dL'},
    'Triglycerides (mg/dL)':  {'min': 0,   'max': 150,  'unit': 'mg/dL'},
    'ALT/SGPT (U/L)':         {'min': 7,   'max': 56,   'unit': 'U/L'},
    'AST/SGOT (U/L)':         {'min': 10,  'max': 40,   'unit': 'U/L'},
    'Bilirubin Total (mg/dL)': {'min': 0.1,'max': 1.2,  'unit': 'mg/dL'},
    'TSH (mIU/L)':            {'min': 0.4, 'max': 4.0,  'unit': 'mIU/L'},
    'CRP (mg/L)':             {'min': 0,   'max': 10,   'unit': 'mg/L'},
    'ESR (mm/hr)':            {'min': 0,   'max': 20,   'unit': 'mm/hr'},
    'Urine Protein':          {'min': 0,   'max': 0,    'unit': 'Negative'},
}

# ── Default ICU Beds ───────────────────────────────────
TOTAL_ICU_BEDS = 20

# ── Insurance Claim Statuses ───────────────────────────
CLAIM_STATUSES = ['Submitted', 'Under Review', 'Approved', 'Rejected', 'Pending Documents']

# ── Medicine Categories ────────────────────────────────
MEDICINE_CATEGORIES = [
    'Antibiotic', 'Analgesic', 'Antihypertensive', 'Antidiabetic',
    'Anticoagulant', 'Bronchodilator', 'Chemotherapy', 'Corticosteroid',
    'Diuretic', 'Cardiac', 'Insulin', 'NSAID', 'Other'
]