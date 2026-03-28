"""
app.py
------
Hospital Management & Medical Cost Prediction System
Complete system with:
  - Role-based login (Admin / Doctor / Receptionist / Lab Technician)
  - Admin Dashboard with KPIs
  - Patient Registration + ML Cost Prediction + PDF Billing
  - Patient Records with search
  - Lab Reports (upload + view + AI flag abnormal)
  - Drug Interaction Checker
  - Disease Risk Predictor from symptoms
  - ICU Bed Availability Tracker
  - Readmission Risk Score (ML)
  - Medicine Inventory with low-stock alerts
  - Insurance Claims Tracker
  - Data Analysis EDA
  - Model Report
"""

import os, csv, datetime, json, hashlib
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from tensorflow.keras.models import load_model
from tensorflow.keras import metrics as keras_metrics
from config import *

# ══════════════════════════════════════════════════════
# PATIENT CSV COLUMNS
# ══════════════════════════════════════════════════════

PATIENT_COLUMNS = [
    'Patient ID','Registration Date','Registration Time',
    'Patient Name','Patient Age','Patient Gender','Patient Phone','Patient Address',
    'Attender Name','Attender Relationship','Attender Phone','Attender Address',
    'Blood Type','Insurance Provider','Medical Condition','Test Results',
    'Admission Type','Medication','Medication (Dataset Encoded)',
    'Planned Stay (days)','Room Type',
    'Predicted Cost (INR)','Lower Estimate (INR)','Upper Estimate (INR)',
    'Base Hospitalization','Medical Condition Cost','Length of Stay Cost',
    'Medication Cost','Other Charges'
]

LAB_COLUMNS = [
    'Report ID','Patient ID','Patient Name','Test Date','Test Name',
    'Uploaded By','File Path','Notes','Flagged'
]

INSURANCE_COLUMNS = [
    'Claim ID','Patient ID','Patient Name','Insurance Provider',
    'Claim Amount','Status','Submitted Date','Last Updated','Notes'
]

INVENTORY_COLUMNS = [
    'Medicine ID','Medicine Name','Category','Stock Qty',
    'Unit','Reorder Level','Expiry Date','Last Updated'
]

# ══════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════

st.set_page_config(page_title=APP_TITLE, page_icon=APP_ICON, layout=APP_LAYOUT)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;}

section[data-testid="stSidebar"]{background:linear-gradient(160deg,#0f2027,#203a43,#2c5364);}
section[data-testid="stSidebar"] h1{font-family:'DM Serif Display',serif!important;font-size:1.4rem!important;color:#fff!important;}
section[data-testid="stSidebar"] .stRadio>label p{font-size:0.72rem!important;font-weight:600!important;color:#94a3b8!important;text-transform:uppercase;letter-spacing:1.5px;}
section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label p{font-size:0.98rem!important;font-weight:500!important;color:#e2e8f0!important;}
section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label{padding:8px 6px!important;border-radius:6px;margin-bottom:2px!important;}
section[data-testid="stSidebar"] p,section[data-testid="stSidebar"] span{color:#cbd5e1!important;}
section[data-testid="stSidebar"] hr{border-color:rgba(255,255,255,0.15)!important;}

h1{font-family:'DM Serif Display',serif!important;font-size:2rem!important;color:#0f2027!important;border-bottom:3px solid #2c5364;padding-bottom:8px;margin-bottom:18px;}
h2{font-size:1.25rem!important;color:#1e3a4a!important;}
h3{font-size:1.0rem!important;color:#2c5364!important;}

.section-card{background:#f8fafc;border:1px solid #e2e8f0;border-left:4px solid #2c5364;border-radius:8px;padding:18px 22px;margin-bottom:18px;}
.section-title{font-family:'DM Serif Display',serif;font-size:1.05rem;color:#1e3a4a;font-weight:700;margin-bottom:14px;}

.kpi-card{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:18px 20px;text-align:center;box-shadow:0 2px 8px rgba(0,0,0,0.06);}
.kpi-value{font-size:1.8rem;font-weight:700;color:#0f2027;font-family:'DM Serif Display',serif;}
.kpi-label{font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-top:4px;}
.kpi-icon{font-size:1.4rem;margin-bottom:6px;}

.role-badge{display:inline-block;padding:3px 12px;border-radius:20px;font-size:0.75rem;font-weight:600;letter-spacing:0.5px;}
.role-Admin{background:#dbeafe;color:#1e40af;}
.role-Doctor{background:#d1fae5;color:#065f46;}
.role-Receptionist{background:#fef3c7;color:#92400e;}
.role-Lab{background:#ede9fe;color:#4c1d95;}

.alert-high{background:#fef2f2;border-left:4px solid #ef4444;padding:10px 14px;border-radius:6px;margin:6px 0;font-size:0.87rem;color:#7f1d1d;}
.alert-medium{background:#fffbeb;border-left:4px solid #f59e0b;padding:10px 14px;border-radius:6px;margin:6px 0;font-size:0.87rem;color:#78350f;}
.alert-low{background:#f0fdf4;border-left:4px solid #22c55e;padding:10px 14px;border-radius:6px;margin:6px 0;font-size:0.87rem;color:#14532d;}
.alert-none{background:#f8fafc;border-left:4px solid #94a3b8;padding:10px 14px;border-radius:6px;margin:6px 0;font-size:0.87rem;color:#475569;}

.bed-avail{background:#d1fae5;color:#065f46;border-radius:6px;padding:8px 12px;text-align:center;font-weight:700;font-size:0.85rem;}
.bed-occ{background:#fee2e2;color:#7f1d1d;border-radius:6px;padding:8px 12px;text-align:center;font-weight:700;font-size:0.85rem;}
.bed-res{background:#fef3c7;color:#78350f;border-radius:6px;padding:8px 12px;text-align:center;font-weight:700;font-size:0.85rem;}

.med-info-box{background:#f0f9ff;border:1px solid #bae6fd;border-left:4px solid #0284c7;border-radius:8px;padding:12px 16px;margin-top:6px;}
.pid-badge{display:inline-block;background:linear-gradient(135deg,#203a43,#2c5364);color:white;font-size:1.35rem;font-weight:700;font-family:'DM Serif Display',serif;padding:8px 24px;border-radius:50px;letter-spacing:3px;margin:6px 0 16px 0;box-shadow:0 4px 12px rgba(44,83,100,.35);}
.preview-box{background:#fffbeb;border:1px solid #fde68a;border-left:4px solid #f59e0b;border-radius:8px;padding:14px 18px;margin-bottom:16px;}

.stButton>button{background:linear-gradient(135deg,#203a43,#2c5364)!important;color:white!important;border:none!important;padding:12px 28px!important;border-radius:8px!important;font-size:1rem!important;font-weight:600!important;}
[data-testid="stMetricLabel"] p{font-size:0.80rem!important;color:#64748b!important;text-transform:uppercase;letter-spacing:0.8px;}
[data-testid="stMetricValue"]{font-size:1.55rem!important;font-weight:700!important;color:#0f2027!important;}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
# MODEL LOADING
# ══════════════════════════════════════════════════════

@st.cache_resource
def load_model_components():
    required = [MODEL_PATH, FEATURES_PATH, SCALER_PATH]
    missing  = [f for f in required if not os.path.exists(f)]
    if missing:
        st.error(f"Missing model files: {missing}")
        st.stop()
    keras_metrics.MeanSquaredError(name='mse')
    mdl   = load_model(MODEL_PATH, compile=False)
    mdl.compile(optimizer='adam', loss='mse')
    feats = joblib.load(FEATURES_PATH)
    scl   = joblib.load(SCALER_PATH)
    return mdl, feats, scl

model, features, scaler = load_model_components()

# ══════════════════════════════════════════════════════
# CSV HELPERS
# ══════════════════════════════════════════════════════

def init_all_csv():
    os.makedirs(LAB_REPORTS_DIR, exist_ok=True)
    files = {
        PATIENTS_CSV:   PATIENT_COLUMNS,
        LAB_REPORTS_CSV: LAB_COLUMNS,
        INSURANCE_CSV:  INSURANCE_COLUMNS,
        INVENTORY_CSV:  INVENTORY_COLUMNS,
    }
    for path, cols in files.items():
        if not os.path.exists(path):
            with open(path,'w',newline='',encoding='utf-8') as f:
                csv.DictWriter(f, fieldnames=cols).writeheader()
    if not os.path.exists(ICU_CSV):
        with open(ICU_CSV,'w',newline='',encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=['Bed ID','Status','Patient ID','Since'])
            w.writeheader()
            for i in range(1, TOTAL_ICU_BEDS+1):
                w.writerow({'Bed ID': f'ICU-{i:02d}','Status':'Available','Patient ID':'','Since':''})

def get_next_id(csv_path, id_col, prefix):
    try:
        df = pd.read_csv(csv_path)
        if df.empty: return f'{prefix}001'
        last = df[id_col].iloc[-1]
        num  = int(last[len(prefix):]) + 1
        return f'{prefix}{num:03d}'
    except Exception:
        return f'{prefix}001'

def append_csv(csv_path, cols, record):
    with open(csv_path,'a',newline='',encoding='utf-8') as f:
        csv.DictWriter(f, fieldnames=cols).writerow(record)

def load_csv(csv_path):
    try: return pd.read_csv(csv_path)
    except Exception: return pd.DataFrame()

# ══════════════════════════════════════════════════════
# PREDICTION HELPERS
# ══════════════════════════════════════════════════════

def get_age_group(age):
    if age<=18: return 'Child'
    elif age<=35: return 'Young Adult'
    elif age<=50: return 'Adult'
    elif age<=65: return 'Senior'
    else: return 'Elder'

def closest_dataset_med(condition):
    return {'Arthritis':'Ibuprofen','Asthma':'Ibuprofen','Cancer':'Paracetamol',
            'Diabetes':'Aspirin','Hypertension':'Aspirin','Obesity':'Paracetamol'}.get(condition,'Paracetamol')

def build_input_df(age,gender,blood_type,insurance,condition,test_result,admission,enc_med,stay):
    age_sc,stay_sc,risk_sc = scaler.transform([[age,stay,RISK_MAP[condition]]])[0]
    ag = get_age_group(age)
    inp = {
        'Age':[age_sc],'Gender':[1 if gender=='Male' else 0],
        'Length of Stay':[stay_sc],'Risk Score':[risk_sc],
        'Test Results':[TEST_RESULT_MAP[test_result]],
        f'Blood Type_{blood_type}':[1],
        f'Medical Condition_{condition}':[1],
        f'Insurance Provider_{insurance}':[1],
        f'Admission Type_{admission}':[1],
        f'Medication_{enc_med}':[1],
        f'Age Group_{ag}':[1],
    }
    df = pd.DataFrame(0,index=[0],columns=features)
    for c,v in inp.items():
        if c in features: df[c]=v
    return df

def compute_bd(pred,condition,stay):
    rs=RISK_MAP[condition]; sw=min(stay/30,1.0)
    base=round(pred*0.40,2); cond=round(pred*(0.10+0.07*rs),2)
    stay_amt=round(pred*(0.10+0.15*sw),2); med=round(pred*0.10,2)
    oth=round(max(pred-base-cond-stay_amt-med,0),2)
    return {'base':base,'condition':cond,'stay':stay_amt,'medication':med,'other':oth}

def quick_predict(age,gender,blood,ins,condition,test,admission,stay):
    try:
        enc=closest_dataset_med(condition)
        df=build_input_df(age,gender,blood,ins,condition,test,admission,enc,stay)
        pred=float(max(model.predict(df,verbose=0)[0][0],0))
        MAE=12318; low=max(pred-MAE,0); high=pred+MAE
        bd=compute_bd(pred,condition,stay)
        return pred,low,high,bd
    except: return None,None,None,None

def parse_medication(full):
    if '(' in full and full.endswith(')'):
        d=full[:full.rfind('(')].strip(); c=full[full.rfind('(')+1:-1].strip()
        return d,c
    return full,''

# ══════════════════════════════════════════════════════
# LOGIN SYSTEM
# ══════════════════════════════════════════════════════

def login_page():
    st.markdown("""
    <div style="max-width:420px;margin:60px auto 0;">
      <div style="text-align:center;margin-bottom:28px;">
        <div style="font-size:3rem;">🏥</div>
        <div style="font-family:'DM Serif Display',serif;font-size:1.8rem;color:#0f2027;font-weight:700;">
          Hospital Management System
        </div>
        <div style="font-size:0.82rem;color:#64748b;margin-top:6px;">
          Medical Cost AI — Staff Portal
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    col = st.columns([1,2,1])[1]
    with col:
        with st.container():
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">🔐 Staff Login</div>', unsafe_allow_html=True)
            username = st.text_input("Username", placeholder="e.g. doctor1")
            password = st.text_input("Password", type="password", placeholder="Enter password")
            login_btn = st.button("Login →", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

            if login_btn:
                if username in USERS and USERS[username]['password'] == password:
                    st.session_state.logged_in   = True
                    st.session_state.username    = username
                    st.session_state.role        = USERS[username]['role']
                    st.session_state.staff_name  = USERS[username]['name']
                    st.rerun()
                else:
                    st.error("❌ Invalid username or password.")

            st.markdown("---")
            st.markdown("""
            <div style="font-size:0.78rem;color:#64748b;">
            <b>Demo credentials:</b><br>
            Admin: <code>admin</code> / <code>admin123</code><br>
            Doctor: <code>doctor1</code> / <code>doctor123</code><br>
            Receptionist: <code>reception1</code> / <code>recep123</code><br>
            Lab Tech: <code>labtech1</code> / <code>lab123</code>
            </div>
            """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
# BILLING RENDERER
# ══════════════════════════════════════════════════════

def render_billing(pname,pid,rdate,rtime,age,gender,blood,ins,condition,
                   admission,med_display,stay,room,pred,low,high,bd):
    MAE=12318; sub=sum(bd.values()); net=round(sub,2)
    dn,dc=parse_medication(med_display)
    html=f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@400;600&display=swap" rel="stylesheet">
<style>
*{{box-sizing:border-box;margin:0;padding:0;}}
body{{font-family:'DM Sans',sans-serif;background:#f1f5f9;padding:14px;}}
.print-bar{{display:flex;justify-content:flex-end;margin-bottom:10px;}}
.btn-print{{background:linear-gradient(135deg,#0f2027,#2c5364);color:#fff;border:none;padding:9px 22px;border-radius:7px;font-size:0.88rem;font-weight:600;cursor:pointer;}}
.page{{background:#fff;width:210mm;min-height:297mm;margin:0 auto;border-radius:4px;box-shadow:0 4px 24px rgba(0,0,0,.12);overflow:hidden;display:flex;flex-direction:column;}}
.hdr{{background:linear-gradient(135deg,#0f2027,#2c5364);padding:22px 30px;display:flex;justify-content:space-between;align-items:flex-start;}}
.brand{{font-family:'DM Serif Display',serif;font-size:1.5rem;color:#fff;margin-bottom:2px;}}
.brand-sub{{font-size:0.68rem;color:#94a3b8;text-transform:uppercase;letter-spacing:2px;}}
.brand-addr{{font-size:0.71rem;color:#94a3b8;margin-top:7px;line-height:1.6;}}
.title-blk{{text-align:right;}}
.bill-title{{font-family:'DM Serif Display',serif;font-size:2.2rem;color:#fff;letter-spacing:5px;}}
.bill-no{{font-size:0.80rem;color:#7dd3fc;margin-top:4px;letter-spacing:1px;}}
.meta{{display:flex;justify-content:space-between;flex-wrap:wrap;background:#f0f4f8;border-bottom:2px solid #dde3ea;}}
.mcell{{padding:14px 22px;border-right:1px solid #dde3ea;flex:1;min-width:140px;}}
.mcell:last-child{{border-right:none;}}
.mlbl{{font-size:0.61rem;color:#64748b;text-transform:uppercase;letter-spacing:1.3px;margin-bottom:4px;font-weight:600;}}
.mval{{font-size:0.86rem;color:#1e3a4a;font-weight:500;line-height:1.4;}}
.mpid{{font-family:'DM Serif Display',serif;font-size:1.4rem;font-weight:800;color:#0f2027;letter-spacing:3px;}}
.body{{padding:24px 30px;flex:1;}}
table{{width:100%;border-collapse:collapse;margin-bottom:20px;}}
thead tr{{background:#1e3a4a;}}
thead th{{padding:10px 12px;font-size:0.68rem;text-transform:uppercase;letter-spacing:1px;font-weight:600;color:#fff;text-align:left;}}
thead th:last-child{{text-align:right;}}
tbody tr{{border-bottom:1px solid #eef2f7;}}
tbody tr:nth-child(even){{background:#f8fafc;}}
tbody td{{padding:11px 12px;font-size:0.85rem;color:#334155;vertical-align:top;}}
tbody td:last-child{{text-align:right;font-weight:600;color:#0f2027;white-space:nowrap;}}
.desc{{display:block;font-size:0.72rem;color:#64748b;margin-top:2px;}}
.totbox{{display:flex;justify-content:flex-end;margin-bottom:6px;}}
.totinner{{width:320px;border:1px solid #e2e8f0;border-radius:8px;overflow:hidden;}}
.trow{{display:flex;justify-content:space-between;align-items:center;padding:9px 14px;font-size:0.86rem;color:#475569;border-bottom:1px solid #f1f5f9;background:#fff;}}
.trow span:last-child{{font-weight:600;}}
.ttot{{display:flex;justify-content:space-between;align-items:center;padding:13px 15px;background:linear-gradient(135deg,#0f2027,#2c5364);}}
.ttot span{{color:#fff;font-size:1.05rem;font-weight:700;}}
.trange{{padding:9px 14px;font-size:0.71rem;color:#64748b;line-height:1.5;background:#f8fafc;border-top:1px solid #e2e8f0;}}
.sig{{display:flex;justify-content:space-between;margin-top:30px;padding-top:14px;border-top:1px dashed #cbd5e1;}}
.sigbox{{text-align:center;width:150px;}}
.sigline{{border-bottom:1px solid #334155;margin-bottom:5px;height:32px;}}
.siglbl{{font-size:0.69rem;color:#64748b;text-transform:uppercase;letter-spacing:0.9px;}}
.ftr{{background:#1e3a4a;padding:12px 30px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-top:auto;}}
.fnote{{font-size:0.70rem;color:#94a3b8;line-height:1.6;}}
.fstamp{{background:rgba(255,255,255,.12);color:#e2e8f0;padding:5px 14px;border-radius:4px;font-size:0.66rem;font-weight:600;letter-spacing:1.8px;text-transform:uppercase;border:1px solid rgba(255,255,255,.2);}}
@media print{{@page{{size:A4 portrait;margin:0;}}body{{background:#fff!important;padding:0!important;-webkit-print-color-adjust:exact!important;print-color-adjust:exact!important;}}.print-bar{{display:none!important;}}.page{{width:210mm!important;min-height:297mm!important;margin:0!important;border-radius:0!important;box-shadow:none!important;}}.hdr,.ftr,.ttot,thead tr{{-webkit-print-color-adjust:exact!important;print-color-adjust:exact!important;}}}}
</style></head><body>
<div class="print-bar"><button class="btn-print" onclick="window.print()">&#128438;&nbsp; Download / Print PDF</button></div>
<div class="page">
<div class="hdr">
  <div><div class="brand">Medical Cost AI</div><div class="brand-sub">Patient Billing System</div>
  <div class="brand-addr">AI-Powered Hospital Management Platform<br>support@medcostai.in &nbsp;|&nbsp; +91 44 2222 3333</div></div>
  <div class="title-blk"><div class="bill-title">BILLING</div>
  <div class="bill-no">Patient No: #{pid}</div><div class="bill-no">Date: {rdate} &nbsp; {rtime}</div></div>
</div>
<div class="meta">
  <div class="mcell"><div class="mlbl">Billed To</div><div class="mval" style="font-weight:700;font-size:.93rem;">{pname}</div><div class="mval">Age {age} &middot; {gender}</div><div class="mval">Blood: {blood}</div></div>
  <div class="mcell"><div class="mlbl">Admission</div><div class="mval">{admission} Admission</div><div class="mval">Room: {room}</div><div class="mval">Stay: {stay} day(s)</div></div>
  <div class="mcell"><div class="mlbl">Insurance</div><div class="mval" style="font-weight:700;">{ins}</div><div class="mlbl" style="margin-top:9px;">Diagnosis</div><div class="mval" style="font-weight:700;">{condition}</div></div>
  <div class="mcell"><div class="mlbl">Patient ID</div><div class="mpid">{pid}</div><div class="mlbl" style="margin-top:9px;">Medication</div><div class="mval">{dn}</div></div>
</div>
<div class="body">
<table><thead><tr><th style="width:32px;">#</th><th>Description</th><th style="width:46px;text-align:center;">Qty</th><th style="width:120px;">Amount (&#8377;)</th></tr></thead>
<tbody>
<tr><td>1</td><td>Base Hospitalization<span class="desc">Room ({room}), nursing, facility &amp; overhead</span></td><td style="text-align:center;">1</td><td>&#8377;{bd['base']:,.2f}</td></tr>
<tr><td>2</td><td>Medical Condition &mdash; {condition}<span class="desc">Risk {RISK_MAP[condition]}/3 &middot; Diagnostic &amp; treatment</span></td><td style="text-align:center;">1</td><td>&#8377;{bd['condition']:,.2f}</td></tr>
<tr><td>3</td><td>Length of Stay<span class="desc">{stay} day(s) &middot; {admission} admission</span></td><td style="text-align:center;">{stay}</td><td>&#8377;{bd['stay']:,.2f}</td></tr>
<tr><td>4</td><td>Medication &mdash; {dn}<span class="desc">{dc} &middot; Drugs &amp; administration</span></td><td style="text-align:center;">1</td><td>&#8377;{bd['medication']:,.2f}</td></tr>
<tr><td>5</td><td>Ancillary &amp; Other Charges<span class="desc">Lab, imaging, consumables, misc.</span></td><td style="text-align:center;">1</td><td>&#8377;{bd['other']:,.2f}</td></tr>
</tbody></table>
<div class="totbox"><div class="totinner">
<div class="trow"><span>Subtotal</span><span>&#8377;{sub:,.2f}</span></div>
<div class="trow"><span>Insurance Adjustment</span><span style="color:#16a34a;">&#8722; &#8377;0.00</span></div>
<div class="ttot"><span>TOTAL PAYABLE</span><span>&#8377;{net:,.2f}</span></div>
<div class="trange">Range: &#8377;{low:,.0f} &ndash; &#8377;{high:,.0f} &nbsp;(&#177;&#8377;{MAE:,} MAE)</div>
</div></div>
<div class="sig">
<div class="sigbox"><div class="sigline"></div><div class="siglbl">Patient / Attender</div></div>
<div class="sigbox"><div class="sigline"></div><div class="siglbl">Authorised Signatory</div></div>
<div class="sigbox"><div class="sigline"></div><div class="siglbl">Accounts Dept.</div></div>
</div></div>
<div class="ftr"><div class="fnote">&#9877; AI cost estimate. Final billing may vary.<br>support@medcostai.in &nbsp;|&nbsp; Medical Cost AI Platform</div>
<div class="fstamp">AI Cost Estimate</div></div>
</div></body></html>"""
    components.html(html, height=1080, scrolling=True)

# ══════════════════════════════════════════════════════
# INIT
# ══════════════════════════════════════════════════════

init_all_csv()

if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    login_page()
    st.stop()

# ══════════════════════════════════════════════════════
# SIDEBAR (post-login)
# ══════════════════════════════════════════════════════

role  = st.session_state.role
pages = ROLE_PAGES[role]

role_color = {'Admin':'#dbeafe','Doctor':'#d1fae5','Receptionist':'#fef3c7','Lab Technician':'#ede9fe'}.get(role,'#f1f5f9')
role_text  = {'Admin':'#1e40af','Doctor':'#065f46','Receptionist':'#92400e','Lab Technician':'#4c1d95'}.get(role,'#334155')

st.sidebar.title("🏥 MedCost AI")
st.sidebar.markdown(
    f'<div style="background:{role_color};color:{role_text};padding:6px 12px;border-radius:8px;'
    f'font-size:0.80rem;font-weight:600;margin-bottom:8px;">'
    f'👤 {st.session_state.staff_name}<br>'
    f'<span style="font-size:0.70rem;opacity:0.8;">{role}</span></div>',
    unsafe_allow_html=True
)
st.sidebar.markdown("---")
page = st.sidebar.radio("NAVIGATION", pages)
st.sidebar.markdown("---")
if st.sidebar.button("🚪 Logout"):
    for k in ['logged_in','username','role','staff_name']:
        st.session_state.pop(k, None)
    st.rerun()
st.sidebar.markdown(
    '<p style="font-size:0.70rem;color:#64748b;text-align:center;">Hospital Management System<br>&#169; 2025 Medical Cost AI</p>',
    unsafe_allow_html=True
)

# ══════════════════════════════════════════════════════
# PAGE: ADMIN DASHBOARD
# ══════════════════════════════════════════════════════

if page == '🏠 Dashboard':
    st.title("🏠 Admin Dashboard")

    patients_df  = load_csv(PATIENTS_CSV)
    inventory_df = load_csv(INVENTORY_CSV)
    insurance_df = load_csv(INSURANCE_CSV)
    icu_df       = load_csv(ICU_CSV)
    lab_df       = load_csv(LAB_REPORTS_CSV)

    total_patients = len(patients_df) if not patients_df.empty else 0
    total_revenue  = patients_df['Predicted Cost (INR)'].sum() if not patients_df.empty and 'Predicted Cost (INR)' in patients_df.columns else 0
    low_stock      = len(inventory_df[inventory_df['Stock Qty'].astype(float) <= inventory_df['Reorder Level'].astype(float)]) if not inventory_df.empty and 'Stock Qty' in inventory_df.columns else 0
    avail_beds     = len(icu_df[icu_df['Status']=='Available']) if not icu_df.empty else TOTAL_ICU_BEDS
    pending_claims = len(insurance_df[insurance_df['Status'].isin(['Submitted','Under Review'])]) if not insurance_df.empty and 'Status' in insurance_df.columns else 0
    lab_reports    = len(lab_df) if not lab_df.empty else 0

    k1,k2,k3,k4,k5,k6 = st.columns(6)
    with k1:
        st.markdown(f'<div class="kpi-card"><div class="kpi-icon">👥</div><div class="kpi-value">{total_patients}</div><div class="kpi-label">Total Patients</div></div>', unsafe_allow_html=True)
    with k2:
        st.markdown(f'<div class="kpi-card"><div class="kpi-icon">💰</div><div class="kpi-value">₹{total_revenue:,.0f}</div><div class="kpi-label">Est. Revenue</div></div>', unsafe_allow_html=True)
    with k3:
        st.markdown(f'<div class="kpi-card"><div class="kpi-icon">🛏️</div><div class="kpi-value">{avail_beds}/{TOTAL_ICU_BEDS}</div><div class="kpi-label">ICU Beds Free</div></div>', unsafe_allow_html=True)
    with k4:
        st.markdown(f'<div class="kpi-card"><div class="kpi-icon">📦</div><div class="kpi-value" style="color:{"#dc2626" if low_stock>0 else "#16a34a"}">{low_stock}</div><div class="kpi-label">Low Stock Items</div></div>', unsafe_allow_html=True)
    with k5:
        st.markdown(f'<div class="kpi-card"><div class="kpi-icon">🏦</div><div class="kpi-value">{pending_claims}</div><div class="kpi-label">Pending Claims</div></div>', unsafe_allow_html=True)
    with k6:
        st.markdown(f'<div class="kpi-card"><div class="kpi-icon">🧪</div><div class="kpi-value">{lab_reports}</div><div class="kpi-label">Lab Reports</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    if not patients_df.empty and 'Medical Condition' in patients_df.columns:
        c1,c2 = st.columns(2)
        with c1:
            st.subheader("Patients by Condition")
            cc = patients_df['Medical Condition'].value_counts().reset_index()
            cc.columns=['Condition','Count']
            st.plotly_chart(px.bar(cc,x='Condition',y='Count',color='Condition',
                color_discrete_sequence=px.colors.qualitative.Pastel)
                .update_layout(showlegend=False,height=300), use_container_width=True)
        with c2:
            st.subheader("Revenue by Condition")
            rev = patients_df.groupby('Medical Condition')['Predicted Cost (INR)'].sum().reset_index()
            st.plotly_chart(px.pie(rev,values='Predicted Cost (INR)',names='Medical Condition',
                color_discrete_sequence=px.colors.qualitative.Safe)
                .update_layout(height=300), use_container_width=True)

        c3,c4 = st.columns(2)
        with c3:
            st.subheader("Admissions by Type")
            if 'Admission Type' in patients_df.columns:
                at = patients_df['Admission Type'].value_counts().reset_index()
                at.columns=['Type','Count']
                st.plotly_chart(px.bar(at,x='Type',y='Count',color='Type',
                    color_discrete_sequence=['#e74c3c','#f39c12','#2ecc71'])
                    .update_layout(showlegend=False,height=280), use_container_width=True)
        with c4:
            st.subheader("Insurance Distribution")
            if 'Insurance Provider' in patients_df.columns:
                ip = patients_df['Insurance Provider'].value_counts().reset_index()
                ip.columns=['Provider','Count']
                st.plotly_chart(px.pie(ip,values='Count',names='Provider',
                    color_discrete_sequence=px.colors.qualitative.Pastel)
                    .update_layout(height=280), use_container_width=True)
    else:
        st.info("No patient data yet. Register patients to see dashboard charts.")


# ══════════════════════════════════════════════════════
# PAGE: PREDICT & REGISTER
# ══════════════════════════════════════════════════════

elif page == '🔮 Predict & Register':
    st.title("🔮 Patient Registration & Cost Prediction")

    if 'selected_condition' not in st.session_state:
        st.session_state.selected_condition = MEDICAL_CONDITIONS[0]

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🩺 Step 1 — Select Primary Diagnosis</div>', unsafe_allow_html=True)
    pre_cond = st.selectbox("Primary Diagnosis", MEDICAL_CONDITIONS, key='pre_cond',
                             index=MEDICAL_CONDITIONS.index(st.session_state.selected_condition))
    st.session_state.selected_condition = pre_cond

    auto_stay = CONDITION_STAY_DAYS[pre_cond]
    auto_room = CONDITION_ROOM_TYPE[pre_cond]
    st.markdown(
        f'<div style="background:#f0fdf4;border:1px solid #bbf7d0;border-left:4px solid #16a34a;'
        f'border-radius:8px;padding:12px 16px;display:flex;gap:24px;flex-wrap:wrap;margin-top:8px;">'
        f'<div><div style="font-size:0.65rem;color:#166534;font-weight:600;text-transform:uppercase;letter-spacing:1px;">Auto Stay</div>'
        f'<div style="font-size:1rem;font-weight:700;color:#14532d;">{auto_stay} days</div></div>'
        f'<div><div style="font-size:0.65rem;color:#166534;font-weight:600;text-transform:uppercase;letter-spacing:1px;">Auto Room</div>'
        f'<div style="font-size:1rem;font-weight:700;color:#14532d;">{auto_room}</div></div>'
        f'<div><div style="font-size:0.65rem;color:#166534;font-weight:600;text-transform:uppercase;letter-spacing:1px;">Risk Level</div>'
        f'<div style="font-size:1rem;font-weight:700;color:#14532d;">{RISK_MAP[pre_cond]}/3</div></div>'
        f'</div>', unsafe_allow_html=True
    )
    st.markdown('</div>', unsafe_allow_html=True)

    available_meds = CONDITION_MEDICATIONS[pre_cond]

    # Live preview section
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">⚡ Step 2 — Live Cost Preview</div>', unsafe_allow_html=True)
    lc1,lc2,lc3,lc4 = st.columns(4)
    with lc1:
        prev_age    = st.slider("Age", AGE_MIN, AGE_MAX, 30, key='prev_age')
        prev_gender = st.radio("Gender", ["Male","Female"], horizontal=True, key='prev_gender')
    with lc2:
        prev_blood = st.selectbox("Blood Type",        BLOOD_TYPES,         key='prev_blood')
        prev_test  = st.selectbox("Test Results",      TEST_RESULTS,        key='prev_test')
    with lc3:
        prev_ins   = st.selectbox("Insurance Provider", INSURANCE_PROVIDERS, key='prev_ins')
        prev_adm   = st.selectbox("Admission Type",    ADMISSION_TYPES,     key='prev_adm')
    with lc4:
        prev_med   = st.selectbox(f"Medication", available_meds, key='prev_med')

    lp,ll,lh,lbd = quick_predict(prev_age,prev_gender,prev_blood,prev_ins,pre_cond,prev_test,prev_adm,auto_stay)
    if lp:
        st.markdown(
            f'<div class="preview-box">'
            f'<div style="font-size:0.75rem;font-weight:700;color:#92400e;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;">&#128200; Live Estimate</div>'
            f'<div style="font-size:1.55rem;font-weight:700;color:#78350f;">&#8377;{lp:,.2f}</div>'
            f'<div style="font-size:0.78rem;color:#92400e;">Range: &#8377;{ll:,.0f} – &#8377;{lh:,.0f}</div>'
            f'<div style="display:flex;flex-wrap:wrap;gap:12px;margin-top:8px;font-size:0.80rem;color:#78350f;">'
            f'<span>Base: &#8377;{lbd["base"]:,.0f}</span>'
            f'<span>Condition: &#8377;{lbd["condition"]:,.0f}</span>'
            f'<span>Stay({auto_stay}d): &#8377;{lbd["stay"]:,.0f}</span>'
            f'<span>Meds: &#8377;{lbd["medication"]:,.0f}</span>'
            f'<span>Other: &#8377;{lbd["other"]:,.0f}</span>'
            f'</div></div>', unsafe_allow_html=True
        )
    st.markdown('</div>', unsafe_allow_html=True)

    # Registration form
    with st.form("reg_form"):
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">👤 Step 3 — Patient Personal Details</div>', unsafe_allow_html=True)
        p1,p2 = st.columns(2)
        with p1:
            pname  = st.text_input("Full Name *",      placeholder="e.g. Ramesh Kumar")
            pphone = st.text_input("Contact Number *", placeholder="9876543210")
        with p2:
            paddr = st.text_area("Address *", placeholder="Door No, Street, City, PIN", height=90)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">👥 Step 4 — Attender Details</div>', unsafe_allow_html=True)
        a1,a2 = st.columns(2)
        with a1:
            aname = st.text_input("Attender Full Name *", placeholder="e.g. Priya Ramesh")
            arel  = st.selectbox("Relationship", ["Spouse","Parent","Child","Sibling","Friend","Other"])
            aphone= st.text_input("Attender Contact *",   placeholder="9876543211")
        with a2:
            aaddr = st.text_area("Attender Address *", placeholder="Address", height=100)
        st.markdown('</div>', unsafe_allow_html=True)

        st.info(f"✅ Auto-assigned: Stay = **{auto_stay} days** · Room = **{auto_room}** · Values from preview above will be used.")
        sub_btn = st.form_submit_button("💰 Register Patient & Generate Billing", type="primary")

    if sub_btn:
        errs = []
        if not pname.strip():  errs.append("Patient Name required.")
        if not pphone.strip(): errs.append("Patient Phone required.")
        if not paddr.strip():  errs.append("Patient Address required.")
        if not aname.strip():  errs.append("Attender Name required.")
        if not aphone.strip(): errs.append("Attender Phone required.")
        if not aaddr.strip():  errs.append("Attender Address required.")
        if errs:
            for e in errs: st.error(f"❌ {e}")
        else:
            with st.spinner("Registering…"):
                try:
                    enc = closest_dataset_med(pre_cond)
                    df_in = build_input_df(prev_age,prev_gender,prev_blood,prev_ins,
                                           pre_cond,prev_test,prev_adm,enc,auto_stay)
                    pred  = float(max(model.predict(df_in)[0][0],0))
                    MAE   = 12318; low=max(pred-MAE,0); high=pred+MAE
                    bd    = compute_bd(pred,pre_cond,auto_stay)
                    pid   = get_next_id(PATIENTS_CSV,'Patient ID','P')
                    now   = datetime.datetime.now()
                    rdate = now.strftime("%d %b %Y"); rtime = now.strftime("%I:%M %p")

                    append_csv(PATIENTS_CSV, PATIENT_COLUMNS, {
                        'Patient ID':pid,'Registration Date':rdate,'Registration Time':rtime,
                        'Patient Name':pname.strip(),'Patient Age':prev_age,'Patient Gender':prev_gender,
                        'Patient Phone':pphone.strip(),'Patient Address':paddr.strip(),
                        'Attender Name':aname.strip(),'Attender Relationship':arel,
                        'Attender Phone':aphone.strip(),'Attender Address':aaddr.strip(),
                        'Blood Type':prev_blood,'Insurance Provider':prev_ins,
                        'Medical Condition':pre_cond,'Test Results':prev_test,
                        'Admission Type':prev_adm,'Medication':prev_med,
                        'Medication (Dataset Encoded)':enc,'Planned Stay (days)':auto_stay,
                        'Room Type':auto_room,'Predicted Cost (INR)':round(pred,2),
                        'Lower Estimate (INR)':round(low,2),'Upper Estimate (INR)':round(high,2),
                        'Base Hospitalization':bd['base'],'Medical Condition Cost':bd['condition'],
                        'Length of Stay Cost':bd['stay'],'Medication Cost':bd['medication'],
                        'Other Charges':bd['other'],
                    })

                    st.success("✅ Patient registered successfully!")
                    ic,mc = st.columns(2)
                    with ic:
                        st.markdown("**Assigned Patient ID**")
                        st.markdown(f'<div class="pid-badge">{pid}</div>', unsafe_allow_html=True)
                    with mc:
                        st.metric("Total Billing",   f"₹{pred:,.2f}")
                        st.metric("Lower Estimate",  f"₹{low:,.0f}")
                        st.metric("Upper Estimate",  f"₹{high:,.0f}")

                    st.markdown("---")
                    st.subheader("🧾 Patient Billing")
                    render_billing(pname.strip(),pid,rdate,rtime,prev_age,prev_gender,
                                   prev_blood,prev_ins,pre_cond,prev_adm,prev_med,
                                   auto_stay,auto_room,pred,low,high,bd)
                    st.subheader("Cost Breakdown")
                    pie_df = pd.DataFrame({
                        "Component":["Base","Medical Condition","Stay","Medication","Other"],
                        "Amount":[bd['base'],bd['condition'],bd['stay'],bd['medication'],bd['other']]
                    })
                    st.plotly_chart(px.pie(pie_df,values="Amount",names="Component",
                        color_discrete_sequence=['#0f2027','#1a3a4a','#2c5364','#3d7a8a','#5ba4b0'])
                        .update_traces(textposition='inside',textinfo='percent+label')
                        .update_layout(height=360), use_container_width=True)
                except Exception as ex:
                    st.error(f"❌ {ex}")


# ══════════════════════════════════════════════════════
# PAGE: PATIENT RECORDS
# ══════════════════════════════════════════════════════

elif page == '🗂️ Patient Records':
    st.title("🗂️ Patient Records")

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🔍 Search by Patient ID</div>', unsafe_allow_html=True)
    s1,s2 = st.columns([4,1])
    with s1: lid = st.text_input("Patient ID", placeholder="e.g. P001", label_visibility="collapsed")
    with s2: do_search = st.button("Search", use_container_width=True)

    if do_search and lid.strip():
        df = load_csv(PATIENTS_CSV)
        row = df[df['Patient ID'].str.upper()==lid.upper().strip()] if not df.empty else pd.DataFrame()
        if row.empty:
            st.error(f"No patient found with ID {lid.upper()}")
        else:
            p = row.iloc[0]
            st.success(f"✅ Found — **{p['Patient Name']}** ({p['Patient ID']})")
            t1,t2,t3 = st.tabs(["👤 Personal","🩺 Medical","🧾 Billing"])
            with t1:
                c1,c2=st.columns(2)
                with c1:
                    st.write(f"**Name:** {p['Patient Name']}")
                    st.write(f"**Age:** {p['Patient Age']} | **Gender:** {p['Patient Gender']}")
                    st.write(f"**Blood Type:** {p['Blood Type']}")
                    st.write(f"**Phone:** {p['Patient Phone']}")
                    st.write(f"**Address:** {p['Patient Address']}")
                with c2:
                    st.write(f"**Attender:** {p['Attender Name']}")
                    st.write(f"**Relationship:** {p['Attender Relationship']}")
                    st.write(f"**Attender Phone:** {p['Attender Phone']}")
                    st.write(f"**Attender Address:** {p['Attender Address']}")
                st.caption(f"Registered: {p['Registration Date']} at {p['Registration Time']}")
            with t2:
                c3,c4=st.columns(2)
                with c3:
                    st.write(f"**Diagnosis:** {p['Medical Condition']}")
                    st.write(f"**Admission:** {p['Admission Type']}")
                    st.write(f"**Room:** {p['Room Type']}")
                    st.write(f"**Stay:** {p['Planned Stay (days)']} day(s)")
                with c4:
                    st.write(f"**Insurance:** {p['Insurance Provider']}")
                    st.write(f"**Test Results:** {p['Test Results']}")
                    st.write(f"**Medication:** {p['Medication']}")
            with t3:
                bd_r={'base':float(p['Base Hospitalization']),'condition':float(p['Medical Condition Cost']),
                      'stay':float(p['Length of Stay Cost']),'medication':float(p['Medication Cost']),'other':float(p['Other Charges'])}
                render_billing(p['Patient Name'],p['Patient ID'],p['Registration Date'],p['Registration Time'],
                    p['Patient Age'],p['Patient Gender'],p['Blood Type'],p['Insurance Provider'],
                    p['Medical Condition'],p['Admission Type'],str(p.get('Medication','')),
                    int(p['Planned Stay (days)']),p['Room Type'],
                    float(p['Predicted Cost (INR)']),float(p['Lower Estimate (INR)']),
                    float(p['Upper Estimate (INR)']),bd_r)
    st.markdown('</div>', unsafe_allow_html=True)

    st.subheader("📋 All Patients")
    all_df = load_csv(PATIENTS_CSV)
    if all_df.empty:
        st.info("No patients registered yet.")
    else:
        m1,m2,m3,m4=st.columns(4)
        m1.metric("Total",f"{len(all_df):,}")
        m2.metric("Avg Cost",f"₹{all_df['Predicted Cost (INR)'].mean():,.0f}")
        m3.metric("Highest",f"₹{all_df['Predicted Cost (INR)'].max():,.0f}")
        m4.metric("Lowest", f"₹{all_df['Predicted Cost (INR)'].min():,.0f}")
        f1,f2=st.columns(2)
        with f1: nf=st.text_input("🔎 Filter by Name")
        with f2: cf=st.selectbox("Filter by Condition",["All"]+MEDICAL_CONDITIONS)
        disp=all_df.copy()
        if nf.strip(): disp=disp[disp['Patient Name'].str.contains(nf.strip(),case=False,na=False)]
        if cf!="All":  disp=disp[disp['Medical Condition']==cf]
        show=['Patient ID','Registration Date','Patient Name','Patient Age','Patient Gender',
              'Patient Phone','Medical Condition','Medication','Planned Stay (days)',
              'Predicted Cost (INR)','Lower Estimate (INR)','Upper Estimate (INR)']
        show=[c for c in show if c in disp.columns]
        st.dataframe(disp[show].reset_index(drop=True),use_container_width=True)
        st.download_button("⬇️ Download CSV",all_df.to_csv(index=False).encode(),"patients.csv","text/csv")


# ══════════════════════════════════════════════════════
# PAGE: LAB REPORTS
# ══════════════════════════════════════════════════════

elif page == '🧪 Lab Reports':
    st.title("🧪 Lab Reports")

    tab_upload, tab_results, tab_view = st.tabs(["📤 Upload Report","📋 Enter Test Results","📁 View Reports"])

    with tab_upload:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Upload Lab Report (PDF / Image)</div>', unsafe_allow_html=True)
        u1,u2=st.columns(2)
        with u1:
            up_pid    = st.text_input("Patient ID *", placeholder="e.g. P001")
            up_pname  = st.text_input("Patient Name *")
            up_test   = st.text_input("Test Name *", placeholder="e.g. Complete Blood Count")
        with u2:
            up_date   = st.date_input("Test Date", datetime.date.today())
            up_notes  = st.text_area("Notes / Remarks", height=80)
            up_file   = st.file_uploader("Upload Report File", type=['pdf','png','jpg','jpeg'])

        if st.button("📤 Upload Report"):
            if not up_pid.strip() or not up_pname.strip() or not up_test.strip():
                st.error("❌ Patient ID, Name and Test Name are required.")
            elif up_file is None:
                st.error("❌ Please upload a file.")
            else:
                os.makedirs(LAB_REPORTS_DIR, exist_ok=True)
                rid      = get_next_id(LAB_REPORTS_CSV,'Report ID','R')
                ext      = up_file.name.split('.')[-1]
                fname    = f"{rid}_{up_pid}_{up_test.replace(' ','_')}.{ext}"
                fpath    = os.path.join(LAB_REPORTS_DIR, fname)
                with open(fpath,'wb') as f: f.write(up_file.read())
                append_csv(LAB_REPORTS_CSV, LAB_COLUMNS, {
                    'Report ID':rid,'Patient ID':up_pid.strip(),'Patient Name':up_pname.strip(),
                    'Test Date':str(up_date),'Test Name':up_test.strip(),
                    'Uploaded By':st.session_state.staff_name,
                    'File Path':fpath,'Notes':up_notes,'Flagged':'No'
                })
                st.success(f"✅ Report {rid} uploaded successfully!")
        st.markdown('</div>', unsafe_allow_html=True)

    with tab_results:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Enter Lab Test Values — AI flags abnormal results</div>', unsafe_allow_html=True)
        r1,r2=st.columns(2)
        with r1:
            res_pid   = st.text_input("Patient ID", placeholder="P001", key='res_pid')
            res_pname = st.text_input("Patient Name", key='res_pname')
        with r2:
            res_date  = st.date_input("Test Date", datetime.date.today(), key='res_date')

        st.markdown("**Enter values (leave blank to skip):**")
        results_data = {}
        tests = list(LAB_REFERENCE.keys())
        cols  = st.columns(3)
        for i, test in enumerate(tests):
            ref = LAB_REFERENCE[test]
            with cols[i % 3]:
                val = st.number_input(
                    f"{test}",
                    min_value=0.0, max_value=9999.0, value=0.0,
                    step=0.1, format="%.1f", key=f"lab_{i}"
                )
                results_data[test] = val

        if st.button("🔍 Analyse & Flag Results"):
            st.markdown("---")
            st.subheader("📊 Results Analysis")
            flagged = []
            normal  = []
            for test, val in results_data.items():
                if val == 0.0: continue
                ref = LAB_REFERENCE[test]
                if ref['min'] == 0 and ref['max'] == 0:
                    status = 'INFO'
                elif val < ref['min']:
                    status = 'LOW'; flagged.append((test, val, ref, 'LOW'))
                elif val > ref['max']:
                    status = 'HIGH'; flagged.append((test, val, ref, 'HIGH'))
                else:
                    status = 'NORMAL'; normal.append((test, val, ref))

            if flagged:
                st.error(f"⚠️ {len(flagged)} Abnormal value(s) detected — requires attention")
                for test, val, ref, status in flagged:
                    color = "#fee2e2" if status=='HIGH' else "#fef9c3"
                    border= "#ef4444" if status=='HIGH' else "#f59e0b"
                    icon  = "🔴" if status=='HIGH' else "🟡"
                    st.markdown(
                        f'<div style="background:{color};border-left:4px solid {border};padding:10px 14px;'
                        f'border-radius:6px;margin:4px 0;font-size:0.88rem;">'
                        f'{icon} <b>{test}</b>: {val} {ref["unit"]} &nbsp;'
                        f'[Normal: {ref["min"]}–{ref["max"]} {ref["unit"]}] — <b>{status}</b>'
                        f'</div>', unsafe_allow_html=True
                    )
            if normal:
                st.success(f"✅ {len(normal)} value(s) within normal range")
                for test, val, ref in normal:
                    st.markdown(
                        f'<div style="background:#f0fdf4;border-left:4px solid #22c55e;padding:8px 14px;'
                        f'border-radius:6px;margin:3px 0;font-size:0.86rem;">'
                        f'🟢 <b>{test}</b>: {val} {ref["unit"]} [Normal: {ref["min"]}–{ref["max"]}]'
                        f'</div>', unsafe_allow_html=True
                    )
        st.markdown('</div>', unsafe_allow_html=True)

    with tab_view:
        st.subheader("All Uploaded Reports")
        lab_df = load_csv(LAB_REPORTS_CSV)
        if lab_df.empty:
            st.info("No reports uploaded yet.")
        else:
            sf=st.text_input("Search by Patient ID or Name")
            if sf.strip():
                lab_df=lab_df[lab_df['Patient ID'].str.contains(sf,case=False,na=False)|
                              lab_df['Patient Name'].str.contains(sf,case=False,na=False)]
            st.dataframe(lab_df.drop(columns=['File Path'],errors='ignore').reset_index(drop=True),
                         use_container_width=True)


# ══════════════════════════════════════════════════════
# PAGE: DRUG INTERACTION CHECKER
# ══════════════════════════════════════════════════════

elif page == '💊 Drug Interaction':
    st.title("💊 Drug Interaction Checker")
    st.markdown("Select two or more drugs to check for known dangerous interactions.")

    all_drugs = sorted(set(
        [d for pair in DRUG_INTERACTIONS.keys() for d in pair] +
        [d for meds in CONDITION_MEDICATIONS.values() for m in meds for d in [m.split(' (')[0]]]
    ))

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Select Drugs to Check</div>', unsafe_allow_html=True)
    c1,c2 = st.columns(2)
    with c1:
        drug1 = st.selectbox("Drug 1", ["— Select —"] + all_drugs, key='d1')
        drug3 = st.selectbox("Drug 3 (optional)", ["— None —"] + all_drugs, key='d3')
    with c2:
        drug2 = st.selectbox("Drug 2", ["— Select —"] + all_drugs, key='d2')
        drug4 = st.selectbox("Drug 4 (optional)", ["— None —"] + all_drugs, key='d4')

    if st.button("🔍 Check Interactions"):
        selected = [d for d in [drug1,drug2,drug3,drug4] if d not in ["— Select —","— None —"]]
        if len(selected) < 2:
            st.warning("Please select at least 2 drugs.")
        else:
            st.markdown("---")
            st.subheader("Interaction Results")
            found_any = False
            checked   = set()
            for i in range(len(selected)):
                for j in range(i+1, len(selected)):
                    d_a, d_b = selected[i], selected[j]
                    pair1 = (d_a, d_b); pair2 = (d_b, d_a)
                    key   = pair1 if pair1 in DRUG_INTERACTIONS else (pair2 if pair2 in DRUG_INTERACTIONS else None)
                    if key and key not in checked:
                        checked.add(key)
                        severity, message = DRUG_INTERACTIONS[key]
                        found_any = True
                        if severity == 'HIGH':
                            st.markdown(f'<div class="alert-high">🔴 <b>HIGH RISK</b> — {d_a} + {d_b}<br>{message}</div>', unsafe_allow_html=True)
                        elif severity == 'MEDIUM':
                            st.markdown(f'<div class="alert-medium">🟡 <b>MODERATE</b> — {d_a} + {d_b}<br>{message}</div>', unsafe_allow_html=True)
            if not found_any:
                st.markdown(f'<div class="alert-none">🟢 <b>No known interactions found</b> between the selected drugs. Always confirm with a pharmacist.</div>', unsafe_allow_html=True)
            st.caption("⚠️ This checker uses a reference database. Always verify with a clinical pharmacist.")
    st.markdown('</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════
# PAGE: DISEASE RISK PREDICTOR
# ══════════════════════════════════════════════════════

elif page == '🧬 Disease Risk':
    st.title("🧬 Disease Risk Predictor")
    st.markdown("Select patient symptoms to predict the most likely medical condition.")

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Select All Symptoms Present</div>', unsafe_allow_html=True)

    all_symptoms = list(SYMPTOM_CONDITIONS.keys())
    cols = st.columns(3)
    selected_symptoms = []
    for i, sym in enumerate(all_symptoms):
        with cols[i % 3]:
            if st.checkbox(sym, key=f"sym_{i}"):
                selected_symptoms.append(sym)
    st.markdown('</div>', unsafe_allow_html=True)

    if st.button("🧬 Predict Disease Risk"):
        if not selected_symptoms:
            st.warning("Please select at least one symptom.")
        else:
            scores = {c: 0.0 for c in MEDICAL_CONDITIONS}
            for sym in selected_symptoms:
                for cond, prob in SYMPTOM_CONDITIONS[sym].items():
                    if cond in scores:
                        scores[cond] += prob

            total = sum(scores.values()) or 1
            pct   = {c: round((v/total)*100,1) for c,v in scores.items()}
            sorted_conds = sorted(pct.items(), key=lambda x: x[1], reverse=True)

            st.markdown("---")
            st.subheader("Predicted Risk Analysis")

            top_cond, top_pct = sorted_conds[0]
            risk_color = '#fee2e2' if top_pct > 60 else '#fef9c3' if top_pct > 35 else '#f0fdf4'
            risk_border= '#ef4444' if top_pct > 60 else '#f59e0b' if top_pct > 35 else '#22c55e'
            risk_icon  = '🔴' if top_pct > 60 else '🟡' if top_pct > 35 else '🟢'

            st.markdown(
                f'<div style="background:{risk_color};border:1px solid {risk_border};border-left:5px solid {risk_border};'
                f'border-radius:10px;padding:18px 22px;margin-bottom:16px;">'
                f'<div style="font-size:0.72rem;color:#475569;text-transform:uppercase;letter-spacing:1px;margin-bottom:4px;">Most Likely Diagnosis</div>'
                f'<div style="font-size:1.6rem;font-weight:700;color:#0f2027;">{risk_icon} {top_cond}</div>'
                f'<div style="font-size:0.88rem;color:#475569;margin-top:4px;">Risk Score: <b>{top_pct}%</b> based on {len(selected_symptoms)} symptom(s)</div>'
                f'</div>', unsafe_allow_html=True
            )

            chart_df = pd.DataFrame(sorted_conds, columns=['Condition','Risk %'])
            st.plotly_chart(
                px.bar(chart_df, x='Condition', y='Risk %', color='Risk %',
                       color_continuous_scale=['#22c55e','#f59e0b','#ef4444'],
                       title="Risk % by Condition")
                .update_layout(height=320, showlegend=False),
                use_container_width=True
            )

            st.markdown("**Selected symptoms:**")
            for s in selected_symptoms:
                st.markdown(f"• {s}")
    else:
        st.info("Select symptoms above and click Predict to get disease risk analysis.")


# ══════════════════════════════════════════════════════
# PAGE: ICU BED TRACKER
# ══════════════════════════════════════════════════════

elif page == '🏥 ICU Bed Tracker':
    st.title("🏥 ICU Bed Availability Tracker")

    icu_df = load_csv(ICU_CSV)
    if icu_df.empty:
        st.warning("ICU data not initialised. Restart the app.")
    else:
        avail = len(icu_df[icu_df['Status']=='Available'])
        occ   = len(icu_df[icu_df['Status']=='Occupied'])
        res   = len(icu_df[icu_df['Status']=='Reserved'])

        k1,k2,k3,k4 = st.columns(4)
        k1.metric("Total Beds",     TOTAL_ICU_BEDS)
        k2.metric("Available",      avail, delta=f"{avail} free")
        k3.metric("Occupied",       occ)
        k4.metric("Reserved",       res)

        occ_pct = round((occ/TOTAL_ICU_BEDS)*100)
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=occ_pct,
            title={'text': "ICU Occupancy %"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar':  {'color': "#e74c3c" if occ_pct>80 else "#f59e0b" if occ_pct>60 else "#22c55e"},
                'steps': [
                    {'range': [0,60],  'color': '#d1fae5'},
                    {'range': [60,80], 'color': '#fef3c7'},
                    {'range': [80,100],'color': '#fee2e2'},
                ]
            }
        ))
        fig_gauge.update_layout(height=280)
        st.plotly_chart(fig_gauge, use_container_width=True)

        st.subheader("Bed Status Map")
        cols_per_row = 5
        beds = icu_df.to_dict('records')
        for row_start in range(0, len(beds), cols_per_row):
            row_beds = beds[row_start:row_start+cols_per_row]
            cols = st.columns(len(row_beds))
            for col, bed in zip(cols, row_beds):
                with col:
                    status = bed['Status']
                    css    = 'bed-avail' if status=='Available' else 'bed-occ' if status=='Occupied' else 'bed-res'
                    icon   = '🟢' if status=='Available' else '🔴' if status=='Occupied' else '🟡'
                    pid_txt= f"<br><small>{bed['Patient ID']}</small>" if bed['Patient ID'] else ""
                    st.markdown(f'<div class="{css}">{icon} {bed["Bed ID"]}{pid_txt}<br><small>{status}</small></div>',
                                unsafe_allow_html=True)

        st.markdown("---")
        if role in ['Admin','Doctor','Receptionist']:
            st.subheader("Update Bed Status")
            u1,u2,u3,u4=st.columns(4)
            with u1: sel_bed=st.selectbox("Select Bed", icu_df['Bed ID'].tolist())
            with u2: new_status=st.selectbox("New Status",['Available','Occupied','Reserved'])
            with u3: bed_pid=st.text_input("Patient ID (if occupied)")
            with u4: st.markdown("<br>",unsafe_allow_html=True)
            if st.button("💾 Update Bed"):
                icu_df.loc[icu_df['Bed ID']==sel_bed,'Status']    = new_status
                icu_df.loc[icu_df['Bed ID']==sel_bed,'Patient ID'] = bed_pid
                icu_df.loc[icu_df['Bed ID']==sel_bed,'Since']     = datetime.datetime.now().strftime("%d %b %Y %H:%M")
                icu_df.to_csv(ICU_CSV, index=False)
                st.success(f"✅ Bed {sel_bed} updated to {new_status}")
                st.rerun()


# ══════════════════════════════════════════════════════
# PAGE: READMISSION RISK
# ══════════════════════════════════════════════════════

elif page == '📉 Readmission Risk':
    st.title("📉 Readmission Risk Score")
    st.markdown("AI-driven prediction of 30-day readmission risk based on patient profile.")

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Patient Profile for Risk Assessment</div>', unsafe_allow_html=True)
    r1,r2,r3=st.columns(3)
    with r1:
        r_age       = st.slider("Age", AGE_MIN, AGE_MAX, 55)
        r_condition = st.selectbox("Medical Condition", MEDICAL_CONDITIONS)
        r_admission = st.selectbox("Admission Type", ADMISSION_TYPES)
    with r2:
        r_stay      = st.slider("Length of Stay (days)", 1, 30, 7)
        r_test      = st.selectbox("Test Results", TEST_RESULTS)
        r_comorbid  = st.multiselect("Comorbidities", ["Hypertension","Diabetes","Heart Disease","Kidney Disease","COPD","Stroke"])
    with r3:
        r_prev_admit= st.number_input("Previous Admissions (last 12 months)", 0, 10, 0)
        r_insurance = st.selectbox("Insurance Provider", INSURANCE_PROVIDERS)
        r_discharge = st.selectbox("Discharge Condition", ["Stable","Improved","Unchanged","Deteriorated"])

    if st.button("📊 Calculate Readmission Risk"):
        # Rule-based risk score (clinical heuristics)
        score = 0.0
        # Age factor
        if r_age >= 75:    score += 25
        elif r_age >= 65:  score += 18
        elif r_age >= 55:  score += 10
        # Condition severity
        score += RISK_MAP.get(r_condition, 1) * 8
        # Admission type
        if r_admission == 'Emergency': score += 20
        elif r_admission == 'Urgent':  score += 12
        # Stay length
        if r_stay > 14:   score += 15
        elif r_stay > 7:  score += 8
        # Test results
        if r_test == 'Abnormal':    score += 15
        elif r_test == 'Inconclusive': score += 7
        # Comorbidities
        score += len(r_comorbid) * 6
        # Previous admissions
        score += r_prev_admit * 10
        # Discharge condition
        if r_discharge == 'Deteriorated': score += 20
        elif r_discharge == 'Unchanged':  score += 10

        risk_pct = min(round(score, 1), 99)
        if risk_pct >= 70:
            level = "HIGH"; color = '#fee2e2'; border = '#ef4444'; icon = '🔴'
            advice = "Immediate follow-up within 3 days. Daily monitoring recommended. Consider care coordinator."
        elif risk_pct >= 40:
            level = "MODERATE"; color = '#fef3c7'; border = '#f59e0b'; icon = '🟡'
            advice = "Follow-up within 7 days. Phone check-in at 48 hours. Medication review advised."
        else:
            level = "LOW"; color = '#f0fdf4'; border = '#22c55e'; icon = '🟢'
            advice = "Routine follow-up in 14 days. Patient education on warning signs."

        st.markdown("---")
        st.markdown(
            f'<div style="background:{color};border:1px solid {border};border-left:5px solid {border};'
            f'border-radius:10px;padding:20px 24px;">'
            f'<div style="font-size:0.72rem;color:#475569;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px;">30-Day Readmission Risk</div>'
            f'<div style="font-size:2rem;font-weight:700;color:#0f2027;">{icon} {risk_pct}% — {level} RISK</div>'
            f'<div style="font-size:0.88rem;color:#475569;margin-top:8px;"><b>Clinical Recommendation:</b> {advice}</div>'
            f'</div>', unsafe_allow_html=True
        )

        factors = {
            'Age':             25 if r_age>=75 else 18 if r_age>=65 else 10 if r_age>=55 else 0,
            'Condition':       RISK_MAP.get(r_condition,1)*8,
            'Admission Type':  20 if r_admission=='Emergency' else 12 if r_admission=='Urgent' else 0,
            'Length of Stay':  15 if r_stay>14 else 8 if r_stay>7 else 0,
            'Test Results':    15 if r_test=='Abnormal' else 7 if r_test=='Inconclusive' else 0,
            'Comorbidities':   len(r_comorbid)*6,
            'Prior Admissions':r_prev_admit*10,
            'Discharge Cond.': 20 if r_discharge=='Deteriorated' else 10 if r_discharge=='Unchanged' else 0,
        }
        factors_df = pd.DataFrame(list(factors.items()), columns=['Factor','Score'])
        factors_df = factors_df[factors_df['Score']>0].sort_values('Score',ascending=False)
        if not factors_df.empty:
            st.plotly_chart(
                px.bar(factors_df, x='Factor', y='Score', color='Score',
                       color_continuous_scale=['#22c55e','#f59e0b','#ef4444'],
                       title="Risk Factor Breakdown")
                .update_layout(height=320, showlegend=False),
                use_container_width=True
            )
    st.markdown('</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════
# PAGE: MEDICINE INVENTORY
# ══════════════════════════════════════════════════════

elif page == '📦 Medicine Inventory':
    st.title("📦 Medicine Inventory")

    tab_add, tab_view, tab_update = st.tabs(["➕ Add Medicine","📋 View Stock","✏️ Update Stock"])

    with tab_add:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Add New Medicine</div>', unsafe_allow_html=True)
        a1,a2,a3 = st.columns(3)
        with a1:
            m_name     = st.text_input("Medicine Name *")
            m_category = st.selectbox("Category", MEDICINE_CATEGORIES)
        with a2:
            m_qty      = st.number_input("Stock Quantity *", min_value=0, value=100)
            m_unit     = st.selectbox("Unit", ["Tablets","Capsules","mL","mg","Vials","Strips","Bottles","Units"])
        with a3:
            m_reorder  = st.number_input("Reorder Level", min_value=0, value=20)
            m_expiry   = st.date_input("Expiry Date", datetime.date.today() + datetime.timedelta(days=365))

        if st.button("➕ Add to Inventory"):
            if not m_name.strip():
                st.error("❌ Medicine Name required.")
            else:
                mid = get_next_id(INVENTORY_CSV,'Medicine ID','M')
                append_csv(INVENTORY_CSV, INVENTORY_COLUMNS, {
                    'Medicine ID':mid,'Medicine Name':m_name.strip(),'Category':m_category,
                    'Stock Qty':m_qty,'Unit':m_unit,'Reorder Level':m_reorder,
                    'Expiry Date':str(m_expiry),
                    'Last Updated':datetime.datetime.now().strftime("%d %b %Y")
                })
                st.success(f"✅ {m_name} added — ID: {mid}")
        st.markdown('</div>', unsafe_allow_html=True)

    with tab_view:
        inv_df = load_csv(INVENTORY_CSV)
        if inv_df.empty:
            st.info("No medicines added yet.")
        else:
            inv_df['Stock Qty']    = pd.to_numeric(inv_df['Stock Qty'],    errors='coerce')
            inv_df['Reorder Level']= pd.to_numeric(inv_df['Reorder Level'],errors='coerce')

            low_stock = inv_df[inv_df['Stock Qty'] <= inv_df['Reorder Level']]
            if not low_stock.empty:
                st.error(f"⚠️ {len(low_stock)} medicine(s) below reorder level!")
                for _,row in low_stock.iterrows():
                    st.markdown(
                        f'<div class="alert-high">🔴 <b>{row["Medicine Name"]}</b> — Stock: {row["Stock Qty"]} {row["Unit"]} (Reorder at {row["Reorder Level"]})</div>',
                        unsafe_allow_html=True
                    )
                st.markdown("---")

            today = datetime.date.today()
            inv_df['Days to Expiry'] = inv_df['Expiry Date'].apply(
                lambda x: (datetime.date.fromisoformat(str(x)) - today).days if x else 999
            )
            expiring = inv_df[inv_df['Days to Expiry'] <= 30]
            if not expiring.empty:
                st.warning(f"⚠️ {len(expiring)} medicine(s) expiring within 30 days!")
                for _,row in expiring.iterrows():
                    st.markdown(
                        f'<div class="alert-medium">🟡 <b>{row["Medicine Name"]}</b> — Expires: {row["Expiry Date"]} ({row["Days to Expiry"]} days)</div>',
                        unsafe_allow_html=True
                    )
                st.markdown("---")

            i1,i2,i3=st.columns(3)
            i1.metric("Total Medicines", len(inv_df))
            i2.metric("Low Stock",       len(low_stock), delta_color="inverse")
            i3.metric("Expiring Soon",   len(expiring),  delta_color="inverse")

            cat_filter = st.selectbox("Filter by Category", ["All"]+MEDICINE_CATEGORIES)
            display_inv = inv_df if cat_filter=="All" else inv_df[inv_df['Category']==cat_filter]
            st.dataframe(display_inv.drop(columns=['Days to Expiry'],errors='ignore').reset_index(drop=True),
                         use_container_width=True)

    with tab_update:
        inv_df2 = load_csv(INVENTORY_CSV)
        if inv_df2.empty:
            st.info("No medicines to update.")
        else:
            sel_med = st.selectbox("Select Medicine", inv_df2['Medicine Name'].tolist())
            row     = inv_df2[inv_df2['Medicine Name']==sel_med].iloc[0]
            new_qty = st.number_input("New Stock Quantity", min_value=0, value=int(float(row['Stock Qty'])))
            if st.button("💾 Update Stock"):
                inv_df2.loc[inv_df2['Medicine Name']==sel_med,'Stock Qty']    = new_qty
                inv_df2.loc[inv_df2['Medicine Name']==sel_med,'Last Updated'] = datetime.datetime.now().strftime("%d %b %Y")
                inv_df2.to_csv(INVENTORY_CSV, index=False)
                st.success(f"✅ {sel_med} stock updated to {new_qty}")
                st.rerun()


# ══════════════════════════════════════════════════════
# PAGE: INSURANCE CLAIMS
# ══════════════════════════════════════════════════════

elif page == '🏦 Insurance Claims':
    st.title("🏦 Insurance Claims Tracker")

    tab_new, tab_track = st.tabs(["📝 New Claim","📋 Track Claims"])

    with tab_new:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Submit New Insurance Claim</div>', unsafe_allow_html=True)
        n1,n2 = st.columns(2)
        with n1:
            cl_pid     = st.text_input("Patient ID *")
            cl_pname   = st.text_input("Patient Name *")
            cl_ins     = st.selectbox("Insurance Provider", INSURANCE_PROVIDERS)
        with n2:
            cl_amount  = st.number_input("Claim Amount (₹)", min_value=0.0, value=0.0, step=100.0)
            cl_notes   = st.text_area("Notes / Supporting Info", height=80)

        if st.button("📝 Submit Claim"):
            if not cl_pid.strip() or not cl_pname.strip() or cl_amount <= 0:
                st.error("❌ Patient ID, Name and Claim Amount required.")
            else:
                cid  = get_next_id(INSURANCE_CSV,'Claim ID','C')
                now  = datetime.datetime.now().strftime("%d %b %Y")
                append_csv(INSURANCE_CSV, INSURANCE_COLUMNS, {
                    'Claim ID':cid,'Patient ID':cl_pid.strip(),'Patient Name':cl_pname.strip(),
                    'Insurance Provider':cl_ins,'Claim Amount':round(cl_amount,2),
                    'Status':'Submitted','Submitted Date':now,'Last Updated':now,'Notes':cl_notes
                })
                st.success(f"✅ Claim {cid} submitted for ₹{cl_amount:,.2f}")
        st.markdown('</div>', unsafe_allow_html=True)

    with tab_track:
        ins_df = load_csv(INSURANCE_CSV)
        if ins_df.empty:
            st.info("No claims submitted yet.")
        else:
            status_colors = {
                'Submitted':'#dbeafe','Under Review':'#fef3c7',
                'Approved':'#d1fae5','Rejected':'#fee2e2','Pending Documents':'#ede9fe'
            }
            if 'Status' in ins_df.columns:
                s1,s2,s3,s4 = st.columns(4)
                s1.metric("Total Claims",   len(ins_df))
                s2.metric("Approved",       len(ins_df[ins_df['Status']=='Approved']))
                s3.metric("Pending",        len(ins_df[ins_df['Status'].isin(['Submitted','Under Review','Pending Documents'])]))
                s4.metric("Rejected",       len(ins_df[ins_df['Status']=='Rejected']))
                st.markdown("---")

            sf=st.text_input("Search by Patient ID or Claim ID")
            sf_status=st.selectbox("Filter by Status",["All"]+CLAIM_STATUSES)
            disp=ins_df.copy()
            if sf.strip():
                disp=disp[disp['Patient ID'].str.contains(sf,case=False,na=False)|
                          disp['Claim ID'].str.contains(sf,case=False,na=False)]
            if sf_status!="All": disp=disp[disp['Status']==sf_status]
            st.dataframe(disp.reset_index(drop=True), use_container_width=True)

            st.markdown("---")
            if role in ['Admin','Receptionist']:
                st.subheader("Update Claim Status")
                u1,u2,u3=st.columns(3)
                with u1: upd_cid=st.selectbox("Claim ID", ins_df['Claim ID'].tolist())
                with u2: upd_status=st.selectbox("New Status", CLAIM_STATUSES)
                with u3: st.markdown("<br>",unsafe_allow_html=True)
                if st.button("💾 Update Status"):
                    ins_df.loc[ins_df['Claim ID']==upd_cid,'Status']       = upd_status
                    ins_df.loc[ins_df['Claim ID']==upd_cid,'Last Updated'] = datetime.datetime.now().strftime("%d %b %Y")
                    ins_df.to_csv(INSURANCE_CSV, index=False)
                    st.success(f"✅ Claim {upd_cid} updated to {upd_status}")
                    st.rerun()


# ══════════════════════════════════════════════════════
# PAGE: DATA ANALYSIS
# ══════════════════════════════════════════════════════

elif page == '📊 Data Analysis':
    st.title("📊 Dataset Analysis")

    @st.cache_data
    def load_raw():
        if not os.path.exists(RAW_DATA_PATH): return None
        df=pd.read_csv(RAW_DATA_PATH); df=df[df['Billing Amount']>0]
        df['Date of Admission']=pd.to_datetime(df['Date of Admission'],dayfirst=True)
        df['Discharge Date']   =pd.to_datetime(df['Discharge Date'],   dayfirst=True)
        df['Length of Stay']   =(df['Discharge Date']-df['Date of Admission']).dt.days
        return df

    raw=load_raw()
    if raw is None:
        st.warning("Dataset file not found.")
    else:
        d1,d2,d3,d4=st.columns(4)
        d1.metric("Total Patients", f"{len(raw):,}")
        d2.metric("Avg Bill",       f"₹{raw['Billing Amount'].mean():,.0f}")
        d3.metric("Avg Stay",       f"{raw['Length of Stay'].mean():.1f} days")
        d4.metric("Age Range",      f"{raw['Age'].min()}–{raw['Age'].max()}")
        st.markdown("---")
        c1,c2=st.columns(2)
        with c1:
            st.subheader("Billing Distribution")
            st.plotly_chart(px.histogram(raw,x='Billing Amount',nbins=50,color_discrete_sequence=['#2c5364']).update_layout(showlegend=False,height=320),use_container_width=True)
        with c2:
            st.subheader("Patients by Condition")
            cc=raw['Medical Condition'].value_counts().reset_index(); cc.columns=['Condition','Count']
            st.plotly_chart(px.bar(cc,x='Condition',y='Count',color='Condition',color_discrete_sequence=px.colors.qualitative.Pastel).update_layout(showlegend=False,height=320),use_container_width=True)
        c3,c4=st.columns(2)
        with c3:
            st.subheader("Avg Billing by Condition")
            ac=raw.groupby('Medical Condition')['Billing Amount'].mean().reset_index().sort_values('Billing Amount',ascending=False)
            st.plotly_chart(px.bar(ac,x='Medical Condition',y='Billing Amount',color='Medical Condition',color_discrete_sequence=px.colors.qualitative.Safe).update_layout(showlegend=False,height=320),use_container_width=True)
        with c4:
            st.subheader("Insurance Distribution")
            ic=raw['Insurance Provider'].value_counts().reset_index(); ic.columns=['Provider','Count']
            st.plotly_chart(px.pie(ic,values='Count',names='Provider',color_discrete_sequence=px.colors.qualitative.Pastel).update_layout(height=320),use_container_width=True)
        st.subheader("Dataset Sample")
        st.dataframe(raw.head(10),use_container_width=True)


# ══════════════════════════════════════════════════════
# PAGE: MODEL REPORT
# ══════════════════════════════════════════════════════

elif page == '📈 Model Report':
    st.title("📈 Model Training Report")

    charts=[
        ("01_neural_net_loss.png","Chart 1 — Neural Net Loss"),
        ("02_neural_net_mae.png","Chart 2 — Neural Net MAE"),
        ("03_train_val_test_split.png","Chart 3 — Data Split"),
        ("04_model_comparison_r2.png","Chart 4 — R² Comparison"),
        ("05_model_comparison_mae.png","Chart 5 — MAE Comparison"),
        ("06_neural_net_actual_vs_predicted.png","Chart 6 — NN Scatter"),
        ("07_random_forest_actual_vs_predicted.png","Chart 7 — RF Scatter"),
        ("08_billing_amount_distribution.png","Chart 8 — Billing Dist."),
        ("09_all_models_summary_table.png","Chart 9 — Summary Table"),
        ("10_feature_importance.png","Chart 10 — Feature Importance"),
    ]
    missing=[f for f,_ in charts if not os.path.exists(os.path.join(IMG_DIR,f))]
    if missing:
        st.warning("Charts not found. Run model_prediction.py first.")
    else:
        for i in range(0,9,2):
            cl,cr=st.columns(2)
            f1,l1=charts[i]; cl.image(os.path.join(IMG_DIR,f1),caption=l1,use_column_width=True)
            if i+1<9:
                f2,l2=charts[i+1]; cr.image(os.path.join(IMG_DIR,f2),caption=l2,use_column_width=True)
        f10,l10=charts[9]; st.image(os.path.join(IMG_DIR,f10),caption=l10,use_column_width=True)

    st.markdown("---")
    st.subheader("Model Performance")
    st.dataframe(pd.DataFrame({
        "Model":   ["Linear Regression","Ridge Regression","Random Forest","Gradient Boosting","Neural Network"],
        "MAE (₹)": ["₹12,320","₹12,320","₹12,317","₹12,317","₹12,318"],
        "RMSE (₹)":["₹14,230","₹14,230","₹14,229","₹14,238","₹14,240"],
        "R²":      ["-0.0004","-0.0004","-0.0002","-0.0015","-0.0017"],
        "Status":  ["Baseline","Baseline","✅ Best","Baseline","Deep Learning"]
    }),use_container_width=True)
    st.info("**Why R² ≈ 0?** Billing amounts are synthetically generated with uniform random distribution. All models correctly predict near the dataset mean — this is an honest finding, not a code error.")