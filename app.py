import base64
import html
import re
from pathlib import Path
from urllib.parse import quote

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import issparse

st.set_page_config(page_title="JobGuard", page_icon="🛡️", layout="wide")

FIELDS = ["title", "location", "department", "salary_range", "company_profile",
          "description", "requirements", "benefits", "telecommuting",
          "has_company_logo", "has_questions", "employment_type",
          "required_experience", "required_education", "industry", "function"]
FLAGS = ["telecommuting", "has_company_logo", "has_questions"]
PRESET_MODES = {"Strict Triage": 0.95, "Balanced (max_F1)": 0.42,
                "High-Recall (≥ 0.80)": 0.15}
DEFAULT_CUTOFF = 0.42  # Balanced (max_F1). Fixed now that the Threshold Lab is gone.

# Approximate probability: a Linear SVM only gives a margin score, so the score is passed
# through a sigmoid centered on the cutoff (score == cutoff -> 50%). For a properly
# calibrated probability, fit Platt scaling on cross-validation scores and put the
# fitted slope here.
PROB_SLOPE = 2.5

PAGES = ["Overview", "Single Scanner", "Batch Scanner", "Model & About"]
ICONS = {"Overview": "home", "Single Scanner": "search",
         "Batch Scanner": "view_list", "Model & About": "info"}

# Known category values. Only used to match typed text (case-insensitive)
# to the categories the model was trained on; the fields themselves are free text.
EMP = ["Full-time", "Part-time", "Contract", "Temporary", "Other"]
EXP = ["Not Applicable", "Internship", "Entry level", "Associate",
       "Mid-Senior level", "Director", "Executive"]
EDU = ["High School or equivalent", "Some College Coursework Completed",
       "Associate Degree", "Bachelor's Degree", "Master's Degree",
       "Doctorate", "Unspecified"]
CANON = {c.lower(): c for c in EMP + EXP + EDU}

# Friendly names for the reasons shown on the result page
CAT_LABELS = {"employment_type": "Employment type", "required_experience": "Required experience",
              "required_education": "Required education", "industry": "Industry",
              "function": "Job function", "department": "Department", "country": "Country"}
FLAG_LABELS = {"has_company_logo": "Company logo shown",
               "telecommuting": "Remote (telecommuting) posting",
               "has_questions": "Screening questions included"}

LEGIT = dict(
    title="Senior Backend Engineer", location="US, NY, New York",
    department="Platform", salary_range="120000-160000",
    company_profile="We build payments infrastructure used by 2,000+ businesses. "
                    "Visit our official site for engineering blog and open roles.",
    description="Design and maintain Python/Go services on AWS, own on-call for "
                "core APIs, mentor junior engineers, and review designs.",
    requirements="5+ years backend experience, SQL, distributed systems.",
    benefits="Health, equity, learning budget.",
    telecommuting=False, has_company_logo=True, has_questions=True,
    employment_type="Full-time", required_experience="Mid-Senior level",
    required_education="Bachelor's Degree", industry="Financial Services",
    function="Engineering")
FRAUD = dict(
    title="Remote Data Entry Clerk - Immediate Start", location="US, CA",
    department="", salary_range="45000-90000", company_profile="",
    description="Earn $45/hr from home with no experience. Send bank details "
                "during onboarding for equipment stipend.",
    requirements="", benefits="", telecommuting=True, has_company_logo=False,
    has_questions=False, employment_type="Full-time",
    required_experience="Entry level", required_education="", industry="",
    function="")


# ---------- background ----------
# Optional: drop your own image next to app.py named background.gif/.png/.jpg/.webp
# and it will be used. Otherwise the built-in soft gray wave below is used.
WAVE_SVG = """
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1440 640' preserveAspectRatio='xMidYMid slice'>
  <defs>
    <linearGradient id='bg' x1='0' y1='0' x2='1' y2='0'>
      <stop offset='0' stop-color='#ffffff'/>
      <stop offset='.25' stop-color='#f5f6f6'/>
      <stop offset='.58' stop-color='#d5dadb'/>
      <stop offset='1' stop-color='#b8c0c1'/>
    </linearGradient>
    <linearGradient id='glass' x1='0' y1='0' x2='1' y2='1'>
      <stop offset='0' stop-color='#ffffff' stop-opacity='.55'/>
      <stop offset='1' stop-color='#ffffff' stop-opacity='.08'/>
    </linearGradient>
  </defs>
  <rect width='1440' height='640' fill='url(#bg)'/>
  <path d='M 230 640 C 620 520 930 300 1190 -20 L 1440 -20 L 1440 640 Z' fill='#9aa6a8' fill-opacity='.22'/>
  <path d='M 640 640 C 960 575 1240 400 1440 215 L 1440 640 Z' fill='#ffffff' fill-opacity='.22'/>
  <path d='M 1030 40 C 1130 0 1200 120 1218 262 C 1232 385 1175 505 1000 565
           C 1085 500 1095 365 1066 245 C 1050 150 1038 92 1030 40 Z'
        fill='url(#glass)' stroke='#ffffff' stroke-opacity='.75' stroke-width='2'/>
</svg>
"""


def bg_css() -> str:
    for ext, mime in (("gif", "image/gif"), ("png", "image/png"), ("jpg", "image/jpeg"),
                      ("jpeg", "image/jpeg"), ("webp", "image/webp")):
        p = Path(__file__).parent / f"background.{ext}"
        if p.exists():
            return f'url("data:{mime};base64,{base64.b64encode(p.read_bytes()).decode()}")'
    return f'url("data:image/svg+xml;utf8,{quote(WAVE_SVG)}")'


def social_btn(label: str) -> str:
    """Compact social pill. Looks for FB / Google / Apple image files (any case, png/svg/jpg/jpeg/webp)
    next to app.py or in an assets/ folder. If none is found it shows the label only."""
    mimes = {"png": "image/png", "svg": "image/svg+xml", "jpg": "image/jpeg",
             "jpeg": "image/jpeg", "webp": "image/webp"}
    base = Path(__file__).parent
    for folder in (base, base / "assets"):
        if not folder.is_dir():
            continue
        for f in folder.iterdir():
            if f.stem.lower() == label.lower() and f.suffix.lower().lstrip(".") in mimes:
                mime = mimes[f.suffix.lower().lstrip(".")]
                b64 = base64.b64encode(f.read_bytes()).decode()
                return (f'<div class="social-btn"><img src="data:{mime};base64,{b64}" alt="">'
                        f'<span>{label}</span></div>')
    return f'<div class="social-btn"><span>{label}</span></div>'


# ---------- styling ----------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Urbanist:wght@400;500;600;700;800&family=DM+Serif+Display&display=swap');

html, body, [class*="css"], .stApp, button, input, textarea {font-family: 'Urbanist', sans-serif !important;}
.stApp {
  background-color: #dfe3e4;
  background-image: __BG__;
  background-size: cover; background-position: center; background-attachment: fixed;
  color: #1c1d1f;
}
[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 2rem; max-width: 1180px;}

/* ===== sidebar (stays white) ===== */
[data-testid="stSidebar"] {background: #ffffff; border-right: none;}
[data-testid="stSidebar"] > div {padding-top: .5rem;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap: .25rem;}

/* brand: moved with `top` so it doesn't push the menu around.
   Bigger top = lower title. */
.brand {font-family: 'DM Serif Display', serif !important; font-size: 2rem; line-height: 1;
        margin-top: -3.8rem; padding: 0 .4rem 2.6rem; color: #111;
        position: relative; top: 1.3rem;}
.brand small {display: block; font-family: 'Urbanist', sans-serif; font-size: .68rem;
              letter-spacing: .22em; color: #8a8a8e; margin-top: .35rem; font-weight: 700;}

/* ===== sidebar menu (buttons, no radio circles) ===== */
[data-testid="stSidebar"] [data-testid^="stBaseButton"] {
  width: 100%; height: 3rem; justify-content: flex-start; gap: .8rem;
  background: transparent !important; box-shadow: none !important; border: none !important;
  border-radius: 14px; padding: 0 .9rem; color: #8a8a8e !important;
  transition: background .15s ease;}
[data-testid="stSidebar"] [data-testid^="stBaseButton"] p {
  font-size: 1.12rem; font-weight: 600; margin: 0; text-align: left;}
[data-testid="stSidebar"] [data-testid="stIconMaterial"] {font-size: 1.7rem !important;}
/* hover = gray */
[data-testid="stSidebar"] [data-testid^="stBaseButton"]:hover {
  background: #ececee !important; color: #111 !important;}
/* selected page */
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
  background: #e6e6e9 !important; color: #111 !important;}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] p {font-weight: 800;}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"]:hover {background: #dcdce0 !important;}

/* SVM card: bigger margin-top = lower. */
.sidecard {background: linear-gradient(160deg, #34373a, #141617); color: #fff; border-radius: 20px;
           padding: 1.1rem 1.1rem 1.2rem; margin-top: 18rem;}
.sidecard .t {font-weight: 800; font-size: 1rem; margin-bottom: .35rem;}
.sidecard .d {font-size: .82rem; color: #c9cbd0; line-height: 1.5;}
.sidecard .m {margin-top: .8rem; background: rgba(255,255,255,.14); border-radius: 12px;
              padding: .5rem .8rem; font-weight: 700; font-size: .9rem; text-align: center;}

/* ===== page header ===== */
.topbar {display: flex; justify-content: space-between; align-items: center; margin-bottom: 1.2rem;}
.topbar h1 {font-size: 2.1rem; font-weight: 500; margin: 0; padding: 0; color: #1c1d1f; line-height: 1.1;}
.topbar .sub {color: #5f6468; font-size: .92rem; margin-top: .25rem;}
.modepill {background: #fff; border-radius: 999px; padding: .55rem 1.1rem; font-weight: 700;
           font-size: .88rem; box-shadow: 0 1px 2px rgba(0,0,0,.05); white-space: nowrap;}
.modepill i {color: #1f9d55; font-style: normal; margin-right: .35rem;}
h1 {font-weight: 500 !important;}
h2, h3 {font-weight: 700 !important;}

/* ===== overview hero ===== */
.hero {margin-bottom: 1.2rem; text-align: left;}
.hero .sub, .hero .desc {margin-left: 0; padding-left: 0;}
.hero h1 {font-size: 2.7rem; font-weight: 800 !important; margin: 0; padding: 0;
          letter-spacing: -.01em; line-height: 1.1; text-transform: uppercase; color: #111;}
.hero .sub {color: #2b2e30; font-size: 1.3rem; margin-top: .5rem; font-weight: 500;}
.hero .desc {color: #4a4f53; font-size: 1rem; line-height: 1.6; margin-top: .8rem; max-width: 46rem;}

/* ===== login card (the form) ===== */
[data-testid="stForm"] {background: #fff; border: none; border-radius: 28px;
                        padding: 1.8rem 2.2rem 1.6rem; box-shadow: 0 2px 10px rgba(30,40,45,.08);}
[data-testid="stForm"] .stTextInput div[data-baseweb="input"] {
  background: #fff !important; border: 1px solid #d5d8da !important; border-radius: 14px !important;}
[data-testid="stForm"] .stTextInput input {
  background: #fff !important; border-radius: 14px !important; box-shadow: none !important;}
[data-testid="stForm"] [data-testid^="stBaseButton"] {
  width: 100%; border-radius: 999px; font-weight: 700; padding: .6rem 1.5rem;
  border: 1px solid #d5d8da; box-shadow: none; font-size: .95rem;}
[data-testid="stForm"] [data-testid="stBaseButton-primaryFormSubmit"] {
  background: #26292a; color: #fff; border: none;}
[data-testid="stForm"] [data-testid="stBaseButton-primaryFormSubmit"]:hover {background: #000; color: #fff;}
[data-testid="stForm"] [data-testid="stBaseButton-secondaryFormSubmit"] {background: #fff; color: #1c1d1f;}
[data-testid="stForm"] [data-testid="stBaseButton-secondaryFormSubmit"]:hover {background: #f1f2f2; color: #000;}
.login-h {text-align: center; font-size: 1.9rem; font-weight: 800; color: #111; margin-bottom: .2rem;}
.login-s {text-align: center; color: #4a4f53; font-size: 1rem; margin-bottom: 1rem;}
.orline {display: flex; align-items: center; gap: 1rem; color: #4a4f53; font-weight: 600;
         font-size: .9rem; margin: .6rem 0;}
.orline::before, .orline::after {content: ""; flex: 1; height: 1px; background: #d5d8da;}
.signup {text-align: center; font-weight: 600; margin-top: .6rem; color: #1c1d1f;}
.signup u {cursor: default;}
.social-row {display: grid; grid-template-columns: repeat(3, 1fr); gap: .6rem; margin: .2rem 0 .4rem;}
.social-btn {display: flex; align-items: center; justify-content: center; gap: .45rem; height: 2.4rem;
             border: 1px solid #d5d8da; border-radius: 999px; background: #fff; color: #1c1d1f;
             font-weight: 700; font-size: .85rem; cursor: default;}
.social-btn:hover {background: #f1f2f2;}
.social-btn img {width: 1.1rem; height: 1.1rem; object-fit: contain;}

/* ===== main-area buttons: pills ===== */
section.main [data-testid="stBaseButton-primary"], section.main [data-testid="stBaseButton-secondary"],
[data-testid="stMain"] [data-testid="stBaseButton-primary"], [data-testid="stMain"] [data-testid="stBaseButton-secondary"],
[data-testid="stDownloadButton"] button {
  border-radius: 999px; font-weight: 700; padding: .55rem 1.5rem; border: none;
  font-size: .92rem; box-shadow: 0 1px 2px rgba(0,0,0,.05);}
[data-testid="stMain"] [data-testid="stBaseButton-primary"] {background: #26292a; color: #fff;}
[data-testid="stMain"] [data-testid="stBaseButton-primary"]:hover {background: #000; color: #fff;}
[data-testid="stMain"] [data-testid="stBaseButton-secondary"], [data-testid="stDownloadButton"] button {
  background: #fff; color: #1c1d1f;}
[data-testid="stMain"] [data-testid="stBaseButton-secondary"]:hover, [data-testid="stDownloadButton"] button:hover {
  background: #f1f2f2; color: #000;}

/* ===== inputs: white pills ===== */
.stTextInput input, .stSelectbox div[data-baseweb="select"] > div {
  background: #fff !important; border: none !important; border-radius: 999px !important;
  padding-left: 1rem !important; color: #1c1d1f !important; box-shadow: 0 1px 2px rgba(0,0,0,.05);}
.stTextArea textarea {
  background: #fff !important; border: none !important; border-radius: 20px !important;
  padding: .9rem 1.1rem !important; color: #1c1d1f !important; box-shadow: 0 1px 2px rgba(0,0,0,.05);}
label p {font-size: .85rem !important; font-weight: 700 !important; color: #4a4f53;}
[data-testid="stFileUploaderDropzone"] {background: rgba(255,255,255,.85); border: 1.5px dashed #aab2b4; border-radius: 22px;}
[data-testid="stExpander"] {background: #fff; border: none; border-radius: 20px;}
[data-testid="stExpander"] summary p {font-weight: 700;}
[data-testid="stCheckbox"] p {font-weight: 600 !important; font-size: .95rem !important; color: #1c1d1f;}

/* ===== KPI cards ===== */
.kpi {background: #fff; border-radius: 24px; padding: 1.1rem 1.3rem 1.2rem; height: 100%;
      box-shadow: 0 2px 10px rgba(30,40,45,.05);}
.kpi .l {color: #77777c; font-size: .95rem; font-weight: 600;}
.kpi .v {font-size: 2rem; font-weight: 800; margin: .5rem 0 .25rem; color: #111; letter-spacing: -.01em;}
.kpi .s {font-size: .8rem; color: #77777c; font-weight: 500;}
.kpi.dark {background: linear-gradient(150deg, #34373a, #121413);}
.kpi.dark .l, .kpi.dark .s {color: #c9cbd0;} .kpi.dark .v {color: #fff;}

/* ===== panels ===== */
.panel {background: #fff; border-radius: 28px; padding: 1.3rem 1.5rem 1.4rem; height: 100%;
        box-shadow: 0 2px 10px rgba(30,40,45,.05);}
.panel .ph {font-size: 1.1rem; font-weight: 700; margin-bottom: .9rem; color: #1c1d1f;}
.panel .pn {color: #77777c; font-size: .85rem; margin-top: .8rem;}
.gap {height: 1rem;}

/* bar chart */
.bars {display: flex; gap: 16px; height: 270px; margin-top: .4rem;}
.bc {flex: 1; display: flex; flex-direction: column; align-items: center;}
.bv {font-size: .8rem; font-weight: 700; color: #55565a; margin-bottom: .35rem;}
.bw {flex: 1; width: 100%; position: relative;}
.bar {position: absolute; left: 0; right: 0; bottom: 0; border-radius: 18px;
      background: linear-gradient(165deg, #2f3231, #141615);}
.bar.act {background: #858489;}
.bl {margin-top: .6rem; font-size: .9rem; color: #77777c; font-weight: 500; text-align: center;}
.bl.on {color: #111; font-weight: 800;}

/* ring card */
.ringrow {display: flex; justify-content: space-between; align-items: center;}
.ringrow .rt {font-size: 1.05rem; font-weight: 700;}
.ringrow .rs {color: #77777c; font-size: .82rem; margin-top: .25rem;}

/* ===== verdict & probability card ===== */
.vp-h {color: #77777c; font-size: 1.05rem; font-weight: 600; margin-bottom: .5rem;}
.vp-top {display: flex; justify-content: space-between; align-items: flex-start; gap: .8rem;}
.vp-title {font-size: 1.6rem; font-weight: 800; line-height: 1.2; color: #111;}
.vp-msg {color: #4a4f53; font-size: 1rem; margin-top: .5rem; line-height: 1.45;}
.donutwrap {display: flex; justify-content: center; margin: 1.2rem 0 .3rem;}
.vp-label {text-align: center; font-size: 1.6rem; font-weight: 800; margin-top: .2rem;}
.vp-label.red {color: #c0262d;} .vp-label.green {color: #1f9d55;}
.vp-sub {text-align: center; color: #4a4f53; font-size: 1.02rem; margin-top: .3rem; line-height: 1.4;}

/* ===== risk / reassuring factor cards ===== */
.rf {border-radius: 24px; padding: 1.3rem 1.6rem 1.2rem; border: 1.5px solid;}
.rf.bad {background: #f8dcdc; border-color: #eba9a9;}
.rf.good {background: #d9eedf; border-color: #a6d6b4;}
.rf .rh {font-size: 1.35rem; font-weight: 800; line-height: 1.25; margin-bottom: .6rem; color: #111;}
.rf ul {margin: 0; padding-left: 1.3rem;}
.rf li {font-size: 1.05rem; font-weight: 500; line-height: 1.45; margin: .45rem 0; color: #1c1d1f;}
.rf .none {font-size: 1rem; color: #5f6468; font-weight: 500;}

/* pills & steps */
.pill {display: inline-block; border-radius: 999px; padding: .28rem .95rem; font-weight: 800;
       font-size: .78rem; letter-spacing: .04em; white-space: nowrap;}
.pill.flag {background: #f8dcdc; color: #a4262c;} .pill.pass {background: #d9eee1; color: #1d6b3f;}
.steps {display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.2rem;}
.step {background: #f4f4f5; border-radius: 20px; padding: 1rem 1.2rem;}
.step .n {font-size: .72rem; font-weight: 800; letter-spacing: .14em; color: #8a8a8e;}
.step .h {font-weight: 800; font-size: 1.05rem; margin: .25rem 0;}
.step .d {color: #66676c; font-size: .9rem; line-height: 1.5;}
.steps.stack {grid-template-columns: 1fr; gap: .8rem;}

/* tables */
.tbl {width: 100%; border-collapse: collapse;}
.tbl th {text-align: left; font-weight: 600; color: #77777c; font-size: .9rem; padding: .7rem .6rem;
         border-bottom: 1.5px solid #d9d8dc;}
.tbl td {padding: .85rem .6rem; border-bottom: 1px solid #efeef1; font-size: .93rem; font-weight: 600;}
.tbl tr.hl td {background: #f4f4f5;}
.tbl tr:last-child td {border-bottom: none;}

/* Model & About: one grid so the left panel always matches the right column's height */
.ma-grid {display: grid; grid-template-columns: 2fr 1fr; gap: 1rem; align-items: stretch;}
.ma-right {display: flex; flex-direction: column; gap: 1rem;}
.ma-grid .panel {height: auto;}
.ma-left {display: flex; flex-direction: column;}
.ma-left .panel {flex: 1; display: flex; flex-direction: column; height: auto;}
.ma-left .bars {flex: 1; height: auto; min-height: 320px;}
.ma-right .panel {flex: none;}
.tbl.grid {border-collapse: separate; border-spacing: 0; border: 1px solid #e3e2e6; border-radius: 14px; overflow: hidden;}
.tbl.grid th, .tbl.grid td {border-right: 1px solid #e3e2e6;}
.tbl.grid th:last-child, .tbl.grid td:last-child {border-right: none;}
@media (max-width: 900px) {.ma-grid {grid-template-columns: 1fr;}}
.muted {color: #77777c; font-weight: 500;}
</style>
"""
st.markdown(CSS.replace("__BG__", bg_css()), unsafe_allow_html=True)


# ---------- ui helpers ----------
def H(s):
    return html.escape(str(s))


def pct(x: float) -> str:
    if x < 0.01:
        return "<1%"
    if x > 0.99:
        return ">99%"
    return f"{x * 100:.0f}%"


def header(title, sub=""):
    st.markdown(f'<div class="topbar"><div><h1>{title}</h1><div class="sub">{sub}</div></div>'
                f'<div class="modepill"><i>●</i>SVM · {H(mode_label())}</div></div>',
                unsafe_allow_html=True)


def kpi(label, value, sub="", dark=False):
    st.markdown(f'<div class="kpi {"dark" if dark else ""}"><div class="l">{label}</div>'
                f'<div class="v">{value}</div><div class="s">{sub}</div></div>',
                unsafe_allow_html=True)


def panel(title, body, note=""):
    head = f'<div class="ph">{title}</div>' if title else ""
    n = f'<div class="pn">{note}</div>' if note else ""
    st.markdown(f'<div class="panel">{head}{body}{n}</div>', unsafe_allow_html=True)


def panel_html(title, body, note=""):
    head = f'<div class="ph">{title}</div>' if title else ""
    n = f'<div class="pn">{note}</div>' if note else ""
    return f'<div class="panel">{head}{body}{n}</div>'


def gap():
    st.markdown('<div class="gap"></div>', unsafe_allow_html=True)


def bars_html(items, active=0):
    out = ""
    for i, (lab, frac, txt) in enumerate(items):
        h = max(frac * 100, 2)
        out += (f'<div class="bc"><div class="bv">{txt}</div><div class="bw">'
                f'<div class="bar {"act" if i == active else ""}" style="height:{h:.1f}%"></div></div>'
                f'<div class="bl {"on" if i == active else ""}">{lab}</div></div>')
    return f'<div class="bars">{out}</div>'


def ring_html(pct_value, size=84):
    r, sw = 32, 10
    c = 2 * 3.14159 * r
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 84 84">'
            f'<circle cx="42" cy="42" r="{r}" fill="none" stroke="#e4e2e6" stroke-width="{sw}"/>'
            f'<circle cx="42" cy="42" r="{r}" fill="none" stroke="#858489" stroke-width="{sw}" '
            f'stroke-dasharray="{c*pct_value:.1f} {c:.1f}" stroke-linecap="round" transform="rotate(-90 42 42)"/>'
            f'<text x="42" y="47" text-anchor="middle" font-size="15" font-weight="800" fill="#111">'
            f'{pct_value*100:.0f}%</text></svg>')


def donut_html(p_fraud: float) -> str:
    """Red arc = fraud share, green arc = the rest. Fraud % and 'Fraud Risk' in the middle."""
    r, sw, size = 82, 26, 240
    c = 2 * 3.14159265 * r
    fl = c * p_fraud
    sl = c * (1 - p_fraud)
    font = 'font-family="Urbanist, sans-serif"'
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 240 240">'
        f'<circle cx="120" cy="120" r="{r}" fill="none" stroke="#22a45d" stroke-width="{sw}"/>'
        f'<circle cx="120" cy="120" r="{r}" fill="none" stroke="#d33a3d" stroke-width="{sw}" '
        f'stroke-dasharray="{fl:.2f} {c:.2f}" transform="rotate(-90 120 120)"/>'
        f'<text x="120" y="130" text-anchor="middle" {font} font-size="56" font-weight="800" '
        f'fill="#111">{pct(p_fraud)}</text>'
        f'<text x="120" y="158" text-anchor="middle" {font} font-size="20" font-weight="600" '
        f'fill="#c0262d">Fraud Risk</text></svg>')


def verdict_label(p: float):
    if p >= 0.75:
        return "Likely Fraudulent", "red"
    if p >= 0.5:
        return "Possibly Fraudulent", "red"
    if p > 0.25:
        return "Probably Legitimate", "green"
    return "Likely Legitimate", "green"


def factor_card(title: str, items, kind: str):
    """Tinted card with a bullet list (red = risk factors, green = reassuring factors)."""
    if items:
        body = "<ul>" + "".join(f"<li>{H(name)}</li>" for name, _ in items) + "</ul>"
    else:
        body = '<div class="none">Nothing notable in this direction.</div>'
    st.markdown(f'<div class="rf {kind}"><div class="rh">{title}</div>{body}</div>',
                unsafe_allow_html=True)


# ---------- model ----------
@st.cache_resource
def load_model():
    p = Path(__file__).parent / "final_model.joblib"
    if not p.exists():
        return None
    obj = joblib.load(p)
    # final_model.joblib is a dict bundle; the sklearn/imblearn pipeline lives under "pipeline"
    return obj["pipeline"] if isinstance(obj, dict) and "pipeline" in obj else obj


model = load_model()


def _clean(x) -> str:
    """Light text cleaning: strip HTML/URLs, lowercase, collapse whitespace."""
    x = "" if pd.isna(x) else str(x)
    x = re.sub(r"<[^>]+>", " ", x)
    x = re.sub(r"https?://\S+|www\.\S+", " url ", x)
    return re.sub(r"\s+", " ", x).lower().strip()


def _salary(v):
    """'45000-90000' -> (min, max); anything unparseable -> (nan, nan)."""
    nums = re.findall(r"\d+(?:\.\d+)?", str(v).replace(",", ""))
    if len(nums) >= 2:
        return float(nums[0]), float(nums[1])
    return np.nan, np.nan


def prep(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw posting fields into the engineered columns the model was trained on."""
    raw = df.reindex(columns=FIELDS).copy()
    out = pd.DataFrame(index=raw.index)
    for src, dst in [("title", "title_c"), ("company_profile", "profile_c"),
                     ("description", "desc_c"), ("requirements", "req_c"),
                     ("benefits", "ben_c")]:
        out[dst] = raw[src].map(_clean)
    for c in ["department", "employment_type", "required_experience",
              "required_education", "industry", "function"]:
        out[c] = raw[c].fillna("").astype(str).str.strip().replace("", "Not Mentioned")
    # typed text -> known category (case-insensitive), e.g. "full-time" -> "Full-time"
    for c in ["employment_type", "required_experience", "required_education"]:
        out[c] = out[c].map(lambda v: CANON.get(v.lower(), v))
    out["country"] = (raw["location"].fillna("").astype(str)
                      .str.split(",").str[0].str.strip().replace("", "Not Mentioned"))
    mm = raw["salary_range"].map(_salary)
    lo = mm.map(lambda t: t[0])
    hi = mm.map(lambda t: t[1])
    out["salary_listed"] = (~lo.isna()).astype(int)
    out["salary_min_log"] = np.log1p(lo)
    out["salary_max_log"] = np.log1p(hi)
    for c in FLAGS:
        out[c] = pd.to_numeric(raw[c], errors="coerce").fillna(0).astype(int)
    return out


def score(df: pd.DataFrame) -> np.ndarray:
    return model.decision_function(prep(df))


def fraud_prob(s, cutoff):
    """Approximate fraud likelihood from the SVM score (see PROB_SLOPE note at the top)."""
    return 1 / (1 + np.exp(-PROB_SLOPE * (np.asarray(s, dtype=float) - cutoff)))


def friendly(name: str) -> str:
    """Turn a raw model feature name into plain language."""
    if name in FLAG_LABELS:
        return FLAG_LABELS[name]
    if name == "salary_listed":
        return "Salary is listed"
    if name.startswith("salary_"):
        return "Salary amount"
    for col, lab in CAT_LABELS.items():
        if name.startswith(col + "_"):
            val = name[len(col) + 1:]
            return f"{lab} not mentioned" if val == "Not Mentioned" else f"{lab}: {val}"
    return f"Phrase “{name}” in the posting"


def explain(row: pd.DataFrame, n=3, min_abs=0.02):
    """Top reasons pushing toward fraud (up) and toward legit (down), by coef * feature value."""
    try:
        pre, clf = model[:-1], model[-1]
        X = pre.transform(prep(row))
        X = X.toarray()[0] if issparse(X) else np.asarray(X)[0]
        contrib = X * clf.coef_[0]
        names = pre.get_feature_names_out()
        agg = {}
        for i in np.flatnonzero(np.abs(contrib) >= min_abs):
            lab = friendly(names[i].split("__", 1)[-1])
            agg[lab] = agg.get(lab, 0.0) + float(contrib[i])
        up = sorted(((k, v) for k, v in agg.items() if v > 0), key=lambda t: -t[1])[:n]
        down = sorted(((k, -v) for k, v in agg.items() if v < 0), key=lambda t: -t[1])[:n]
        return up, down
    except Exception:
        return [], []


# ---------- state ----------
st.session_state.setdefault("page", "Overview")
st.session_state.setdefault("cutoff", DEFAULT_CUTOFF)
for k, v in FRAUD.items():
    st.session_state.setdefault(f"f_{k}", v)

# keep widget values alive when their page isn't being rendered
for k in ["cutoff"] + [f"f_{k}" for k in FIELDS]:
    st.session_state[k] = st.session_state[k]


def mode_label():
    for name, c in PRESET_MODES.items():
        if abs(st.session_state.cutoff - c) < 1e-9:
            return name
    return f"Custom ({st.session_state.cutoff:+.2f})"


def load_preset(p):
    for k, v in p.items():
        st.session_state[f"f_{k}"] = v


def go(p):
    st.session_state.page = p


# pop-up shown after "Sign in" (st.dialog needs Streamlit 1.37+; older name as fallback)
_dialog = getattr(st, "dialog", None) or getattr(st, "experimental_dialog")


@_dialog("Sign in")
def login_dialog():
    st.success("Log in success!")
    st.write("Welcome to JobGuard. You can now scan job postings.")
    if st.button("Continue", type="primary", use_container_width=True):
        st.session_state.page = "Single Scanner"
        st.rerun()


# ---------- sidebar ----------
with st.sidebar:
    st.markdown('<div class="brand">JobGuard<small>FRAUD TRIAGE</small></div>',
                unsafe_allow_html=True)
    for p in PAGES:
        st.button(f":material/{ICONS[p]}: {p}", key=f"nav_{p}", on_click=go, args=(p,),
                  type="primary" if st.session_state.page == p else "secondary",
                  use_container_width=True)
    st.markdown(f'<div class="sidecard"><div class="t">SVM active</div>'
                f'<div class="d">Linear SVM flags suspicious postings for human review.</div>'
                f'<div class="m">{H(mode_label())}</div></div>', unsafe_allow_html=True)

page = st.session_state.page

if model is None:
    st.error("final_model.joblib not found next to app.py.")
    st.stop()

cutoff = st.session_state.cutoff

# ---------- pages ----------
if page == "Overview":
    st.markdown('<div class="hero"><h1>Job Fraud Detection &amp; Triage</h1>'
                '<div class="sub">A Triage &amp; Decision Support System for Manual Review</div>'
                '<div class="desc">JobGuard helps moderators and hiring teams catch suspicious job postings '
                'before they reach job seekers. Scan one posting or upload a whole CSV, and each ad gets a '
                'risk score and a flag or pass verdict. Flagged ads are held for a human reviewer, who makes '
                'the final call.</div></div>',
                unsafe_allow_html=True)
    b1, b2, _ = st.columns([1.5, 1.5, 3])
    b1.button("SCAN A SINGLE JOB →", type="primary", on_click=go, args=("Single Scanner",),
              use_container_width=True)
    b2.button("UPLOAD CSV BATCH ↗", on_click=go, args=("Batch Scanner",),
              use_container_width=True)
    gap()

    # Two columns: login on the left, "How JobGuard works" on the right.
    # Only SIGN IN does anything; the social buttons are intentionally inert.
    left, right = st.columns(2, gap="large")
    with left:
        with st.form("login_form"):
            st.markdown('<div class="login-h">Welcome</div>'
                        '<div class="login-s">Sign in below to access the triage dashboard.</div>',
                        unsafe_allow_html=True)
            st.text_input("Email Address", key="login_email", placeholder="you@company.com")
            st.text_input("Password", key="login_pw", type="password", placeholder="••••••••")
            signed_in = st.form_submit_button("SIGN IN", type="primary", use_container_width=True)
            st.markdown('<div class="orline">OR</div>', unsafe_allow_html=True)
            st.markdown('<div class="social-row">' + social_btn("FB") + social_btn("Google")
                        + social_btn("Apple") + '</div>', unsafe_allow_html=True)
            st.markdown('<div class="signup">Don\'t have an account? <u>Sign Up</u></div>',
                        unsafe_allow_html=True)
    with right:
        panel("How JobGuard works",
              '<div class="steps stack">'
              '<div class="step"><div class="n">01 SUBMIT</div><div class="h">Add a job posting</div>'
              '<div class="d">Fill in a single posting, or upload a CSV of many at once.</div></div>'
              '<div class="step"><div class="n">02 SCREEN</div><div class="h">Get a risk flag</div>'
              '<div class="d">Each posting is checked for common warning signs of job fraud.</div></div>'
              '<div class="step"><div class="n">03 REVIEW</div><div class="h">Human decision</div>'
              '<div class="d">Flagged ads are held for a moderator. A person makes the final call.</div></div></div>')
    if signed_in:
        login_dialog()

    st.caption("Decision support only. A flag means 'review this', not 'this is fraud'.")

elif page == "Single Scanner":
    header("Single Posting Checker", "Fill in the posting, then run the risk check")
    b1, b2, _ = st.columns([1.2, 1.2, 4])
    b1.button("Legit preset", on_click=load_preset, args=(LEGIT,))
    b2.button("Fraud preset", on_click=load_preset, args=(FRAUD,))
    gap()

    left, right = st.columns(2, gap="large")
    with left:
        st.text_input("Job title", key="f_title")
        st.text_area("Company profile (high signal)", key="f_company_profile", height=100)
        st.text_area("Job description (high signal)", key="f_description", height=140)
        with st.expander("Requirements & benefits"):
            st.text_area("Requirements", key="f_requirements")
            st.text_area("Benefits", key="f_benefits")
    with right:
        a, b = st.columns(2)
        a.text_input("Location", key="f_location")
        b.text_input("Salary range", key="f_salary_range")
        a.text_input("Department", key="f_department")
        b.text_input("Employment type", key="f_employment_type", placeholder="e.g. Full-time")
        a.text_input("Required experience", key="f_required_experience",
                     placeholder="e.g. Mid-Senior level")
        b.text_input("Required education", key="f_required_education",
                     placeholder="e.g. Bachelor's Degree")
        a.text_input("Industry", key="f_industry")
        b.text_input("Function", key="f_function")
        st.checkbox("Telecommuting (Remote)", key="f_telecommuting")
        st.checkbox("Has company logo", key="f_has_company_logo")
        st.checkbox("Screening questions", key="f_has_questions")

    if st.button("⚡ Run fraud risk check", type="primary", use_container_width=True):
        row = pd.DataFrame([{k: st.session_state[f"f_{k}"] for k in FIELDS}])
        up, down = explain(row)
        st.session_state.last_result = dict(
            title=st.session_state.f_title, s=float(score(row)[0]), up=up, down=down)

    if "last_result" in st.session_state:
        r = st.session_state.last_result
        s = r["s"]
        p_fraud = float(fraud_prob(s, cutoff))
        is_flag = s >= cutoff
        gap()

        left, right = st.columns([1, 1.1], gap="medium")

        # ----- Left: Verdict & Probability -----
        with left:
            pill = ('<span class="pill flag">FLAG</span>' if is_flag
                    else '<span class="pill pass">PASS</span>')
            msg = ("Hold this ad and send it to a human reviewer." if is_flag
                   else "Looks legitimate. No review needed.")
            label, lcls = verdict_label(p_fraud)
            body = (f'<div class="vp-h">Verdict &amp; Probability</div>'
                    f'<div class="vp-top"><div class="vp-title">{H(r["title"])}</div>{pill}</div>'
                    f'<div class="vp-msg">{msg}</div>'
                    f'<div class="donutwrap">{donut_html(p_fraud)}</div>'
                    f'<div class="vp-label {lcls}">{label}</div>'
                    f'<div class="vp-sub">Probability of it being a fraud or good job</div>')
            panel("", body,
                  f"Estimate from the SVM score ({s:+.2f} vs cutoff {cutoff:+.2f}), "
                  "not a calibrated probability. A human reviewer makes the final call.")

        # ----- Right: Primary Risk Factors + Reassuring Factors -----
        with right:
            factor_card("Primary Risk Factors" + (" (Flagged)" if is_flag else ""),
                        r["up"], "bad")
            gap()
            factor_card("Reassuring Factors", r["down"], "good")

elif page == "Batch Scanner":
    header("Batch CSV Scanner", "Upload a CSV with the 16-field schema")
    up = st.file_uploader("Upload CSV", type="csv")
    if up:
        df = pd.read_csv(up)
        matched = [c for c in FIELDS if c in df.columns]
        st.write(f"**{up.name}** · {len(df)} postings · {len(matched)}/16 schema matched")
        missing = [c for c in FIELDS if c not in df.columns]
        if missing:
            st.warning(f"Missing columns (treated as blank): {', '.join(missing)}")
        df["risk_score"] = score(df)
        df["fraud_probability"] = fraud_prob(df["risk_score"].values, cutoff).round(4)
        df["verdict"] = np.where(df["risk_score"] >= cutoff, "FLAG", "PASS")
        n, f = len(df), int((df["verdict"] == "FLAG").sum())
        gap()
        c1, c2, c3 = st.columns(3)
        with c1: kpi("Total scanned", f"{n:,}", H(up.name))
        with c2: kpi("Flagged for review", f"{f:,}", f"{f/n:.1%} of postings", dark=True)
        with c3: kpi("Passed automatically", f"{n-f:,}", f"{(n-f)/n:.1%} of postings")
        gap()
        top = df.sort_values("risk_score", ascending=False).head(30)
        rows = ""
        for idx, r in top.iterrows():
            jid = r["job_id"] if "job_id" in df.columns else idx
            logo = ("Yes" if r.get("has_company_logo", 0) in (1, "1", True) else "No") \
                if "has_company_logo" in df.columns else "—"
            pill = ('<span class="pill flag">FLAG</span>' if r["verdict"] == "FLAG"
                    else '<span class="pill pass">PASS</span>')
            rows += (f'<tr><td class="muted">#{H(jid)}</td><td>{H(r.get("title", ""))}</td>'
                     f'<td class="muted">{logo}</td><td>{pct(r["fraud_probability"])}</td>'
                     f'<td>{pill}</td></tr>')
        panel("Highest-risk postings",
              '<table class="tbl"><tr><th>ID</th><th>Job title</th><th>Logo</th><th>Fraud likelihood</th>'
              f'<th>Verdict</th></tr>{rows}</table>',
              f"Showing top {len(top)} of {n:,}. Export for the full list.")
        gap()
        st.download_button("↓ Export screened CSV",
                           df.to_csv(index=False).encode(), "screened.csv", "text/csv")

else:  # Model & About (the original Overview)
    header("Model & About", "Linear SVM decision support for suspicious job postings")

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi("PR-AUC", "0.933", "95% CI 0.897–0.963 · held-out test", dark=True)
    with c2: kpi("Recall", "84.8%", "Fraudulent postings caught")
    with c3: kpi("Precision", "87.9%", "Flags that were fraud")
    with c4: kpi("False-positive rate", "0.60%", "Legit postings flagged")
    gap()

    perf = panel_html("Model performance · held-out test set",
                      bars_html([("PR-AUC", .933, "0.933"), ("Recall", .848, "84.8%"),
                                 ("Precision", .879, "87.9%"), ("FPR", .006, "0.6%")], active=0))
    modes = "".join(
        f'<tr class="{"hl" if abs(cutoff - c) < 1e-9 else ""}"><td>{H(n)}</td>'
        f'<td style="text-align:right">{c:+.2f}</td></tr>'
        for n, c in PRESET_MODES.items())
    op = panel_html("Operating modes",
                    f'<table class="tbl grid"><tr><th>Mode</th><th style="text-align:right">Cutoff</th></tr>{modes}</table>',
                    "The app runs at the Balanced (max_F1) cutoff.")
    rc = panel_html("Recall at default",
                    f'<div class="ringrow"><div><div class="rt">Fraud caught</div>'
                    f'<div class="rs">of fraudulent postings in the test set</div></div>{ring_html(.848)}</div>')
    st.markdown(f'<div class="ma-grid"><div class="ma-left">{perf}</div>'
                f'<div class="ma-right">{op}{rc}</div></div>', unsafe_allow_html=True)
    gap()
    panel("How it works",
          '<div class="steps">'
          '<div class="step"><div class="n">01 INTAKE</div><div class="h">Submit job ad</div>'
          '<div class="d">Single form or bulk CSV with the 16-field schema.</div></div>'
          '<div class="step"><div class="n">02 SCORING</div><div class="h">TF-IDF + Linear SVM</div>'
          '<div class="d">Computes a fraud margin score for each posting.</div></div>'
          '<div class="step"><div class="n">03 TRIAGE</div><div class="h">Human review</div>'
          '<div class="d">Risky ads are held for audit. A person makes the final call.</div></div></div>')
    st.caption("Decision support only. A flag means 'review this', not 'this is fraud'. "
               "Results are dataset-specific associations and need validation on recent, "
               "local postings.")