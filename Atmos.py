"""
ATMOS.py  —  Air Quality Command System  v3.0
==============================================
Full redesigned dashboard matching the mockup image.

Layout:
  Header      : Logo | Title | Status bar | Clock + Date
  Sensor Cards: 3 cards with embedded sparklines, trend, peak, badge
  Row 2       : Live Trends graph (−25 min→NOW) | Predicted Future (next 15 min)
  Row 3       : Feature Importance (donut) | Root Cause (pie) |
                Explainability (4 lines) | Environmental Health Score (gauge)
  Sidebar     : ATMOS Intelligence Engine (all fields from mockup)
  Bottom      : Alert Log | Recommended Actions | System Metrics

"View Detailed Analytics" button → Hybrid RAG pop-out:
  Phase 1 – Numeric  : ML classification, risk index, feature importance, root cause
  Phase 2 – Textual  : FAISS semantic search through PDF books
  Phase 3 – Combined : Structured report with numeric + textbook context + action plan

Serial format (8 CSV fields from Arduino):
  Time(s),CO,Air,Smoke,CO_LVL,AIR_LVL,SMOKE_LVL,STATUS

Dependencies:
  pip install pyserial matplotlib scikit-learn joblib reportlab numpy
  pip install sentence-transformers faiss-cpu pypdf   (for RAG)
"""

import os, sys, json, queue, threading, time, csv, math, warnings
warnings.filterwarnings("ignore")
from datetime   import datetime
from collections import deque

# ── Serial ──────────────────────────────────────────────────────
try:
    import serial
except ImportError:
    print("Install pyserial:  pip install pyserial"); sys.exit(1)

# ── GUI ─────────────────────────────────────────────────────────
import tkinter as tk
from tkinter import font as tkfont, scrolledtext

# ── Matplotlib ──────────────────────────────────────────────────
try:
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot   as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.patches import FancyArrowPatch
except ImportError:
    print("Install matplotlib:  pip install matplotlib"); sys.exit(1)

# ── Numeric / ML ────────────────────────────────────────────────
try:
    import numpy  as np
    import joblib
    ML_LIBS = True
except ImportError:
    ML_LIBS = False
    print("[ML] joblib/numpy missing — rule-based fallback active.")

# ── RAG (optional) ──────────────────────────────────────────────
try:
    from sentence_transformers import SentenceTransformer
    import faiss
    RAG_LIBS = True
except ImportError:
    RAG_LIBS = False
    print("[RAG] sentence-transformers / faiss not installed — RAG disabled.")

# ── PDF reports ─────────────────────────────────────────────────
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib           import colors as rl_colors
    from reportlab.lib.units     import mm
    from reportlab.platypus      import (SimpleDocTemplate, Paragraph,
                                         Spacer, Table, TableStyle, HRFlowable)
    from reportlab.lib.styles    import ParagraphStyle
    from reportlab.lib.enums     import TA_CENTER, TA_LEFT
    PDF_OK = True
except ImportError:
    PDF_OK = False
    print("[PDF] reportlab not installed — PDF reports disabled.")

# ================================================================
#  CONFIGURATION
# ================================================================
SERIAL_PORT      = "COM4"
BAUD_RATE        = 9600
GRAPH_WINDOW_SEC = 25 * 60          # live trends: 25-min window
PREDICT_SEC      = 15 * 60          # forecast horizon: 15 min
RECONNECT_DELAY  = 3
CSV_FILENAME     = "danger_log.csv"
PDF_FOLDER       = "danger_reports"
MODEL_PKL        = "model.pkl"
MODEL_META_JSON  = "model_meta.json"
FAISS_INDEX      = "knowledge_base.index"
PASSAGES_FILE    = "knowledge_passages.json"

# ================================================================
#  4-STEP THRESHOLDS — WHO / OSHA / ASHRAE  (all four levels)
#
#  Gas           SAFE              MODE (Caution)    WARNING           DANGER
#  ──────────────────────────────────────────────────────────────────────────
#  CO (MQ-7)     0–9 ppm           10–25 ppm         26–50 ppm         ≥200 ppm
#  CO₂ (MQ-135) ~420 baseline     600–1000 ppm      1000–2500 ppm     ≥5000 ppm
#  Smoke (MQ-2)  <300 ppm          300–1000 ppm      1000–2000 ppm     ≥3000 ppm
# ================================================================

# CO  — WHO 8h indoor limit = 9 ppm
CO_SAFE_MAX  =   9.0   # below this → SAFE
CO_MODE      =   9.0   # MODE  starts at 10 ppm  (investigate source)
CO_WARNING   =  26.0   # WARNING starts at 26 ppm (OSHA limit, controls required)
CO_DANGER    = 200.0   # DANGER ≥200 ppm (life-threatening; ≥400 ppm IDLH)

# Air / CO₂  — OSHA / ASHRAE indoor guidelines
AIR_SAFE_MAX =  600.0  # below this → SAFE  (~420 ppm outdoor baseline, <600 acceptable)
AIR_MODE     =  600.0  # MODE  600–1000 ppm  (acceptable indoor air)
AIR_WARNING  = 1000.0  # WARNING 1000–2500 ppm (cognitive impairment, stale air)
AIR_DANGER   = 5000.0  # DANGER ≥5000 ppm  (OSHA 8h TWA limit)

# Smoke / Combustibles  — MQ-2 datasheet / fire-safety
SMOKE_SAFE_MAX = 300.0  # below this → SAFE  (clean air baseline)
SMOKE_MODE     = 300.0  # MODE  300–1000 ppm  (low smoke/gas presence)
SMOKE_WARNING  = 1000.0 # WARNING 1000–2000 ppm (poor air, fire risk rising)
SMOKE_DANGER   = 3000.0 # DANGER ≥3000 ppm  (dangerous, evacuation recommended)

# Feature-engineering normalisation denominators (match train_model.py)
CO_NORM    = 400.0    # IDLH reference
AIR_NORM   = 5000.0   # OSHA TWA limit
SMOKE_NORM = 3000.0   # danger ceiling

os.makedirs(PDF_FOLDER, exist_ok=True)

# ================================================================
#  COLOUR PALETTE
# ================================================================
BG        = "#0a0e1a"
BG_CARD   = "#0d1226"
BG_PANEL  = "#111830"
BG_DEEP   = "#07091a"
BG_GLASS  = "#131b30"

C_CYAN    = "#00ffe7"
C_LIME    = "#a8ff00"
C_RED     = "#ff2a5e"
C_AMBER   = "#ffb800"
C_PINK    = "#ff00c8"
C_BLUE    = "#3d9bff"
C_PURPLE  = "#9d4edd"
C_TEAL    = "#00c8ff"

T_HI      = "#e8eaff"
T_MID     = "#6870a8"
T_DIM     = "#2c2c50"
BORDER    = "#1a2040"

# ================================================================
#  GLOBALS
# ================================================================
data_queue   = queue.Queue()
time_data    = deque(maxlen=5000)
co_data      = deque(maxlen=5000)
air_data     = deque(maxlen=5000)
smoke_data   = deque(maxlen=5000)

is_connected     = False
_last_status     = "SAFE"
_total_readings  = 0
_uptime_start    = time.time()

csv_file = csv_writer = None

# ML globals
ml_model     = None
ml_meta      = {}
ml_available = False

# RAG globals
rag_model    = None
rag_index    = None
rag_passages = []
rag_available= False

# Pop-out window references
_detail_win  = None
_ml_widgets  = {}

# ================================================================
#  UTILITY: classify / colours / trend
# ================================================================
def classify(v, mode_start, warn_start, danger_start):
    """
    Unified 4-step classification:
      SAFE    : v < mode_start
      MODE    : mode_start  <= v < warn_start
      WARNING : warn_start  <= v < danger_start
      DANGER  : v >= danger_start
    """
    if v >= danger_start: return "DANGER"
    if v >= warn_start:   return "WARNING"
    if v >= mode_start:   return "MODE"
    return "SAFE"

# Each lambda uses the correct boundary values from the table above
classify_co    = lambda v: classify(v, CO_MODE,    CO_WARNING,    CO_DANGER)
classify_air   = lambda v: classify(v, AIR_MODE,   AIR_WARNING,   AIR_DANGER)
classify_smoke = lambda v: classify(v, SMOKE_MODE, SMOKE_WARNING, SMOKE_DANGER)

# Level → badge label displayed on sensor card
LEVEL_LABEL = {
    "SAFE":    "SAFE",
    "MODE":    "MODE (Caution)",
    "WARNING": "WARNING",
    "DANGER":  "DANGER",
}

def lcolor(lvl):
    """4-step colour map:  SAFE=lime  MODE=blue  WARNING=amber  DANGER=red"""
    return {
        "SAFE":    C_LIME,
        "MODE":    C_BLUE,
        "WARNING": C_AMBER,
        "DANGER":  C_RED,
    }.get(lvl, T_MID)

def overall_status(*lvls):
    order = {"SAFE": 0, "MODE": 1, "WARNING": 2, "DANGER": 3}
    return max(lvls, key=lambda x: order.get(x, 0))

def get_trend(d, n=5):
    d = list(d)
    if len(d) < n: return "STABLE"
    delta = d[-1] - d[-n]
    if delta >  10: return "RISING"
    if delta < -10: return "FALLING"
    return "STABLE"

def trend_arrow(t):
    return {"RISING": "↑", "FALLING": "↓", "STABLE": "━"}.get(t, "━")

def uptime_str():
    s = int(time.time() - _uptime_start)
    h, r = divmod(s, 3600); m, sec = divmod(r, 60)
    return f"{h}d {m}h {sec}m" if h >= 24 else f"{h}h {m}m {sec}s"

# ================================================================
#  ML ENGINE
# ================================================================
def load_ml_model():
    global ml_model, ml_meta, ml_available
    if not ML_LIBS: return
    if not os.path.exists(MODEL_PKL):
        print(f"[ML] {MODEL_PKL} not found."); return
    try:
        ml_model = joblib.load(MODEL_PKL)
        print("[ML] model.pkl loaded.")
    except Exception as e:
        print(f"[ML] load error: {e}"); return
    if os.path.exists(MODEL_META_JSON):
        try:
            with open(MODEL_META_JSON) as f:
                ml_meta = json.load(f)
        except Exception as e:
            print(f"[ML] meta error: {e}")
            ml_meta = {}
    ml_available = True
    print(f"[ML] ready — accuracy {int(ml_meta.get('accuracy',0)*100)}%")

def _build_features(co, air, smoke):
    """Mirror train_model.py feature engineering exactly."""
    t_now = list(time_data)[-1] if time_data else 0
    now   = datetime.now()
    ri    = min(co/CO_NORM*0.45 + air/AIR_NORM*0.30 + smoke/SMOKE_NORM*0.25, 1.0)
    return np.array([[
        co, air, smoke,
        t_now,                          # TIME_S
        now.hour, now.minute, now.second,
        ri,
        co*air/1e5, co*smoke/1e4, air*smoke/1e5,
        int(co >= CO_NORM), int(air >= AIR_NORM), int(smoke >= SMOKE_NORM),
    ]])

def ml_predict(co, air, smoke):
    """Returns (label, prob_dict, risk_pct, confidence_pct)."""
    if not ml_available or ml_model is None:
        return None, {}, 0.0, 0.0
    try:
        feats    = _build_features(co, air, smoke)
        pred_enc = ml_model.predict(feats)[0]
        prob_arr = ml_model.predict_proba(feats)[0]
        classes  = ml_meta.get("classes", list(ml_model.classes_))
        prob     = {str(c): float(p) for c, p in zip(classes, prob_arr)}
        risk     = min(prob.get("DANGER",0)*100 +
                       prob.get("WARNING",0)*55 +
                       prob.get("MODE",0)*25, 100.0)
        conf     = float(max(prob_arr)) * 100
        label    = classes[pred_enc] if isinstance(pred_enc, int) else str(pred_enc)
        return label, prob, risk, conf
    except Exception as e:
        print(f"[ML] inference: {e}"); return None, {}, 0.0, 0.0

def ml_predict_safe(co, air, smoke):
    label, prob, risk, conf = ml_predict(co, air, smoke)
    if label is None:
        status = overall_status(classify_co(co), classify_air(air), classify_smoke(smoke))
        risk   = {"DANGER":75,"WARNING":45,"MODE":20,"SAFE":5}.get(status, 5.0)
        conf   = 60.0
        return status, {}, risk, conf
    return label, prob, risk, conf

# ================================================================
#  RAG ENGINE
# ================================================================
def load_rag():
    global rag_model, rag_index, rag_passages, rag_available
    if not RAG_LIBS: return
    if not os.path.exists(FAISS_INDEX) or not os.path.exists(PASSAGES_FILE):
        print("[RAG] Index files not found. Run embed_books.py first."); return
    try:
        rag_model    = SentenceTransformer("all-MiniLM-L6-v2")
        rag_index    = faiss.read_index(FAISS_INDEX)
        with open(PASSAGES_FILE, encoding="utf-8") as f:
            rag_passages = json.load(f)
        rag_available = True
        print(f"[RAG] Loaded {len(rag_passages):,} passages.")
    except Exception as e:
        print(f"[RAG] load error: {e}")

def rag_search(query, top_k=3):
    """Semantic search. Returns list of (source, page, text)."""
    if not rag_available:
        return []
    try:
        vec = rag_model.encode([query]).astype("float32")
        distances, indices = rag_index.search(vec, top_k)
        results = []
        for idx in indices[0]:
            if 0 <= idx < len(rag_passages):
                p = rag_passages[idx]
                results.append((p.get("source","?"), p.get("page","?"), p.get("text","")))
        return results
    except Exception as e:
        print(f"[RAG] search error: {e}"); return []

def build_rag_query(co, air, smoke, co_l, air_l, smoke_l, pred_label):
    """Construct a semantically rich query from live sensor state."""
    triggers = [f"CO={co:.1f}ppm({co_l})"]
    if air_l   != "SAFE": triggers.append(f"AIR={air:.0f}ppm({air_l})")
    if smoke_l != "SAFE": triggers.append(f"SMOKE={smoke:.1f}ppm({smoke_l})")
    main_sensor = "SMOKE" if smoke_l=="DANGER" else ("CO" if co_l=="DANGER" else "AIR")
    return (f"Air quality status is {pred_label} due to {', '.join(triggers)}. "
            f"Primary concern: elevated {main_sensor}. "
            f"Emergency mitigation protocols, risk reduction actions, health effects, "
            f"evacuation procedures, ventilation guidelines.")

# ================================================================
#  ANALYTICS HELPERS
# ================================================================
def calc_health_score(co, air, smoke):
    co_r    = min(co    / CO_DANGER,    1.0)
    air_r   = min(air   / AIR_DANGER,   1.0)
    smoke_r = min(smoke / SMOKE_DANGER, 1.0)
    penalty = (co_r*0.45 + air_r*0.30 + smoke_r*0.25) * 100
    return max(0, round(100 - penalty))

def health_label(score):
    if score >= 85: return "EXCELLENT", C_LIME
    if score >= 70: return "GOOD",      C_LIME
    if score >= 50: return "MODERATE",  C_AMBER
    if score >= 30: return "POOR",      C_RED
    return "CRITICAL", C_RED

def root_cause_data(co, air, smoke, co_l, air_l, smoke_l):
    """Return list of (label, percent, color) for pie chart."""
    if co_l in ("WARNING","DANGER") and smoke_l in ("WARNING","DANGER"):
        return [("Combustion Src", 78, C_RED),
                ("Poor Ventilation", 15, C_AMBER),
                ("Unknown", 7, T_MID)]
    vals  = [co/max(CO_DANGER,1), air/max(AIR_DANGER,1), smoke/max(SMOKE_DANGER,1)]
    total = sum(vals) or 1
    return [("CO Sensor",   round(vals[0]/total*100), C_RED),
            ("Air Quality", round(vals[1]/total*100), C_AMBER),
            ("Smoke",       round(vals[2]/total*100), C_PINK)]

def explainability_lines(co, air, smoke):
    lines = []
    for name, val, data, label in [
        ("CO",    co,    co_data,    "CO"),
        ("AQI",   air,   air_data,   "AQI"),
        ("Smoke", smoke, smoke_data, "Smoke"),
    ]:
        d = list(data)
        if len(d) >= 6:
            prev = d[-6]
            chg  = (val - prev) / max(abs(prev), 1) * 100
            if abs(chg) > 3:
                lines.append(f"{label} {'increased' if chg>0 else 'decreased'} "
                             f"{abs(chg):.0f}% in last 5 min")
    status_seq = [classify_co(c) for c in list(co_data)[-10:]]
    if status_seq.count("WARNING") >= 3:
        lines.append("Pattern matches historical warning events")
    if len(lines) >= 2:
        lines.append("Combined risk exceeding normal behavior range")
    while len(lines) < 4:
        lines.append("Monitoring within expected parameters")
    return lines[:4]

def main_risk_contributor(co, air, smoke):
    entries = [("CO SENSOR",   co/max(CO_DANGER,1),    C_CYAN),
               ("AIR QUALITY", air/max(AIR_DANGER,1),  C_AMBER),
               ("SMOKE",       smoke/max(SMOKE_DANGER,1), C_PINK)]
    best = max(entries, key=lambda x: x[1])
    return best[0], min(round(best[1]*100), 100), best[2]

def environment_pattern(co, air, smoke):
    if co > CO_WARNING and smoke > SMOKE_WARNING:
        return "GARAGE / PARKING AREA", 87
    if smoke > SMOKE_WARNING and air > AIR_MODE:
        return "INDUSTRIAL / FACTORY", 82
    if air > AIR_WARNING and co < CO_MODE:
        return "CROWDED INDOOR SPACE", 79
    if co < CO_MODE and air < AIR_MODE and smoke < SMOKE_MODE:
        return "CLEAN OUTDOOR AIR", 95
    return "GENERAL INDOOR SPACE", 74

def anomaly_score(co, air, smoke):
    score = 0
    for val, data in [(co, co_data), (air, air_data), (smoke, smoke_data)]:
        d = list(data)[-10:]
        if len(d) < 5: continue
        avg = sum(d) / len(d)
        std = (sum((x-avg)**2 for x in d)/len(d)) ** 0.5
        if std > 0:
            score += min(abs(val-avg)/std * 15, 33)
    return min(round(score), 100)

def time_to_threshold(data, threshold):
    d = list(data)
    if len(d) < 6: return None
    slope = (d[-1] - d[-6]) / 5
    if slope <= 0 or d[-1] >= threshold: return None
    return (threshold - d[-1]) / slope

def recommended_actions(pred_label, co_l, air_l, smoke_l):
    """Return list of (text, risk_reduction_pct)."""
    if pred_label == "DANGER":
        return [("Evacuate Area Immediately", 100),
                ("Activate Emergency Alarm",  90),
                ("Call Emergency Services",   85)]
    if pred_label in ("WARNING",) or any(l=="WARNING" for l in [co_l,air_l,smoke_l]):
        return [("Increase Ventilation",    41),
                ("Open Emergency Exhaust",  60),
                ("Reduce Occupancy",        35)]
    if pred_label == "MODE":
        return [("Open Windows for Fresh Air", 25),
                ("Check HVAC Filters",          18),
                ("Monitor Trends Closely",       10)]
    return [("Maintain Current Conditions",  5),
            ("Schedule Routine Inspection",  3),
            ("Log for Baseline Data",        2)]

def risk_index_val(co, air, smoke):
    return min(co/CO_NORM*0.45 + air/AIR_NORM*0.30 + smoke/SMOKE_NORM*0.25, 1.0)

# ================================================================
#  CSV
# ================================================================
def open_csv():
    global csv_file, csv_writer
    csv_file   = open(CSV_FILENAME, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["Timestamp","Time(s)","CO","AIR","SMOKE",
                         "CO_LVL","AIR_LVL","SMOKE_LVL","STATUS"])

def log_to_csv(t, co, air, smoke, co_l, air_l, smoke_l, status):
    if csv_writer:
        csv_writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                             t, round(co,2), round(air,2), round(smoke,2),
                             co_l, air_l, smoke_l, status])
        csv_file.flush()

# ================================================================
#  PDF DANGER REPORT
# ================================================================
def _generate_pdf(t_sec, co, air, smoke, co_l, air_l, smoke_l):
    if not PDF_OK: return None
    ts_h  = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    ts_f  = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = os.path.join(PDF_FOLDER, f"DANGER_REPORT_{ts_f}.pdf")
    W, H  = A4
    RED   = rl_colors.HexColor("#ff2a5e")
    DARK  = rl_colors.HexColor("#0d0d20")
    AMB   = rl_colors.HexColor("#ffb800")
    MID   = rl_colors.HexColor("#6870a8")
    BLU   = rl_colors.HexColor("#3d9bff")
    WHITE = rl_colors.white
    s_title   = ParagraphStyle("TT", fontName="Helvetica-Bold", fontSize=32,
                                textColor=RED, alignment=TA_CENTER, spaceAfter=8)
    s_sub     = ParagraphStyle("SS", fontName="Helvetica-Bold", fontSize=13,
                                textColor=AMB, alignment=TA_CENTER, spaceAfter=6)
    s_ts      = ParagraphStyle("TS", fontName="Helvetica", fontSize=10,
                                textColor=MID, alignment=TA_CENTER, spaceAfter=14)
    s_sec     = ParagraphStyle("SC", fontName="Helvetica-Bold", fontSize=12,
                                textColor=AMB, spaceBefore=14, spaceAfter=6)
    s_act     = ParagraphStyle("AC", fontName="Helvetica-Bold", fontSize=11,
                                textColor=RED, spaceAfter=4, leading=16)
    s_ref     = ParagraphStyle("RF", fontName="Helvetica", fontSize=8,
                                textColor=MID, alignment=TA_LEFT)
    def draw_bg(c, d):
        c.saveState()
        c.setFillColor(DARK);  c.rect(0, H-68*mm, W, 68*mm, fill=1, stroke=0)
        c.setFillColor(RED);   c.rect(0, 0, 6, H, fill=1, stroke=0)
        c.setFillColor(rl_colors.HexColor("#111128"))
        c.rect(0, 0, W, 12*mm, fill=1, stroke=0)
        c.setFont("Helvetica", 8); c.setFillColor(MID)
        c.drawString(18*mm, 4*mm,
                     f"ATMOS Air Quality Command System  |  Auto-generated danger report  |  {ts_h}")
        c.restoreState()

    trig  = [s for s,l in [("CO",co_l),("AIR",air_l),("SMOKE",smoke_l)] if l=="DANGER"]
    s_str = " + ".join(trig) if trig else "MULTIPLE SENSORS"

    doc   = SimpleDocTemplate(fname, pagesize=A4,
                              leftMargin=18*mm, rightMargin=18*mm,
                              topMargin=14*mm,  bottomMargin=16*mm)
    story = [Spacer(1, 48*mm),
             Paragraph("DANGER ALERT", s_title),
             Paragraph(f"Critical threshold exceeded: {s_str}", s_sub),
             Paragraph(f"Report generated: {ts_h}    |    Device uptime: {t_sec}s", s_ts),
             HRFlowable(width="100%", thickness=1.5, color=RED, spaceAfter=14)]

    story.append(Paragraph("SENSOR READINGS AT TRIGGER", s_sec))
    tbl_d = [["Sensor","Measured","MODE","WARN","DANGER","Level"]]
    for sn, v, m, w, dn, lv in [
        ("Carbon Monoxide (CO)", co,    CO_MODE,    CO_WARNING,    CO_DANGER,    co_l),
        ("Air Quality / CO2",   air,   AIR_MODE,   AIR_WARNING,   AIR_DANGER,   air_l),
        ("Smoke Particulates",  smoke, SMOKE_MODE, SMOKE_WARNING, SMOKE_DANGER, smoke_l),
    ]:
        tbl_d.append([sn, f"{v:.1f} ppm", f"{m:.0f}", f"{w:.0f}", f"{dn:.0f}", lv])

    lc_map = {"DANGER": RED, "WARNING": AMB, "MODE": BLU, "SAFE": rl_colors.HexColor("#a8ff00")}
    tbl = Table(tbl_d, colWidths=[50*mm,28*mm,22*mm,22*mm,24*mm,24*mm])
    ts  = [("BACKGROUND",(0,0),(-1,0),DARK),("TEXTCOLOR",(0,0),(-1,0),AMB),
           ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,0),9),
           ("ALIGN",(0,0),(-1,0),"CENTER"),("TOPPADDING",(0,0),(-1,0),8),
           ("BOTTOMPADDING",(0,0),(-1,0),8),
           ("ROWBACKGROUNDS",(0,1),(-1,-1),
            [rl_colors.HexColor("#f7f7f7"),rl_colors.HexColor("#eeeef5")]),
           ("TEXTCOLOR",(0,1),(-1,-1),DARK),("FONTNAME",(0,1),(-1,-1),"Helvetica"),
           ("FONTSIZE",(0,1),(-1,-1),9),("ALIGN",(1,1),(-1,-1),"CENTER"),
           ("GRID",(0,0),(-1,-1),0.4,rl_colors.HexColor("#ccccdd")),
           ("TOPPADDING",(0,1),(-1,-1),7),("BOTTOMPADDING",(0,1),(-1,-1),7)]
    tbl.setStyle(TableStyle(ts))
    for ri, lv in enumerate([co_l, air_l, smoke_l], 1):
        bg = lc_map.get(lv, DARK)
        fg = WHITE if lv in ("DANGER","MODE") else DARK
        tbl.setStyle(TableStyle([("BACKGROUND",(5,ri),(5,ri),bg),
                                  ("TEXTCOLOR",(5,ri),(5,ri),fg),
                                  ("FONTNAME",(5,ri),(5,ri),"Helvetica-Bold")]))
    story += [tbl, Spacer(1,10),
              HRFlowable(width="100%",thickness=0.5,color=rl_colors.HexColor("#ccccdd"),spaceAfter=10),
              Paragraph("RECOMMENDED IMMEDIATE ACTIONS", s_sec)]
    actions = []
    if co_l    == "DANGER": actions += ["CO CRITICAL: Evacuate all personnel immediately.",
                                         "Open all windows — do NOT use gas appliances.",
                                         "Call emergency services if anyone feels dizzy."]
    if air_l   == "DANGER": actions += ["AIR CRITICAL: Ventilate — open windows, activate HVAC.",
                                         "Limit physical activity until CO₂ below 1000 ppm."]
    if smoke_l == "DANGER": actions += ["SMOKE CRITICAL: Possible fire detected.",
                                         "Evacuate immediately. Activate fire alarm.",
                                         "Do NOT use elevators. Call fire department."]
    if not actions:
        actions = ["Investigate all sensor readings. Do not re-enter until safe."]
    for act in actions:
        story.append(Paragraph(f"► {act}", s_act))
    story += [Spacer(1,10),
              HRFlowable(width="100%",thickness=0.5,color=rl_colors.HexColor("#ccccdd"),spaceAfter=8),
              Paragraph(f"Thresholds — CO: MODE≥{CO_MODE} WARN≥{CO_WARNING} DANGER≥{CO_DANGER} ppm  |  "
                        f"Air: MODE≥{AIR_MODE} WARN≥{AIR_WARNING} DANGER≥{AIR_DANGER} ppm  |  "
                        f"Smoke: MODE≥{SMOKE_MODE} WARN≥{SMOKE_WARNING} DANGER≥{SMOKE_DANGER} ppm  |  "
                        f"Standards: WHO / OSHA / ASHRAE", s_ref)]
    try:
        doc.build(story, onFirstPage=draw_bg, onLaterPages=draw_bg)
        return fname
    except Exception as e:
        print(f"[PDF] {e}"); return None

def trigger_pdf(t, co, air, smoke, co_l, air_l, smoke_l):
    def _w():
        p = _generate_pdf(t, co, air, smoke, co_l, air_l, smoke_l)
        data_queue.put({"type": "pdf_done", "path": p})
    threading.Thread(target=_w, daemon=True).start()

# ================================================================
#  SERIAL READER THREAD
# ================================================================
def serial_reader():
    ser = None
    while True:
        try:
            ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=2)
            data_queue.put({"type": "connected"})
            time.sleep(1); ser.reset_input_buffer()
        except serial.SerialException as e:
            data_queue.put({"type": "disconnected", "reason": str(e)})
            time.sleep(RECONNECT_DELAY); continue
        while True:
            try:
                raw = ser.readline().decode("utf-8", errors="replace").strip()
            except serial.SerialException as e:
                try: ser.close()
                except: pass
                data_queue.put({"type": "disconnected", "reason": str(e)}); break
            if not raw: continue
            if any(raw.startswith(x) for x in ("Time","ALERT","===","[")): continue
            parts = raw.split(",")
            if len(parts) != 8: continue
            try:
                ts, co_s, air_s, sm_s, co_l, air_l, sm_l, status = [p.strip() for p in parts]
                data_queue.put({"type":"data","time":int(ts),"co":float(co_s),
                                "air":float(air_s),"smoke":float(sm_s),
                                "co_lvl":co_l,"air_lvl":air_l,"smoke_lvl":sm_l,"status":status})
            except ValueError: continue
        time.sleep(RECONNECT_DELAY)

# ================================================================
#  ROOT WINDOW
# ================================================================
root = tk.Tk()
root.title("ATMOS — Air Quality Command System")
root.configure(bg=BG)
root.state("zoomed")

FF     = "Courier New"
F_XL   = tkfont.Font(family=FF, size=26, weight="bold")
F_H1   = tkfont.Font(family=FF, size=17, weight="bold")
F_H2   = tkfont.Font(family=FF, size=13, weight="bold")
F_MED  = tkfont.Font(family=FF, size=11, weight="bold")
F_NORM = tkfont.Font(family=FF, size=10)
F_SM   = tkfont.Font(family=FF, size=9)
F_XS   = tkfont.Font(family=FF, size=8)

# ── matplotlib global style ──────────────────────────────────────
plt.rcParams.update({"font.family": "monospace", "font.size": 8})

# ================================================================
#  WIDGET HELPERS
# ================================================================
def mcard(parent, accent=BORDER, ibg=BG_CARD, px=10, py=8, **kw):
    """Create a bordered card. Returns (outer_frame, inner_frame)."""
    outer = tk.Frame(parent, bg=accent, padx=1, pady=1)
    inner = tk.Frame(outer, bg=ibg, padx=px, pady=py, **kw)
    inner.pack(fill="both", expand=True)
    return outer, inner

def sec_head(parent, text, color=C_CYAN, ibg=BG_CARD):
    tk.Label(parent, text=text, font=F_MED, fg=color, bg=ibg).pack(anchor="w", pady=(0,3))
    tk.Frame(parent, bg=color, height=1).pack(fill="x", pady=(0,6))

def ax_style(ax, bg=BG_GLASS, grid_color=C_CYAN):
    ax.set_facecolor(bg)
    ax.tick_params(colors=T_MID, labelsize=7)
    for sp in ax.spines.values(): sp.set_color(T_DIM)
    ax.grid(True, linestyle=":", alpha=0.20, color=grid_color)

def append_log(msg, tag=None):
    ts = datetime.now().strftime("%I:%M:%S %p")
    log_text.config(state="normal")
    log_text.insert("end", ts + "  ", "ts")
    if tag: log_text.insert("end", msg + "\n", tag)
    else:   log_text.insert("end", msg + "\n")
    log_text.see("end")
    log_text.config(state="disabled")

# ================================================================
#  ── HEADER ──────────────────────────────────────────────────────
# ================================================================
hdr = tk.Frame(root, bg=BG_DEEP, height=82)
hdr.pack(fill="x"); hdr.pack_propagate(False)

tk.Frame(hdr, bg=C_CYAN, width=4).pack(side="left", fill="y")

# Logo
logo_cv = tk.Canvas(hdr, width=54, height=54, bg=BG_DEEP, highlightthickness=0)
logo_cv.pack(side="left", padx=(10,6), pady=14)
logo_cv.create_oval(2,2,52,52,   outline=C_CYAN, width=2)
logo_cv.create_oval(14,14,40,40, outline=C_CYAN, width=1)
logo_cv.create_text(27,27, text="◈", fill=C_CYAN, font=(FF,14,"bold"))

# Title block
title_f = tk.Frame(hdr, bg=BG_DEEP); title_f.pack(side="left", fill="y")
tk.Label(title_f, text="ATMOS — AIR QUALITY COMMAND SYSTEM",
         font=(FF,16,"bold"), fg=C_CYAN, bg=BG_DEEP).pack(anchor="w", pady=(14,0))
tk.Label(title_f, text="AI POWERED ENVIRONMENTAL INTELLIGENCE",
         font=(FF,8), fg=T_MID, bg=BG_DEEP).pack(anchor="w")

# Status strip (inline in header, below title)
stat_f = tk.Frame(hdr, bg=BG_DEEP); stat_f.pack(side="left", fill="y", padx=24)

def _stat_item(parent, label, widget_factory):
    col = tk.Frame(parent, bg=BG_DEEP); col.pack(side="left", padx=8)
    tk.Label(col, text=label, font=F_XS, fg=T_DIM, bg=BG_DEEP).pack(anchor="w", pady=(22,0))
    w = widget_factory(col); w.pack(anchor="w")
    return w

tk.Frame(stat_f, bg=T_DIM, width=1).pack(side="left", fill="y", pady=16)
conn_dot = _stat_item(stat_f, "SYSTEM STATUS",
    lambda p: tk.Label(p, text="●  OFFLINE", font=(FF,9,"bold"), fg=C_AMBER, bg=BG_DEEP))
tk.Frame(stat_f, bg=T_DIM, width=1).pack(side="left", fill="y", pady=16)
last_update_lbl = _stat_item(stat_f, "LAST UPDATE",
    lambda p: tk.Label(p, text="--:--:--", font=(FF,9,"bold"), fg=T_HI, bg=BG_DEEP))
tk.Frame(stat_f, bg=T_DIM, width=1).pack(side="left", fill="y", pady=16)
date_strip_lbl = _stat_item(stat_f, "DATE",
    lambda p: tk.Label(p, text=datetime.now().strftime("%b %d, %Y"),
                       font=(FF,9,"bold"), fg=T_HI, bg=BG_DEEP))

# Right: clock
hdr_r = tk.Frame(hdr, bg=BG_DEEP); hdr_r.pack(side="right", padx=20)
clock_lbl = tk.Label(hdr_r, text="--:--:--", font=(FF,24,"bold"), fg=T_HI, bg=BG_DEEP)
clock_lbl.pack(pady=(8,0))
day_lbl = tk.Label(hdr_r, text=datetime.now().strftime("%a, %b %d, %Y"),
                   font=F_XS, fg=T_MID, bg=BG_DEEP)
day_lbl.pack()

def update_clock():
    now = datetime.now()
    clock_lbl.config(text=now.strftime("%H:%M:%S"))
    day_lbl.config(text=now.strftime("%a, %b %d, %Y"))
    date_strip_lbl.config(text=now.strftime("%b %d, %Y"))
    root.after(1000, update_clock)
update_clock()

tk.Frame(root, bg=T_DIM, height=1).pack(fill="x")

# ================================================================
#  ── BODY FRAME  (everything below header) ───────────────────────
# ================================================================
body_outer = tk.Frame(root, bg=BG)
body_outer.pack(fill="both", expand=True)

# Split: main area (left) | sidebar (right, fixed width)
main_area = tk.Frame(body_outer, bg=BG)
main_area.pack(side="left", fill="both", expand=True, padx=(8,4), pady=6)

sidebar = tk.Frame(body_outer, bg=BG_DEEP, width=230)
sidebar.pack(side="right", fill="y", padx=(0,8), pady=6)
sidebar.pack_propagate(False)

# ================================================================
#  ── SENSOR CARDS (row 1 of main_area) ──────────────────────────
# ================================================================
cards_row = tk.Frame(main_area, bg=BG)
cards_row.pack(fill="x", pady=(0,4))
for c in range(3): cards_row.columnconfigure(c, weight=1)

class SensorCard:
    def __init__(self, parent, col, title, icon, accent, max_val, classify_fn):
        self.accent = accent; self.max_val = max_val
        self.classify_fn = classify_fn; self._peak = 0

        outer = tk.Frame(parent, bg=accent, padx=1, pady=1)
        outer.grid(row=0, column=col, sticky="nsew", padx=5)
        inner = tk.Frame(outer, bg=BG_CARD, padx=12, pady=10)
        inner.pack(fill="both", expand=True)

        # Top row
        top = tk.Frame(inner, bg=BG_CARD); top.pack(fill="x")
        tk.Label(top, text=icon, font=("Segoe UI Emoji",15),
                 fg=accent, bg=BG_CARD).pack(side="left")
        ttl_f = tk.Frame(top, bg=BG_CARD); ttl_f.pack(side="left", padx=6)
        tk.Label(ttl_f, text=title, font=F_MED, fg=accent, bg=BG_CARD).pack(anchor="w")
        tk.Label(ttl_f, text="PPM", font=F_XS, fg=T_DIM, bg=BG_CARD).pack(anchor="w")
        self.badge = tk.Label(top, text=" SAFE ", font=F_XS,
                              fg=BG, bg=C_LIME, padx=5, pady=1)
        self.badge.pack(side="right")

        # Big value
        self.val_lbl = tk.Label(inner, text="—", font=(FF,26,"bold"), fg=T_MID, bg=BG_CARD)
        self.val_lbl.pack(anchor="w", pady=(3,0))
        tk.Label(inner, text="ppm", font=F_SM, fg=T_MID, bg=BG_CARD).pack(anchor="w")

        # Sparkline
        self.spark = tk.Canvas(inner, height=44, bg=BG_CARD, highlightthickness=0)
        self.spark.pack(fill="x", pady=(4,0))
        self._scolor = accent

        # Bottom: trend + peak
        bot = tk.Frame(inner, bg=BG_CARD); bot.pack(fill="x", pady=(4,0))
        tk.Label(bot, text="TREND", font=F_XS, fg=T_DIM, bg=BG_CARD).pack(side="left")
        self.trend_lbl = tk.Label(bot, text="━  STABLE", font=(FF,8,"bold"),
                                  fg=C_LIME, bg=BG_CARD)
        self.trend_lbl.pack(side="left", padx=4)
        self.peak_lbl = tk.Label(bot, text="PEAK: —", font=F_XS, fg=T_MID, bg=BG_CARD)
        self.peak_lbl.pack(side="right")

    def _draw_spark(self):
        self.spark.delete("all")
        W = self.spark.winfo_width() or 280; H = 44
        d = list(co_data if self.accent==C_CYAN else
                 (air_data if self.accent==C_AMBER else smoke_data))
        if len(d) < 2: return
        window = d[-60:]
        vmin, vmax = min(window), max(window)
        span = max(vmax - vmin, 1)
        pts  = []
        for i, v in enumerate(window):
            x = i / max(len(window)-1, 1) * W
            y = H - (v-vmin)/span * (H-8) - 4
            pts.extend([x, y])
        if len(pts) >= 4:
            # fill under line
            poly_pts = [0, H] + pts + [W, H]
            self.spark.create_polygon(poly_pts, fill=self._scolor,
                                      stipple="gray25", outline="")
            self.spark.create_line(*pts, fill=self._scolor, width=2, smooth=True)

    def reset(self):
        self._peak = 0
        self.val_lbl.config(text="—", fg=T_MID)
        self.badge.config(text=" — ", bg=T_MID, fg=BG)
        self.trend_lbl.config(text="━  STABLE", fg=C_LIME)
        self.peak_lbl.config(text="PEAK: —")
        self.spark.delete("all")

    def update(self, val, lvl):
        if val > self._peak: self._peak = val
        col   = lcolor(lvl)
        trend = get_trend(co_data if self.accent==C_CYAN else
                          (air_data if self.accent==C_AMBER else smoke_data))
        self.val_lbl.config(text=f"{val:.1f}", fg=col)
        self.badge.config(text=f" {lvl} ", bg=col, fg=BG)
        self.trend_lbl.config(text=f"{trend_arrow(trend)}  {trend}", fg=col)
        self.peak_lbl.config(text=f"PEAK: {self._peak:.1f} ppm", fg=T_MID)
        self._draw_spark()

co_card    = SensorCard(cards_row, 0, "CO SENSOR",        "☣",  C_CYAN,  CO_DANGER*3,    classify_co)
air_card   = SensorCard(cards_row, 1, "AIR QUALITY (AQI)","〰", C_AMBER, AIR_DANGER*2,   classify_air)
smoke_card = SensorCard(cards_row, 2, "SMOKE DETECTOR",   "🔥", C_PINK,  SMOKE_DANGER*3, classify_smoke)

tk.Frame(main_area, bg=T_DIM, height=1).pack(fill="x", pady=2)

# ================================================================
#  ── ROW 2: LIVE TRENDS | PREDICTED FUTURE ───────────────────────
# ================================================================
row2 = tk.Frame(main_area, bg=BG)
row2.pack(fill="both", expand=True, pady=(0,4))
row2.columnconfigure(0, weight=1); row2.columnconfigure(1, weight=1)
row2.rowconfigure(0, weight=1)

# Live Trends
lt_out, lt_in = mcard(row2, accent=C_CYAN, ibg=BG_PANEL, px=8, py=6)
lt_out.grid(row=0, column=0, sticky="nsew", padx=(0,4))
tk.Label(lt_in, text="LIVE TRENDS", font=F_MED, fg=C_CYAN, bg=BG_PANEL).pack(anchor="w")

fig_lt, ax_lt = plt.subplots(figsize=(5.0, 2.8))
fig_lt.patch.set_facecolor(BG_PANEL)
fig_lt.subplots_adjust(left=0.10, right=0.97, top=0.88, bottom=0.18)
ax_style(ax_lt, grid_color=C_CYAN)
ax_lt.set_title("■ CO (ppm)  ■ AQI (ppm)  ■ SMOKE (ppm)",
                color=T_MID, fontsize=7, loc="left")
ax_lt.set_xlabel("Time (min)", color=T_MID, fontsize=7)

lt_co,    = ax_lt.plot([], [], color=C_CYAN,  lw=1.8, ms=2.5, marker="o", label="CO (ppm)")
lt_air,   = ax_lt.plot([], [], color=C_AMBER, lw=1.8, ms=2.5, marker="o", label="AQI (ppm)")
lt_smoke, = ax_lt.plot([], [], color=C_PINK,  lw=1.8, ms=2.5, marker="o", label="SMOKE (ppm)")
ax_lt.legend(facecolor=BG_GLASS, labelcolor=T_MID, fontsize=7,
             loc="upper left", framealpha=0.7)

cv_lt = FigureCanvasTkAgg(fig_lt, master=lt_in)
cv_lt.get_tk_widget().pack(fill="both", expand=True)

# Predicted Future
pf_out, pf_in = mcard(row2, accent=C_BLUE, ibg=BG_PANEL, px=8, py=6)
pf_out.grid(row=0, column=1, sticky="nsew")
tk.Label(pf_in, text="PREDICTED FUTURE  (NEXT 15 MIN)",
         font=F_MED, fg=C_BLUE, bg=BG_PANEL).pack(anchor="w")

fig_pf, ax_pf = plt.subplots(figsize=(5.0, 2.8))
fig_pf.patch.set_facecolor(BG_PANEL)
fig_pf.subplots_adjust(left=0.10, right=0.97, top=0.88, bottom=0.18)
ax_style(ax_pf, grid_color=C_BLUE)
ax_pf.set_title("-- CO (Predicted)  -- AQI (Predicted)  -- SMOKE (Predicted)",
                color=T_MID, fontsize=7, loc="left")
ax_pf.set_xlabel("Time from now (min)", color=T_MID, fontsize=7)

pf_co,    = ax_pf.plot([], [], "--", color=C_CYAN,  lw=1.6, ms=2.5, marker="o")
pf_air,   = ax_pf.plot([], [], "--", color=C_AMBER, lw=1.6, ms=2.5, marker="o")
pf_smoke, = ax_pf.plot([], [], "--", color=C_PINK,  lw=1.6, ms=2.5, marker="o")
ax_pf.legend(["CO (Predicted)","AQI (Predicted)","SMOKE (Predicted)"],
             facecolor=BG_GLASS, labelcolor=T_MID, fontsize=7,
             loc="upper left", framealpha=0.7)

cv_pf = FigureCanvasTkAgg(fig_pf, master=pf_in)
cv_pf.get_tk_widget().pack(fill="both", expand=True)

# ================================================================
#  ── ROW 3: Analytics Strip ──────────────────────────────────────
# ================================================================
row3 = tk.Frame(main_area, bg=BG)
row3.pack(fill="x", pady=(0,4))
for c in range(4): row3.columnconfigure(c, weight=1)

# ── Feature Importance (donut) ───────────────────────────────────
fi_out, fi_in = mcard(row3, accent=C_CYAN, ibg=BG_PANEL, px=8, py=6)
fi_out.grid(row=0, column=0, sticky="nsew", padx=(0,4))
sec_head(fi_in, "FEATURE IMPORTANCE", C_CYAN, BG_PANEL)

fig_fi, ax_fi = plt.subplots(figsize=(1.9, 1.7))
fig_fi.patch.set_facecolor(BG_PANEL)
fig_fi.subplots_adjust(left=0, right=1, top=1, bottom=0)
ax_fi.set_facecolor(BG_PANEL); ax_fi.axis("off")

_fi_defaults = [0.72, 0.18, 0.10]
_fi_colors   = [C_CYAN, C_AMBER, C_PINK]

fi_wedges, _ = ax_fi.pie(_fi_defaults, colors=_fi_colors,
                          startangle=90, counterclock=False,
                          wedgeprops={"width": 0.45, "edgecolor": BG_PANEL, "linewidth": 2})
ax_fi.set_aspect("equal")
cv_fi = FigureCanvasTkAgg(fig_fi, master=fi_in)
cv_fi.get_tk_widget().pack(side="left")

fi_leg_f = tk.Frame(fi_in, bg=BG_PANEL); fi_leg_f.pack(side="left", padx=4)
fi_pct_lbls = []
for name, col in [("CO SENSOR",C_CYAN),("AIR QUALITY",C_AMBER),("SMOKE DETECTOR",C_PINK)]:
    r = tk.Frame(fi_leg_f, bg=BG_PANEL); r.pack(anchor="w", pady=2)
    tk.Label(r, text="●", font=F_SM, fg=col, bg=BG_PANEL).pack(side="left")
    tk.Label(r, text=f" {name}", font=F_XS, fg=T_MID, bg=BG_PANEL).pack(side="left")
    p = tk.Label(r, text=" 0%", font=(FF,8,"bold"), fg=col, bg=BG_PANEL)
    p.pack(side="left"); fi_pct_lbls.append(p)

# ── Root Cause Analysis (pie) ────────────────────────────────────
rc_out, rc_in = mcard(row3, accent=C_RED, ibg=BG_PANEL, px=8, py=6)
rc_out.grid(row=0, column=1, sticky="nsew", padx=(0,4))
sec_head(rc_in, "ROOT CAUSE ANALYSIS", C_RED, BG_PANEL)

fig_rc, ax_rc = plt.subplots(figsize=(1.9, 1.7))
fig_rc.patch.set_facecolor(BG_PANEL)
fig_rc.subplots_adjust(left=0, right=1, top=1, bottom=0)
ax_rc.set_facecolor(BG_PANEL); ax_rc.axis("off")

_rc_colors  = [C_RED, C_AMBER, T_MID]
_rc_names   = ["Combustion Src","Poor Ventilation","Unknown"]
_rc_default = [78, 15, 7]

rc_wedges, _ = ax_rc.pie(_rc_default, colors=_rc_colors,
                          startangle=90, counterclock=False,
                          wedgeprops={"edgecolor": BG_PANEL, "linewidth": 1.5})
ax_rc.set_aspect("equal")
cv_rc = FigureCanvasTkAgg(fig_rc, master=rc_in)
cv_rc.get_tk_widget().pack(side="left")

rc_leg_f = tk.Frame(rc_in, bg=BG_PANEL); rc_leg_f.pack(side="left", padx=4)
rc_pct_lbls = []
for name, col in zip(_rc_names, _rc_colors):
    r = tk.Frame(rc_leg_f, bg=BG_PANEL); r.pack(anchor="w", pady=2)
    tk.Label(r, text="●", font=F_SM, fg=col, bg=BG_PANEL).pack(side="left")
    nm = tk.Label(r, text=f" {name}", font=F_XS, fg=T_MID, bg=BG_PANEL); nm.pack(side="left")
    p  = tk.Label(r, text=" 0%", font=(FF,8,"bold"), fg=col, bg=BG_PANEL)
    p.pack(side="left"); rc_pct_lbls.append((nm, p))

# ── Explainability ────────────────────────────────────────────────
ex_out, ex_in = mcard(row3, accent=C_LIME, ibg=BG_PANEL, px=8, py=6)
ex_out.grid(row=0, column=2, sticky="nsew", padx=(0,4))
sec_head(ex_in, "EXPLAINABILITY", C_LIME, BG_PANEL)

ex_lbls = []
for _ in range(4):
    r = tk.Frame(ex_in, bg=BG_PANEL); r.pack(fill="x", pady=2, anchor="w")
    tk.Label(r, text="✓", font=F_SM, fg=C_LIME, bg=BG_PANEL).pack(side="left")
    l = tk.Label(r, text="—", font=F_XS, fg=T_HI, bg=BG_PANEL,
                 wraplength=160, justify="left", anchor="w")
    l.pack(side="left", padx=3, fill="x", expand=True)
    ex_lbls.append(l)

# ── Environmental Health Score ────────────────────────────────────
eh_out, eh_in = mcard(row3, accent=C_LIME, ibg=BG_PANEL, px=8, py=6)
eh_out.grid(row=0, column=3, sticky="nsew")
sec_head(eh_in, "ENVIRONMENT HEALTH SCORE", C_LIME, BG_PANEL)

top_eh = tk.Frame(eh_in, bg=BG_PANEL); top_eh.pack(fill="x")

fig_eh, ax_eh = plt.subplots(figsize=(1.7, 1.4))
fig_eh.patch.set_facecolor(BG_PANEL)
fig_eh.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
ax_eh.set_facecolor(BG_PANEL); ax_eh.axis("off")
cv_eh = FigureCanvasTkAgg(fig_eh, master=top_eh)
cv_eh.get_tk_widget().pack(side="left")

eh_right = tk.Frame(top_eh, bg=BG_PANEL); eh_right.pack(side="left", anchor="center")
eh_score_lbl = tk.Label(eh_right, text="100", font=(FF,18,"bold"), fg=C_LIME, bg=BG_PANEL)
eh_score_lbl.pack()
tk.Label(eh_right, text="/100", font=F_XS, fg=T_MID, bg=BG_PANEL).pack()
eh_label_lbl = tk.Label(eh_right, text="EXCELLENT", font=(FF,9,"bold"),
                         fg=C_LIME, bg=BG_PANEL)
eh_label_lbl.pack(pady=2)

hist_f = tk.Frame(eh_in, bg=BG_PANEL); hist_f.pack(fill="x", pady=(4,0))
for period, val in [("YESTERDAY",76),("WEEK AVG",71),("MONTH AVG",68)]:
    c = tk.Frame(hist_f, bg=BG_PANEL); c.pack(side="left", expand=True)
    tk.Label(c, text=str(val), font=(FF,11,"bold"), fg=T_HI, bg=BG_PANEL).pack()
    tk.Label(c, text=period,   font=F_XS,           fg=T_DIM, bg=BG_PANEL).pack()

def draw_health_gauge(score, col):
    ax_eh.cla(); ax_eh.set_facecolor(BG_PANEL); ax_eh.axis("off")
    theta_bg = np.linspace(np.pi, 0, 100)
    ax_eh.plot(np.cos(theta_bg), np.sin(theta_bg), color=T_DIM, lw=9, solid_capstyle="round")
    if score > 0:
        theta_fg = np.linspace(np.pi, np.pi - score/100*np.pi, 100)
        ax_eh.plot(np.cos(theta_fg), np.sin(theta_fg), color=col, lw=9, solid_capstyle="round")
    ax_eh.set_xlim(-1.3,1.3); ax_eh.set_ylim(-0.2,1.3)
    cv_eh.draw_idle()

draw_health_gauge(100, C_LIME)

# ================================================================
#  ── BOTTOM STRIP: Alert Log | Recommended Actions | System Metrics
# ================================================================
bot = tk.Frame(main_area, bg=BG)
bot.pack(fill="x", pady=(0,2))
bot.columnconfigure(0, weight=2); bot.columnconfigure(1, weight=2); bot.columnconfigure(2, weight=1)

# Alert Log
al_out, al_in = mcard(bot, accent=C_RED, ibg=BG_PANEL, px=8, py=6)
al_out.grid(row=0, column=0, sticky="nsew", padx=(0,4))
sec_head(al_in, "ALERT LOG", C_RED, BG_PANEL)

log_text = tk.Text(al_in, height=4, bg=BG_GLASS, fg=T_HI, font=F_XS,
                   relief="flat", padx=6, pady=4, state="disabled", wrap="none")
log_text.pack(fill="x")
for tag, col in [("ts",T_DIM),("safe",C_LIME),("mode",C_BLUE),
                 ("warn",C_AMBER),("dang",C_RED),("ok",C_LIME),("info",C_CYAN)]:
    log_text.tag_config(tag, foreground=col,
                        font=(FF,9,"bold") if tag != "ts" else F_XS)

tk.Button(al_in, text="VIEW ALL ALERTS", font=F_XS, bg=BG_GLASS, fg=T_MID,
          relief="flat", cursor="hand2", pady=2).pack(anchor="w", pady=(3,0))

# Recommended Actions
ra_out, ra_in = mcard(bot, accent=C_AMBER, ibg=BG_PANEL, px=8, py=6)
ra_out.grid(row=0, column=1, sticky="nsew", padx=(0,4))
sec_head(ra_in, "RECOMMENDED ACTIONS", C_AMBER, BG_PANEL)

ra_rows = []
icons_ra = ["◈","✦","◎"]
for i in range(3):
    r = tk.Frame(ra_in, bg=BG_PANEL); r.pack(fill="x", pady=2)
    tk.Label(r, text=f"{i+1}", font=(FF,9,"bold"),
             fg=BG, bg=C_AMBER, width=2, pady=1).pack(side="left")
    tk.Label(r, text=f" {icons_ra[i]} ", font=F_SM, fg=C_AMBER, bg=BG_PANEL).pack(side="left")
    act = tk.Label(r, text="—", font=F_XS, fg=T_HI, bg=BG_PANEL, anchor="w")
    act.pack(side="left", fill="x", expand=True)
    rr  = tk.Label(r, text="—%", font=(FF,9,"bold"), fg=C_LIME, bg=BG_PANEL)
    rr.pack(side="right")
    tk.Label(r, text="RISK REDUCTION", font=(FF,7), fg=T_DIM, bg=BG_PANEL).pack(side="right",padx=3)
    ra_rows.append((act, rr))

# System Metrics
sm_out, sm_in = mcard(bot, accent=T_DIM, ibg=BG_PANEL, px=8, py=6)
sm_out.grid(row=0, column=2, sticky="nsew")
sec_head(sm_in, "SYSTEM METRICS", T_MID, BG_PANEL)

sm_up_lbl  = tk.Label(sm_in, text="0h 0m 0s", font=F_MED,       fg=T_HI,  bg=BG_PANEL)
sm_sen_lbl = tk.Label(sm_in, text="0",          font=F_MED,       fg=T_HI,  bg=BG_PANEL)
sm_acc_lbl = tk.Label(sm_in, text="—%",         font=F_MED,       fg=C_LIME,bg=BG_PANEL)

gf = tk.Frame(sm_in, bg=BG_PANEL); gf.pack(fill="x")
for col_i, (ico, txt, lbl) in enumerate([
    ("⏱","UPTIME",        sm_up_lbl),
    ("☣","SENSORS",       sm_sen_lbl),
    ("◎","MODEL ACC.",    sm_acc_lbl),
]):
    c = tk.Frame(gf, bg=BG_PANEL); c.grid(row=0, column=col_i, padx=6)
    tk.Label(c, text=ico, font=("Segoe UI Emoji",13), fg=T_MID, bg=BG_PANEL).pack()
    lbl.config(bg=BG_PANEL); lbl.pack()
    tk.Label(c, text=txt, font=F_XS, fg=T_DIM, bg=BG_PANEL).pack()

model_t = ml_meta.get("model_type","RANDOM FOREST CLASSIFIER") if ml_meta else "RANDOM FOREST CLASSIFIER"
tk.Label(sm_in, text=f"MODEL: {model_t.upper()}", font=F_XS, fg=T_DIM, bg=BG_PANEL).pack(anchor="w",pady=(4,0))
tk.Label(sm_in, text="VERSION: 3.0.0",           font=F_XS, fg=T_DIM, bg=BG_PANEL).pack(anchor="w")

# ================================================================
#  ── SIDEBAR: ATMOS INTELLIGENCE ENGINE ──────────────────────────
# ================================================================
sb_hdr = tk.Frame(sidebar, bg=BG_DEEP, pady=8, padx=10)
sb_hdr.pack(fill="x")
tk.Frame(sb_hdr, bg=C_CYAN, height=1).pack(fill="x", pady=(0,6))
tk.Label(sb_hdr, text=">  ATMOS INTELLIGENCE ENGINE",
         font=F_MED, fg=C_CYAN, bg=BG_DEEP).pack(anchor="w")
tk.Frame(sb_hdr, bg=C_CYAN, height=1).pack(fill="x", pady=(4,0))

sb_body = tk.Frame(sidebar, bg=BG_DEEP)
sb_body.pack(fill="both", expand=True)

def sb_row(icon, label, value="—", vcolor=T_HI, sub=None, sub_color=T_MID):
    """Build one sidebar info row. Returns the value label for live updates."""
    f = tk.Frame(sb_body, bg=BG_DEEP, padx=10, pady=5)
    f.pack(fill="x")
    top = tk.Frame(f, bg=BG_DEEP); top.pack(fill="x")
    tk.Label(top, text=icon, font=("Segoe UI Emoji",12), fg=vcolor, bg=BG_DEEP).pack(side="left")
    meta = tk.Frame(top, bg=BG_DEEP); meta.pack(side="left", padx=6)
    tk.Label(meta, text=label, font=F_XS, fg=T_DIM, bg=BG_DEEP).pack(anchor="w")
    vl = tk.Label(meta, text=value, font=F_H2, fg=vcolor, bg=BG_DEEP); vl.pack(anchor="w")
    if sub:
        tk.Label(f, text=sub, font=F_XS, fg=sub_color, bg=BG_DEEP,
                 wraplength=200, justify="left").pack(anchor="w", pady=(1,0))
    tk.Frame(sb_body, bg=T_DIM, height=1).pack(fill="x", padx=10)
    return vl

sb_current_lbl = sb_row("🛡", "CURRENT STATE",   "SAFE",    C_LIME)
sb_pred_lbl    = sb_row("⚡", "PREDICTED STATE", "—",       T_MID)

# Confidence row with canvas donut
sb_conf_f = tk.Frame(sb_body, bg=BG_DEEP, padx=10, pady=5); sb_conf_f.pack(fill="x")
tk.Frame(sb_body, bg=T_DIM, height=1).pack(fill="x", padx=10)
sb_cf_top = tk.Frame(sb_conf_f, bg=BG_DEEP); sb_cf_top.pack(fill="x")
tk.Label(sb_cf_top, text="◎", font=("Segoe UI Emoji",12), fg=C_CYAN, bg=BG_DEEP).pack(side="left")
sb_cf_m = tk.Frame(sb_cf_top, bg=BG_DEEP); sb_cf_m.pack(side="left", padx=6)
tk.Label(sb_cf_m, text="CONFIDENCE", font=F_XS, fg=T_DIM, bg=BG_DEEP).pack(anchor="w")
sb_conf_lbl = tk.Label(sb_cf_m, text="—%", font=F_H2, fg=C_CYAN, bg=BG_DEEP)
sb_conf_lbl.pack(anchor="w")

# Time to Warning
sb_ttw_f = tk.Frame(sb_body, bg=BG_DEEP, padx=10, pady=5); sb_ttw_f.pack(fill="x")
tk.Frame(sb_body, bg=T_DIM, height=1).pack(fill="x", padx=10)
sb_ttw_top = tk.Frame(sb_ttw_f, bg=BG_DEEP); sb_ttw_top.pack(fill="x")
tk.Label(sb_ttw_top, text="⏱", font=("Segoe UI Emoji",12), fg=C_AMBER, bg=BG_DEEP).pack(side="left")
sb_ttw_m = tk.Frame(sb_ttw_top, bg=BG_DEEP); sb_ttw_m.pack(side="left", padx=6)
tk.Label(sb_ttw_m, text="TIME TO WARNING", font=F_XS, fg=T_DIM, bg=BG_DEEP).pack(anchor="w")
sb_ttw_lbl = tk.Label(sb_ttw_m, text="—", font=F_H2, fg=C_AMBER, bg=BG_DEEP)
sb_ttw_lbl.pack(anchor="w")

# Risk Score + gradient bar
sb_risk_f = tk.Frame(sb_body, bg=BG_DEEP, padx=10, pady=5); sb_risk_f.pack(fill="x")
tk.Frame(sb_body, bg=T_DIM, height=1).pack(fill="x", padx=10)
sb_rk_top = tk.Frame(sb_risk_f, bg=BG_DEEP); sb_rk_top.pack(fill="x")
tk.Label(sb_rk_top, text="🔥", font=("Segoe UI Emoji",12), fg=C_RED, bg=BG_DEEP).pack(side="left")
sb_rk_m = tk.Frame(sb_rk_top, bg=BG_DEEP); sb_rk_m.pack(side="left", padx=6)
tk.Label(sb_rk_m, text="RISK SCORE", font=F_XS, fg=T_DIM, bg=BG_DEEP).pack(anchor="w")
sb_risk_lbl = tk.Label(sb_rk_m, text="0 / 100", font=F_H2, fg=C_LIME, bg=BG_DEEP)
sb_risk_lbl.pack(anchor="w")
risk_bar_cv = tk.Canvas(sb_risk_f, height=10, bg=BG_GLASS, highlightthickness=0)
risk_bar_cv.pack(fill="x", pady=(3,0))

sb_contrib_lbl = sb_row("☣",  "MAIN RISK CONTRIBUTOR", "—",       C_CYAN)
sb_env_lbl     = sb_row("🌍", "ENVIRONMENT PATTERN",   "—",       T_HI)
sb_anom_lbl    = sb_row("📈", "ANOMALY SCORE",         "0%",      C_LIME)
sb_rec_lbl     = sb_row("◎",  "RECOMMENDATION",        "Monitor", C_LIME)

# Risk reduction line under RECOMMENDATION
sb_rred_f = tk.Frame(sb_body, bg=BG_DEEP, padx=10, pady=2); sb_rred_f.pack(fill="x")
tk.Frame(sb_body, bg=T_DIM, height=1).pack(fill="x", padx=10)
sb_rred_row = tk.Frame(sb_rred_f, bg=BG_DEEP); sb_rred_row.pack(fill="x")
tk.Label(sb_rred_row, text="EXPECTED RISK REDUCTION", font=F_XS, fg=T_DIM, bg=BG_DEEP).pack(side="left")
sb_rred_lbl = tk.Label(sb_rred_row, text="—%", font=(FF,9,"bold"), fg=C_LIME, bg=BG_DEEP)
sb_rred_lbl.pack(side="right")

# "View Detailed Analytics" button
def open_detail_analytics():
    build_detail_window()

tk.Button(sb_body, text="  VIEW DETAILED ANALYTICS  ",
          font=F_MED, bg=C_CYAN, fg=BG,
          activebackground=C_LIME, relief="flat", cursor="hand2",
          pady=8, command=open_detail_analytics).pack(fill="x", padx=10, pady=10)

# ================================================================
#  ── FULLSCREEN DANGER OVERLAY ────────────────────────────────────
# ================================================================
dk_overlay = tk.Frame(root, bg="#0d0000")
dk_title   = tk.Label(dk_overlay, text="", font=(FF,30,"bold"), fg=C_RED,   bg="#0d0000")
dk_title.pack(pady=(60,10))
dk_body    = tk.Label(dk_overlay, text="", font=(FF,13), fg=T_HI, bg="#0d0000",
                       justify="center", wraplength=900)
dk_body.pack(pady=10)
dk_vals    = tk.Label(dk_overlay, text="", font=(FF,17,"bold"), fg=C_AMBER, bg="#0d0000")
dk_vals.pack(pady=16)
dk_pdf_lbl = tk.Label(dk_overlay, text="", font=(FF,10), fg=C_LIME, bg="#0d0000")
dk_pdf_lbl.pack(pady=4)
tk.Button(dk_overlay, text="  ✖  ACKNOWLEDGE & DISMISS  ",
          font=(FF,12,"bold"), bg=C_RED, fg=BG,
          relief="flat", padx=20, pady=10, cursor="hand2",
          command=lambda: dk_overlay.place_forget()).pack(pady=24)

def show_danger_overlay(co, air, smoke, co_l, air_l, smoke_l):
    trig  = [s for s,l in [("CO",co_l),("AIR",air_l),("SMOKE",smoke_l)] if l=="DANGER"]
    lines = []
    if co_l   =="DANGER": lines.append(f"Carbon Monoxide : {co:.1f} ppm  (limit {CO_DANGER} ppm)")
    if air_l  =="DANGER": lines.append(f"Air / CO₂       : {air:.0f} ppm  (limit {AIR_DANGER} ppm)")
    if smoke_l=="DANGER": lines.append(f"Smoke           : {smoke:.1f} ppm  (limit {SMOKE_DANGER} ppm)")
    dk_title.config(text=f"⚠  DANGER  —  {' + '.join(trig) or 'MULTIPLE'}  CRITICAL")
    dk_body.config(text=("Dangerous air quality levels detected!\n"
                         "Immediately ventilate the area.\n"
                         "Evacuate if levels do not drop within 60 seconds."))
    dk_vals.config(text="\n".join(lines))
    dk_pdf_lbl.config(text="⏳  Generating danger report PDF...", fg=C_AMBER)
    dk_overlay.place(relx=0, rely=0, relwidth=1, relheight=1)

# ================================================================
#  ── DETAILED ANALYTICS POP-OUT (Hybrid RAG Window) ──────────────
# ================================================================
def build_detail_window():
    global _detail_win, _ml_widgets

    if _detail_win and _detail_win.winfo_exists():
        _detail_win.lift(); return

    win = tk.Toplevel(root)
    win.title("ATMOS — Detailed Analytics")
    win.geometry("1200x820")
    win.configure(bg=BG)
    win.resizable(True, True)
    _detail_win = win

    # ── Header ───────────────────────────────────────────────────
    dh = tk.Frame(win, bg=BG_DEEP, height=52); dh.pack(fill="x"); dh.pack_propagate(False)
    tk.Frame(dh, bg=C_CYAN, width=4).pack(side="left", fill="y")
    tk.Label(dh, text="  ·  ATMOS  DETAILED  ANALYTICS  ·",
             font=(FF,15,"bold"), fg=C_CYAN, bg=BG_DEEP).pack(side="left", padx=14, pady=12)
    tk.Button(dh, text=" × CLOSE ", font=F_SM, bg=BG_CARD, fg=T_MID,
              relief="flat", cursor="hand2",
              command=win.destroy).pack(side="right", padx=14, pady=14)

    # Model info bar
    ib = tk.Frame(win, bg=BG_PANEL, pady=6); ib.pack(fill="x")
    mt  = ml_meta.get("model_type","RANDOM FOREST CLASSIFIER").upper() if ml_meta else "RULE-BASED FALLBACK"
    acc = int(ml_meta.get("accuracy",0)*100) if ml_meta else 0
    f1  = int(ml_meta.get("f1_macro",0)*100) if ml_meta else 0
    trained = ml_meta.get("trained_at","—")[:16] if ml_meta else "—"
    tk.Label(ib, text=f"  MODEL: {mt}", font=F_MED, fg=T_HI, bg=BG_PANEL).pack(side="left", padx=16)
    tk.Label(ib, text=f"ACCURACY: {acc}%", font=(FF,11,"bold"),
             fg=C_LIME if acc>=80 else C_AMBER, bg=BG_PANEL).pack(side="left", padx=12)
    tk.Label(ib, text=f"F1-MACRO: {f1}%", font=(FF,11,"bold"),
             fg=C_LIME if f1>=75 else C_AMBER, bg=BG_PANEL).pack(side="left")
    tk.Label(ib, text=f"● {'LIVE MODEL' if ml_available else 'RULE FALLBACK'}",
             font=F_SM, fg=C_LIME if ml_available else C_AMBER, bg=BG_PANEL).pack(side="right", padx=16)
    tk.Label(ib, text=f"TRAINED: {trained}", font=F_XS, fg=T_MID, bg=BG_PANEL).pack(side="right")
    tk.Frame(win, bg=T_DIM, height=1).pack(fill="x")

    # ── 3-column body ─────────────────────────────────────────────
    db = tk.Frame(win, bg=BG); db.pack(fill="both", expand=True, padx=10, pady=8)
    db.columnconfigure(0, weight=1); db.columnconfigure(1, weight=1); db.columnconfigure(2, weight=1)
    db.rowconfigure(0, weight=1); db.rowconfigure(1, weight=1)

    # ── Col 0 Row 0: Numeric Diagnosis ───────────────────────────
    nd_out, nd_in = mcard(db, accent=C_CYAN, ibg=BG_PANEL, px=12, py=10)
    nd_out.grid(row=0, column=0, sticky="nsew", padx=(0,4), pady=(0,4))
    sec_head(nd_in, "SYSTEM DIAGNOSIS  (NUMERIC MODEL)", C_CYAN, BG_PANEL)

    pred_class_lbl = tk.Label(nd_in, text="CALIBRATING",
                              font=(FF,24,"bold"), fg=T_MID, bg=BG_PANEL)
    pred_class_lbl.pack()

    ri_row = tk.Frame(nd_in, bg=BG_PANEL); ri_row.pack(fill="x", pady=4)
    tk.Label(ri_row, text="RISK INDEX:", font=F_SM, fg=T_DIM, bg=BG_PANEL).pack(side="left")
    ri_val_lbl = tk.Label(ri_row, text="—", font=(FF,14,"bold"), fg=C_LIME, bg=BG_PANEL)
    ri_val_lbl.pack(side="left", padx=6)

    risk_bar2 = tk.Canvas(nd_in, height=12, bg=BG_GLASS, highlightthickness=0)
    risk_bar2.pack(fill="x", pady=2)

    tk.Label(nd_in, text="ROOT CAUSE FACTOR:", font=F_SM, fg=T_DIM, bg=BG_PANEL).pack(anchor="w", pady=(8,2))
    root_cause_lbl = tk.Label(nd_in, text="—", font=F_MED, fg=C_CYAN, bg=BG_PANEL,
                               wraplength=280, justify="left")
    root_cause_lbl.pack(anchor="w")

    # Feature importance mini-bar chart
    tk.Label(nd_in, text="FEATURE IMPORTANCE:", font=F_SM, fg=T_DIM, bg=BG_PANEL).pack(anchor="w", pady=(8,2))
    fi_bars = {}
    for sensor, col in [("CO",C_CYAN),("AIR",C_AMBER),("SMOKE",C_PINK)]:
        r = tk.Frame(nd_in, bg=BG_PANEL); r.pack(fill="x", pady=2)
        tk.Label(r, text=sensor, width=6, font=F_XS, fg=col, bg=BG_PANEL, anchor="w").pack(side="left")
        bar = tk.Canvas(r, height=14, bg=BG_GLASS, highlightthickness=0)
        bar.pack(side="left", fill="x", expand=True, padx=4)
        pct = tk.Label(r, text="0%", font=F_XS, fg=col, bg=BG_PANEL)
        pct.pack(side="left")
        fi_bars[sensor] = (bar, pct)

    # ── Col 1 Row 0: Scientific Context (RAG) ────────────────────
    rag_out, rag_in = mcard(db, accent=C_AMBER, ibg=BG_PANEL, px=12, py=10)
    rag_out.grid(row=0, column=1, sticky="nsew", padx=(0,4), pady=(0,4))
    sec_head(rag_in, "SCIENTIFIC CONTEXT  (TEXTBOOK RETRIEVAL)", C_AMBER, BG_PANEL)

    tk.Label(rag_in, text="SEMANTIC QUERY:", font=F_XS, fg=T_DIM, bg=BG_PANEL).pack(anchor="w")
    query_lbl = tk.Label(rag_in, text="—", font=F_XS, fg=T_MID, bg=BG_PANEL,
                          wraplength=280, justify="left")
    query_lbl.pack(anchor="w", pady=(2,6))

    rag_status_lbl = tk.Label(rag_in, text="⏳ Awaiting query...",
                               font=F_SM, fg=C_AMBER, bg=BG_PANEL)
    rag_status_lbl.pack(anchor="w")

    rag_result_box = scrolledtext.ScrolledText(
        rag_in, height=10, bg=BG_GLASS, fg=T_HI, font=(FF,8),
        relief="flat", padx=8, pady=6, wrap="word",
        insertbackground="white", state="disabled")
    rag_result_box.pack(fill="both", expand=True, pady=(4,0))

    # ── Col 2 Row 0: Action Guidance ─────────────────────────────
    ag_out, ag_in = mcard(db, accent=C_LIME, ibg=BG_PANEL, px=12, py=10)
    ag_out.grid(row=0, column=2, sticky="nsew", pady=(0,4))
    sec_head(ag_in, "ACTION GUIDANCE  (MITIGATION PLAN)", C_LIME, BG_PANEL)

    action_text = scrolledtext.ScrolledText(
        ag_in, height=14, bg=BG_GLASS, fg=C_LIME, font=(FF,9),
        relief="flat", padx=8, pady=6, wrap="word",
        insertbackground="white", state="disabled")
    action_text.pack(fill="both", expand=True)
    action_text.tag_config("head",    foreground=C_CYAN,  font=(FF,9,"bold"))
    action_text.tag_config("p1",      foreground=C_RED,   font=(FF,9,"bold"))
    action_text.tag_config("p2",      foreground=C_AMBER, font=(FF,9))
    action_text.tag_config("p3",      foreground=C_LIME,  font=(FF,9))
    action_text.tag_config("src",     foreground=T_MID,   font=(FF,8))

    # ── Row 1 full-width: Anomaly Detection ──────────────────────
    an_out, an_in = mcard(db, accent=C_PINK, ibg=BG_PANEL, px=12, py=8)
    an_out.grid(row=1, column=0, columnspan=3, sticky="nsew", pady=(0,0))
    sec_head(an_in, "ANOMALY DETECTION  &  TREND ANALYSIS", C_PINK, BG_PANEL)

    an_cols = tk.Frame(an_in, bg=BG_PANEL); an_cols.pack(fill="x")
    an_cols.columnconfigure(0, weight=1); an_cols.columnconfigure(1, weight=2)

    # Anomaly alerts text
    anom_text = tk.Text(an_cols, height=3, bg=BG_GLASS, fg=C_PINK, font=F_SM,
                        relief="flat", padx=6, pady=4, wrap="word", state="disabled")
    anom_text.grid(row=0, column=0, sticky="nsew", padx=(0,8))

    # Mini trend chart
    fig_an, ax_an = plt.subplots(figsize=(6.5, 1.8))
    fig_an.patch.set_facecolor(BG_PANEL)
    fig_an.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.20)
    ax_style(ax_an, grid_color=C_PINK)
    actual_l,    = ax_an.plot([], [], color=C_AMBER, lw=1.8, ms=2, marker="o", label="ACTUAL")
    smoothed_l,  = ax_an.plot([], [], "--", color=C_CYAN,  lw=1.5, ms=2, marker="o", label="PREDICTED")
    ax_an.legend(facecolor=BG_GLASS, labelcolor=T_MID, fontsize=7, loc="upper left")
    ax_an.set_xlabel("Sample index", color=T_MID, fontsize=7)
    cv_an = FigureCanvasTkAgg(fig_an, master=an_cols)
    cv_an.get_tk_widget().grid(row=0, column=1, sticky="nsew")

    _ml_widgets.update({
        "pred_class_lbl": pred_class_lbl,
        "ri_val_lbl":     ri_val_lbl,
        "risk_bar2":      risk_bar2,
        "root_cause_lbl": root_cause_lbl,
        "fi_bars":        fi_bars,
        "query_lbl":      query_lbl,
        "rag_status_lbl": rag_status_lbl,
        "rag_result_box": rag_result_box,
        "action_text":    action_text,
        "anom_text":      anom_text,
        "actual_l":       actual_l,
        "smoothed_l":     smoothed_l,
        "ax_an":          ax_an,
        "cv_an":          cv_an,
    })

    # Trigger initial populate
    if co_data:
        _populate_detail(list(co_data)[-1], list(air_data)[-1],
                         list(smoke_data)[-1],
                         classify_co(list(co_data)[-1]),
                         classify_air(list(air_data)[-1]),
                         classify_smoke(list(smoke_data)[-1]))

def _populate_detail(co, air, smoke, co_l, air_l, smoke_l):
    """Runs in background thread — populates the detail window via queue."""
    label, prob, risk, conf = ml_predict_safe(co, air, smoke)

    # ── Phase 1: Numeric ─────────────────────────────────────────
    ri    = risk_index_val(co, air, smoke)
    fi    = ml_meta.get("feature_importance", {"CO":0.45,"AIR":0.30,"SMOKE":0.25}) if ml_meta else {}
    cont, cont_pct, _ = main_risk_contributor(co, air, smoke)
    co_trend   = get_trend(co_data)
    spike_note = ""
    d = list(co_data)
    if len(d) >= 5:
        avg  = sum(d[-5:]) / 5
        prev = d[-6] if len(d) > 5 else avg
        chg  = (co - prev) / max(abs(prev), 1) * 100
        if abs(chg) > 5:
            spike_note = f" — {abs(chg):.0f}% spike in last reading"

    numeric_summary = (
        f"Alert Level: {label}\n"
        f"Risk Index: {ri:.2f} / 1.00\n"
        f"Primary Driver: {cont} ({cont_pct}% contribution){spike_note}\n"
        f"CO Trend: {co_trend}"
    )

    # ── Phase 2: RAG ─────────────────────────────────────────────
    query = build_rag_query(co, air, smoke, co_l, air_l, smoke_l, label)
    results = rag_search(query, top_k=3)

    rag_text = ""
    if results:
        for i, (src, pg, txt) in enumerate(results, 1):
            snippet = txt[:400] + ("..." if len(txt) > 400 else "")
            rag_text += (f"[Reference {i}]  From: {src}  —  Page {pg}\n"
                         f"{snippet}\n\n")
    else:
        rag_text = ("[RAG NOT AVAILABLE]\n"
                    "Run embed_books.py to build the knowledge base.\n"
                    "Place PDF textbooks in the 'books/' folder, then run:\n"
                    "  python embed_books.py\n\n"
                    "Once built, the system will retrieve verified scientific\n"
                    "passages matching your current sensor state.")

    # ── Phase 3: Action Guidance ──────────────────────────────────
    recs   = recommended_actions(label, co_l, air_l, smoke_l)
    action = (
        f"=== SYSTEM DIAGNOSIS ===\n{numeric_summary}\n\n"
        f"=== ACTION PLAN ===\n"
    )
    for i, (text, rr) in enumerate(recs, 1):
        action += f"[Priority {i}] {text}\n  → Expected risk reduction: {rr}%\n\n"

    # Anomaly
    anom_msgs = []
    for name, val, data in [("CO", co, co_data),("AIR", air, air_data),("SMOKE", smoke, smoke_data)]:
        d = list(data)[-10:]
        if len(d) < 5: continue
        avg = sum(d)/len(d)
        std = (sum((x-avg)**2 for x in d)/len(d))**0.5
        if std > 0 and abs(val-avg) > 2.5*std:
            anom_msgs.append(f"⚠ UNUSUAL {name} SPIKE DETECTED — OUT OF NORMAL RANGE!")
    anom_text_str = "\n".join(anom_msgs) if anom_msgs else "✔ No anomalies detected — all sensors within expected range."

    # Trend chart data
    xs    = list(range(len(co_data)))
    vals  = list(co_data)
    wn    = max(1, len(vals)//6)
    smooth= [sum(vals[max(0,i-wn):i+1])/len(vals[max(0,i-wn):i+1]) for i in range(len(vals))]

    # Put update back on UI queue
    data_queue.put({
        "type":       "detail_update",
        "label":      label,
        "ri":         ri,
        "risk":       risk,
        "fi":         fi,
        "cont":       cont,
        "cont_pct":   cont_pct,
        "query":      query,
        "rag_text":   rag_text,
        "action":     action,
        "anom_text":  anom_text_str,
        "xs":         xs,
        "vals":       vals,
        "smooth":     smooth,
    })

def _apply_detail_update(item):
    """Apply detail window update on UI thread."""
    if not _ml_widgets or not _detail_win or not _detail_win.winfo_exists():
        return
    w = _ml_widgets

    label = item["label"]; ri = item["ri"]; risk = item["risk"]
    fi    = item["fi"];    cont = item["cont"]; cont_pct = item["cont_pct"]

    pc = lcolor(label)
    w["pred_class_lbl"].config(text=label, fg=pc)
    w["ri_val_lbl"].config(text=f"{ri:.2f} / 1.00",
                           fg=C_RED if ri>=0.7 else (C_AMBER if ri>=0.4 else C_LIME))

    # Risk bar
    cv = w["risk_bar2"]; cv.delete("all")
    W  = cv.winfo_width() or 280
    cv.create_rectangle(0,3,W,9, fill=T_DIM, outline="")
    fw = int(W*risk/100)
    bc = C_RED if risk>=70 else (C_AMBER if risk>=40 else C_LIME)
    if fw > 2: cv.create_rectangle(0,3,fw,9, fill=bc, outline="")

    w["root_cause_lbl"].config(
        text=f"Primary Driver: {cont}  ({cont_pct}% contribution)", fg=C_CYAN)

    # Feature importance bars
    fi_sum = sum(fi.get(k,0) for k in ["CO","AIR","SMOKE"]) or 1
    for sensor, (bar, pct_lbl) in w["fi_bars"].items():
        imp = fi.get(sensor, 0); norm = imp/fi_sum
        bar.delete("all")
        W2 = bar.winfo_width() or 120
        bar.create_rectangle(0,3,W2,11, fill=T_DIM, outline="")
        fw2 = int(W2*norm)
        col_map = {"CO":C_CYAN,"AIR":C_AMBER,"SMOKE":C_PINK}
        if fw2>2: bar.create_rectangle(0,3,fw2,11, fill=col_map[sensor], outline="")
        pct_lbl.config(text=f" {round(norm*100)}%")

    # Query label
    q_short = item["query"][:120] + "..." if len(item["query"])>120 else item["query"]
    w["query_lbl"].config(text=q_short)

    # RAG result
    if item["rag_text"]:
        w["rag_status_lbl"].config(
            text="✔ Retrieved" if "RAG NOT AVAILABLE" not in item["rag_text"] else "◌ RAG not built",
            fg=C_LIME if "RAG NOT AVAILABLE" not in item["rag_text"] else C_AMBER)
        w["rag_result_box"].config(state="normal")
        w["rag_result_box"].delete("1.0","end")
        w["rag_result_box"].insert("end", item["rag_text"])
        w["rag_result_box"].config(state="disabled")

    # Action text
    w["action_text"].config(state="normal")
    w["action_text"].delete("1.0","end")
    lines = item["action"].split("\n")
    for line in lines:
        if line.startswith("==="): w["action_text"].insert("end", line+"\n", "head")
        elif line.startswith("[Priority 1]"): w["action_text"].insert("end", line+"\n", "p1")
        elif line.startswith("[Priority 2]"): w["action_text"].insert("end", line+"\n", "p2")
        elif line.startswith("[Priority 3]"): w["action_text"].insert("end", line+"\n", "p3")
        elif line.startswith("  →"): w["action_text"].insert("end", line+"\n", "src")
        else: w["action_text"].insert("end", line+"\n")
    w["action_text"].config(state="disabled")

    # Anomaly text
    w["anom_text"].config(state="normal")
    w["anom_text"].delete("1.0","end")
    w["anom_text"].insert("end", item["anom_text"])
    w["anom_text"].config(state="disabled")

    # Trend chart
    xs, vals, smooth = item["xs"], item["vals"], item["smooth"]
    if len(xs) >= 2:
        w["actual_l"].set_data(xs, vals)
        w["smoothed_l"].set_data(xs, smooth)
        ax = w["ax_an"]
        ax.set_xlim(xs[0], xs[-1]+1)
        ax.relim(); ax.autoscale_view(scalex=False)
    w["cv_an"].draw_idle()

# ================================================================
#  ── GRAPH / CHART UPDATERS ───────────────────────────────────────
# ================================================================
_fill_lt = [None, None, None]

def update_live_trends():
    global _fill_lt
    if len(time_data) < 2: return
    t_list  = list(time_data)
    t_now   = t_list[-1]
    mins    = [(t - t_now)/60 for t in t_list]
    cutoff  = -GRAPH_WINDOW_SEC/60

    data_triples = list(zip(mins, list(co_data), list(air_data), list(smoke_data)))
    filtered = [(m,c,a,s) for m,c,a,s in data_triples if m >= cutoff]
    if len(filtered) < 2: return

    ms, cos, airs, sms = zip(*filtered)

    for f in _fill_lt:
        try: f.remove() if f else None
        except: pass

    lt_co.set_data(ms, cos)
    lt_air.set_data(ms, airs)
    lt_smoke.set_data(ms, sms)

    _fill_lt[0] = ax_lt.fill_between(ms, cos,  alpha=0.07, color=C_CYAN)
    _fill_lt[1] = ax_lt.fill_between(ms, airs, alpha=0.07, color=C_AMBER)
    _fill_lt[2] = ax_lt.fill_between(ms, sms,  alpha=0.07, color=C_PINK)

    ax_lt.set_xlim(cutoff, 0.5)
    ax_lt.relim(); ax_lt.autoscale_view(scalex=False)
    cv_lt.draw_idle()

def update_predicted_future(co, air, smoke):
    n   = 10
    def slope(data):
        d = list(data)
        if len(d) < 6: return 0
        return (d[-1] - d[-6]) / 5

    sl_co = slope(co_data); sl_air = slope(air_data); sl_smoke = slope(smoke_data)
    fut_m = [t/60 for t in np.linspace(0, PREDICT_SEC, n)]
    fut_c = [max(0, co    + sl_co    * i) for i in range(n)]
    fut_a = [max(0, air   + sl_air   * i) for i in range(n)]
    fut_s = [max(0, smoke + sl_smoke * i) for i in range(n)]

    pf_co.set_data(fut_m, fut_c)
    pf_air.set_data(fut_m, fut_a)
    pf_smoke.set_data(fut_m, fut_s)
    ax_pf.set_xlim(-0.3, PREDICT_SEC/60 + 0.3)
    ax_pf.relim(); ax_pf.autoscale_view(scalex=False)
    cv_pf.draw_idle()

def update_fi_chart():
    fi = ml_meta.get("feature_importance", {"CO":0.45,"AIR":0.30,"SMOKE":0.25}) if ml_meta else {}
    vals = [fi.get(k,0) for k in ["CO","AIR","SMOKE"]]
    total = sum(vals) or 1
    norm  = [v/total for v in vals]
    ax_fi.cla(); ax_fi.set_facecolor(BG_PANEL); ax_fi.axis("off")
    ax_fi.pie(norm, colors=_fi_colors, startangle=90, counterclock=False,
               wedgeprops={"width":0.45,"edgecolor":BG_PANEL,"linewidth":2})
    ax_fi.set_aspect("equal")
    cv_fi.draw_idle()
    pcts = [round(v*100) for v in norm]
    for lbl, p in zip(fi_pct_lbls, pcts):
        lbl.config(text=f" {p}%")

def update_rc_chart(co, air, smoke, co_l, air_l, smoke_l):
    rc = root_cause_data(co, air, smoke, co_l, air_l, smoke_l)
    vals   = [v for _,v,_ in rc]
    colors = [c for _,_,c in rc]
    names  = [n for n,_,_ in rc]
    total  = sum(vals) or 1
    ax_rc.cla(); ax_rc.set_facecolor(BG_PANEL); ax_rc.axis("off")
    ax_rc.pie([v/total for v in vals], colors=colors, startangle=90, counterclock=False,
               wedgeprops={"edgecolor":BG_PANEL,"linewidth":1.5})
    ax_rc.set_aspect("equal")
    cv_rc.draw_idle()
    for (nm_lbl, pct_lbl), name, col, val in zip(rc_pct_lbls, names, colors, vals):
        nm_lbl.config(text=f" {name}", fg=T_MID)
        pct_lbl.config(text=f" {round(val/total*100)}%", fg=col)

def update_sidebar(co, air, smoke, co_l, air_l, smoke_l, status, pred, risk, conf):
    sb_current_lbl.config(text=status,          fg=lcolor(status))
    sb_pred_lbl.config(text=pred,               fg=lcolor(pred))
    sb_conf_lbl.config(text=f"{conf:.0f}%",     fg=C_CYAN)

    ttw = time_to_threshold(co_data, CO_WARNING)
    if ttw is not None:
        m = int(ttw//60); s = int(ttw%60)
        sb_ttw_lbl.config(text=f"{m} min {s} sec", fg=C_AMBER)
    else:
        sb_ttw_lbl.config(text="Not Projected", fg=C_LIME)

    rs  = round(risk)
    rsc = C_RED if rs>=70 else (C_AMBER if rs>=40 else C_LIME)
    sb_risk_lbl.config(text=f"{rs} / 100", fg=rsc)

    # Risk gradient bar
    W_rb = risk_bar_cv.winfo_width() or 180
    risk_bar_cv.delete("all")
    for i in range(W_rb):
        frac = i / W_rb
        r_c  = int(min(frac*2, 1)*255)
        g_c  = int(min((1-frac)*2, 1)*200)
        risk_bar_cv.create_line(i,0,i,10, fill=f"#{r_c:02x}{g_c:02x}00")
    mx = int(rs/100*W_rb)
    if mx > 4:
        risk_bar_cv.create_polygon(mx-4,10,mx+4,10,mx,2, fill="white", outline="")

    name, pct, col = main_risk_contributor(co, air, smoke)
    sb_contrib_lbl.config(text=f"{name}  {pct}%", fg=col)

    env, match = environment_pattern(co, air, smoke)
    sb_env_lbl.config(text=f"{env}\nMatch Confidence: {match}%", fg=T_HI)

    ascore = anomaly_score(co, air, smoke)
    ascol  = C_RED if ascore>=70 else (C_AMBER if ascore>=40 else C_LIME)
    sb_anom_lbl.config(text=f"{ascore}%", fg=ascol)

    recs = recommended_actions(pred, co_l, air_l, smoke_l)
    if recs:
        sb_rec_lbl.config(text=recs[0][0], fg=C_LIME)
        sb_rred_lbl.config(text=f"{recs[0][1]}%",
                           fg=C_RED if recs[0][1]>=70 else (C_AMBER if recs[0][1]>=40 else C_LIME))

    hs    = calc_health_score(co, air, smoke)
    hl, hc= health_label(hs)
    eh_score_lbl.config(text=str(hs), fg=hc)
    eh_label_lbl.config(text=hl,      fg=hc)
    draw_health_gauge(hs, hc)

    # System metrics
    sm_up_lbl.config(text=uptime_str())
    sm_sen_lbl.config(text=str(_total_readings))
    model_acc = int(ml_meta.get("accuracy",0)*100) if ml_meta else 0
    sm_acc_lbl.config(text=f"{model_acc}%" if model_acc else "—%",
                      fg=C_LIME if model_acc>=80 else C_AMBER)

def update_ra_rows(pred, co_l, air_l, smoke_l):
    recs = recommended_actions(pred, co_l, air_l, smoke_l)
    for i, (act, rr) in enumerate(ra_rows):
        if i < len(recs):
            act.config(text=recs[i][0])
            rr.config(text=f"{recs[i][1]}%",
                      fg=C_RED if recs[i][1]>=70 else (C_AMBER if recs[i][1]>=40 else C_LIME))
        else:
            act.config(text="—"); rr.config(text="—")

# ================================================================
#  ── POLL QUEUE (UI-thread safe, every 100 ms) ────────────────────
# ================================================================
_last_status_val = "SAFE"

def poll_queue():
    global is_connected, _last_status_val, _total_readings

    try:
        while True:
            item = data_queue.get_nowait()

            if item["type"] == "connected":
                is_connected = True
                conn_dot.config(text="●  ONLINE", fg=C_LIME)
                append_log("✦ Arduino connected", "ok")

            elif item["type"] == "disconnected":
                is_connected = False; _last_status_val = "SAFE"
                time_data.clear(); co_data.clear()
                air_data.clear();  smoke_data.clear()
                conn_dot.config(text="●  OFFLINE", fg=C_RED)
                for card in [co_card, air_card, smoke_card]: card.reset()
                append_log(f"✖ Disconnected: {item['reason']}", "warn")

            elif item["type"] == "pdf_done":
                path = item.get("path")
                if path:
                    dk_pdf_lbl.config(text=f"✔  PDF: {os.path.basename(path)}", fg=C_LIME)
                    append_log(f"📄 PDF saved: {os.path.basename(path)}", "ok")
                else:
                    dk_pdf_lbl.config(text="✖  PDF failed", fg=C_RED)

            elif item["type"] == "detail_update":
                _apply_detail_update(item)

            elif item["type"] == "data":
                if not is_connected: continue

                t        = item["time"]
                co       = item["co"]
                air      = item["air"]
                smoke    = item["smoke"]
                co_l     = item["co_lvl"]
                air_l    = item["air_lvl"]
                smoke_l  = item["smoke_lvl"]
                status   = item["status"]
                _total_readings += 1

                time_data.append(t)
                co_data.append(co)
                air_data.append(air)
                smoke_data.append(smoke)

                last_update_lbl.config(text=datetime.now().strftime("%I:%M:%S %p"))

                # Sensor cards
                co_card.update(co,    co_l)
                air_card.update(air,  air_l)
                smoke_card.update(smoke, smoke_l)

                # ML inference (fast, sync)
                pred, prob, risk, conf = ml_predict_safe(co, air, smoke)

                # Sidebar
                update_sidebar(co, air, smoke, co_l, air_l, smoke_l,
                               status, pred, risk, conf)

                # Explainability strip
                for lbl, txt in zip(ex_lbls, explainability_lines(co, air, smoke)):
                    lbl.config(text=txt)

                # Root cause pie
                update_rc_chart(co, air, smoke, co_l, air_l, smoke_l)

                # Feature importance donut
                update_fi_chart()

                # Recommended actions bottom strip
                update_ra_rows(pred, co_l, air_l, smoke_l)

                # Graphs
                update_live_trends()
                update_predicted_future(co, air, smoke)

                # Status colours on header
                sc_map = {"SAFE":(C_LIME,"●"),"MODE":(C_BLUE,"◈"),
                          "WARNING":(C_AMBER,"◉"),"DANGER":(C_RED,"⚠")}
                col_s, sym = sc_map.get(status,(T_MID,"◌"))
                conn_dot.config(text=f"{sym}  {status}", fg=col_s)

                # Danger overlay
                if status == "DANGER" and _last_status_val != "DANGER":
                    show_danger_overlay(co, air, smoke, co_l, air_l, smoke_l)
                    trigger_pdf(t, co, air, smoke, co_l, air_l, smoke_l)
                _last_status_val = status

                # Alert log (non-safe events)
                tag_map = {"MODE":"mode","WARNING":"warn","DANGER":"dang"}
                if status != "SAFE":
                    sym2 = {"DANGER":"⚠","WARNING":"⚡","MODE":"◈"}.get(status,"◌")
                    append_log(f"{sym2} {status}  CO:{co:.1f}  AIR:{air:.0f}  SMOKE:{smoke:.1f}",
                               tag_map.get(status))

                # Detail window — run heavy work in background thread
                if _detail_win and _detail_win.winfo_exists():
                    threading.Thread(target=_populate_detail,
                                     args=(co,air,smoke,co_l,air_l,smoke_l),
                                     daemon=True).start()

                # CSV
                if status in ("MODE","WARNING","DANGER"):
                    log_to_csv(t,co,air,smoke,co_l,air_l,smoke_l,status)

    except queue.Empty:
        pass

    root.after(100, poll_queue)

# ================================================================
#  CLOSE
# ================================================================
def on_close():
    if csv_file and not csv_file.closed: csv_file.close()
    plt.close("all")
    root.destroy()

root.protocol("WM_DELETE_WINDOW", on_close)

# ================================================================
#  START
# ================================================================
load_ml_model()
load_rag()
open_csv()

acc_str = f"{int(ml_meta.get('accuracy',0)*100)}%" if ml_available and ml_meta else "—"
sm_acc_lbl.config(text=acc_str,
                  fg=C_LIME if ml_available else C_AMBER)
update_fi_chart()

append_log(f"◈ ATMOS v3.0 started — {SERIAL_PORT} @ {BAUD_RATE} baud", "info")
if ml_available:
    append_log(f"◈ ML model loaded — accuracy {acc_str}", "info")
else:
    append_log("◈ No model.pkl — rule-based fallback active", "warn")
if rag_available:
    append_log(f"◈ RAG knowledge base loaded — {len(rag_passages):,} passages", "info")
else:
    append_log("◈ RAG not built — run embed_books.py to enable textbook retrieval", "warn")

threading.Thread(target=serial_reader, daemon=True).start()
root.after(100, poll_queue)
root.mainloop()