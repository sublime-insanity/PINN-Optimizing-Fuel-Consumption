"""
ui_theme.py: the look of the Transfer Lab (app.py).

Black, white and signal red; small, wide-tracked uppercase monospace labels;
hairline rules with end ticks; square corners; a faint scanline/grain overlay.
Fonts come from Google Fonts (Michroma for display, Space Mono for everything
else) with system monospace as the offline fallback.
"""

from __future__ import annotations

import base64

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

RED = "#ff1e1e"
RED_DEEP = "#9c0703"
WHITE = "#f2f2f2"
GREY = "#8c8c8c"
GREY_DIM = "#3a3a3a"
LINE = "rgba(255,255,255,0.12)"

# solver colours: NLP is the reference (red), PINN white, QP grey, true rollout amber
SERIES = {"Easy QP": "#9a9a9a", "Hard NLP": RED, "Hard PINN": WHITE, "rollout": "#ffb347"}

FONT_MONO = "'Space Mono', 'JetBrains Mono', 'SFMono-Regular', Menlo, Consolas, monospace"
FONT_DISPLAY = "'Michroma', 'Space Mono', sans-serif"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Michroma&family=Space+Mono:wght@400;700&display=swap');

:root {{
  --red: {RED}; --red-deep: {RED_DEEP}; --white: {WHITE}; --grey: {GREY};
  --line: {LINE}; --mono: {FONT_MONO}; --display: {FONT_DISPLAY};
}}

/* ---------- canvas ---------- */
html, body, .stApp, [data-testid="stAppViewContainer"] {{
  background: #000 !important; color: var(--white);
  font-family: var(--mono) !important;
}}
.stApp p, .stApp li, .stApp label, .stApp span, .stApp input, .stApp textarea,
.stApp button, .stApp div[data-baseweb] {{ font-family: var(--mono) !important; }}
/* keep Streamlit's icon ligatures intact */
.stApp [data-testid="stIconMaterial"], .stApp span.material-symbols-rounded {{
  font-family: 'Material Symbols Rounded' !important;
}}
.stApp::before {{           /* scanlines */
  content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 999990;
  background: repeating-linear-gradient(to bottom, rgba(255,255,255,0.025) 0 1px, transparent 1px 3px);
  mix-blend-mode: overlay;
}}
.stApp::after {{            /* vignette */
  content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 999989;
  background: radial-gradient(ellipse at 50% 40%, transparent 55%, rgba(0,0,0,0.65) 100%);
}}
[data-testid="stHeader"] {{ background: rgba(0,0,0,0.55) !important; backdrop-filter: blur(16px);
  border-bottom: 1px solid var(--line); }}
[data-testid="stToolbar"] button {{ text-transform: uppercase; letter-spacing: .12em; font-size: 11px; }}
.block-container {{ padding-top: 3.2rem !important; max-width: 1400px; }}
::selection {{ background: var(--red); color: #000; }}

/* ---------- type ---------- */
h1, h2, h3, h4 {{ font-family: var(--display) !important; font-weight: 400 !important;
  text-transform: uppercase; letter-spacing: .12em !important; color: var(--white) !important; }}
h3 {{ font-size: 1.05rem !important; padding: 1.1rem 0 .4rem !important; margin-top: .6rem;
  border-top: 1px solid var(--line); position: relative; }}
h3::before {{ content: ""; position: absolute; top: -1px; left: 0; width: 14px; height: 1px; background: var(--red); }}
h3::after  {{ content: ""; position: absolute; top: -1px; right: 0; width: 14px; height: 1px; background: var(--white); }}
h3 a, h2 a, h1 a {{ display: none !important; }}
.stApp p, .stApp li {{ letter-spacing: .02em; line-height: 1.65; }}
[data-testid="stCaptionContainer"], .stApp small, [data-testid="stCaptionContainer"] p {{
  color: var(--grey) !important; text-transform: uppercase; letter-spacing: .14em; font-size: 10.5px !important; }}
.stApp strong {{ color: #fff; }}
.stApp a {{ color: var(--red) !important; }}

/* ---------- widget labels ---------- */
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label {{
  text-transform: uppercase; letter-spacing: .16em; font-size: 10.5px !important; color: var(--grey) !important; }}

/* ---------- inputs: square, hairline ---------- */
.stApp div[data-baseweb="select"] > div, .stApp div[data-baseweb="input"], .stApp div[data-baseweb="base-input"],
.stApp [data-testid="stNumberInputContainer"], .stApp [data-testid="stDateInput"] div[data-baseweb="input"] {{
  background: rgba(255,255,255,0.02) !important; border-radius: 0 !important;
  border-color: rgba(255,255,255,0.16) !important; }}
.stApp div[data-baseweb="select"] > div:hover, .stApp div[data-baseweb="input"]:hover {{ border-color: var(--white) !important; }}
.stApp input {{ letter-spacing: .06em; }}
.stApp [data-testid="stNumberInputContainer"] button {{ border-radius: 0 !important; background: transparent !important; }}
div[data-baseweb="popover"] ul, div[data-baseweb="popover"] li {{ background: #050505 !important;
  font-family: var(--mono) !important; text-transform: uppercase; letter-spacing: .08em; font-size: 12px; border-radius: 0 !important; }}
div[data-baseweb="popover"] li:hover {{ background: var(--red-deep) !important; }}

/* sliders */
.stApp [data-baseweb="slider"] div[role="slider"] {{ background: var(--red) !important; border-radius: 0 !important;
  width: 10px !important; height: 10px !important; box-shadow: 0 0 12px rgba(255,30,30,.8); }}
.stApp [data-testid="stSliderThumbValue"] {{ color: var(--red) !important; font-family: var(--mono) !important; }}
.stApp [data-testid="stSliderTickBarMin"], .stApp [data-testid="stSliderTickBarMax"] {{ color: var(--grey) !important; }}
/* toggles */
.stApp label[data-baseweb="checkbox"] > div:first-child {{ border-radius: 0 !important; }}

/* ---------- buttons ---------- */
.stApp .stButton > button, .stApp .stDownloadButton > button, .stApp [data-testid="stBaseButton-segmented_control"],
.stApp [data-testid="stBaseButton-segmented_controlActive"] {{
  border-radius: 0 !important; background: rgba(255,255,255,0.02) !important;
  border: 1px solid rgba(255,255,255,0.22) !important; color: var(--white) !important;
  text-transform: uppercase; letter-spacing: .18em; font-size: 11.5px !important;
  backdrop-filter: blur(16px); transition: all .15s cubic-bezier(.215,.61,.355,1);
  position: relative;
}}
.stApp .stButton > button p, .stApp [data-testid^="stBaseButton-segmented"] p {{ font-size: 11.5px !important; letter-spacing: .18em; }}
.stApp .stButton > button:hover, .stApp .stDownloadButton > button:hover {{
  border-color: var(--white) !important; background: rgba(255,255,255,0.06) !important; }}
.stApp .stButton > button[kind="primary"], .stApp [data-testid="stBaseButton-primary"] {{
  background: var(--red-deep) !important; border-color: var(--red) !important; color: #fff !important;
  box-shadow: 0 0 0 rgba(255,30,30,0); }}
.stApp .stButton > button[kind="primary"]::before {{ content: "▸ "; }}
.stApp .stButton > button[kind="primary"]:hover, .stApp [data-testid="stBaseButton-primary"]:hover {{
  background: var(--red) !important; color: #000 !important; box-shadow: 0 0 28px rgba(255,30,30,.55);
  animation: blink .5s steps(2, jump-none) 2; }}
.stApp [data-testid="stBaseButton-segmented_controlActive"] {{ background: var(--red-deep) !important;
  border-color: var(--red) !important; }}
@keyframes blink {{ 50% {{ opacity: .35; }} }}

/* ---------- tabs ---------- */
.stApp [data-baseweb="tab-list"] {{ gap: 0 !important; border-bottom: 1px solid var(--line); }}
.stApp [data-baseweb="tab"] {{ padding: 14px 18px !important; background: transparent !important; }}
.stApp [data-baseweb="tab"] p {{ text-transform: uppercase; letter-spacing: .2em; font-size: 11px !important;
  color: var(--grey) !important; transition: color .15s; }}
.stApp [data-baseweb="tab"]:hover p {{ color: var(--white) !important; }}
.stApp [data-baseweb="tab"][aria-selected="true"] p {{ color: var(--white) !important; }}
.stApp [data-baseweb="tab-highlight"] {{ background: var(--red) !important; height: 1px !important;
  box-shadow: 0 0 10px var(--red); }}
.stApp [data-baseweb="tab-border"] {{ display: none; }}

/* ---------- metrics: big light numerals, hairline frame with ticks ---------- */
.stApp [data-testid="stMetric"] {{ border-top: 1px solid var(--line); padding: 12px 0 6px; position: relative; }}
.stApp [data-testid="stMetric"]::before {{ content: ""; position: absolute; top: -1px; left: 0; width: 10px; height: 1px; background: var(--red); }}
.stApp [data-testid="stMetricLabel"] p {{ text-transform: uppercase; letter-spacing: .16em; font-size: 10px !important; color: var(--grey) !important; }}
.stApp [data-testid="stMetricValue"] {{ font-family: var(--display) !important; font-size: 1.55rem !important;
  letter-spacing: .04em; color: #fff; }}
.stApp [data-testid="stMetricValue"] div {{ font-family: var(--display) !important; }}

/* ---------- logs: terminal ---------- */
.stApp [data-testid="stCode"] pre, .stApp [data-testid="stCode"] {{ background: #030303 !important; border-radius: 0 !important; }}
.stApp [data-testid="stCode"] {{ border: 1px solid var(--line); border-left: 2px solid var(--red-deep); }}
.stApp [data-testid="stCode"] code {{ font-family: var(--mono) !important; font-size: 11.5px !important;
  color: #d8d8d8 !important; text-shadow: 0 0 6px rgba(255,255,255,0.12); }}

/* ---------- containers ---------- */
.stApp [data-testid="stExpander"] details, .stApp [data-testid="stStatusWidget"],
.stApp [data-testid="stExpander"] {{ border-radius: 0 !important; border-color: var(--line) !important; background: transparent !important; }}
.stApp [data-testid="stExpander"] summary p {{ text-transform: uppercase; letter-spacing: .16em; font-size: 11px !important; }}
.stApp [data-testid="stAlert"] > div, .stApp [data-testid="stAlertContainer"] {{ border-radius: 0 !important; }}
.stApp [data-testid="stAlertContainer"] {{ background: rgba(255,255,255,0.02) !important; border: 1px solid var(--line);
  border-left: 2px solid var(--grey); }}
.stApp [data-testid="stAlertContentSuccess"], .stApp [data-testid="stAlertContentSuccess"] p {{ color: var(--white) !important; }}
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {{ border-left-color: #fff; }}
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]),
.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {{ border-left-color: var(--red);
  background: rgba(156,7,3,0.12) !important; }}
.stApp [data-testid="stDataFrame"] {{ border: 1px solid var(--line); }}
.stApp [data-testid="stProgress"] > div > div {{ border-radius: 0 !important; background: rgba(255,255,255,0.06) !important; height: 2px !important; }}
.stApp [data-testid="stProgress"] > div > div > div > div {{ background: var(--red) !important; box-shadow: 0 0 10px var(--red); border-radius: 0 !important; }}
.stApp hr {{ border-color: var(--line) !important; }}
.stApp [data-testid="stImage"] img, .stApp [data-testid="stFullScreenFrame"] img {{
  filter: invert(1) hue-rotate(180deg) contrast(1.05); }}   /* matplotlib PNGs on black */
.stApp [data-testid="stImageCaption"] {{ text-transform: uppercase; letter-spacing: .14em; font-size: 10px; color: var(--grey); }}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {{ background: rgba(4,4,4,0.92) !important; border-right: 1px solid var(--line);
  backdrop-filter: blur(16px); }}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{ font-size: 12px; letter-spacing: .06em; }}

/* ---------- custom blocks ---------- */
.hx-brand {{ font-family: var(--display); font-size: 15px; letter-spacing: .32em; color: #fff; margin: 4px 0 2px; }}
.hx-brand b {{ color: var(--red); font-weight: 400; }}
.hx-rule {{ position: relative; height: 1px; background: var(--line); margin: 10px 0 14px; }}
.hx-rule::before, .hx-rule::after {{ content: ""; position: absolute; top: -3px; width: 1px; height: 7px; background: #fff; }}
.hx-rule::before {{ left: 0; }} .hx-rule::after {{ right: 0; }}
.hx-kv {{ display: grid; grid-template-columns: auto 1fr; gap: 4px 12px; font-size: 11px; letter-spacing: .12em;
  text-transform: uppercase; }}
.hx-kv span:nth-child(odd) {{ color: var(--grey); }} .hx-kv span:nth-child(even) {{ color: #fff; text-align: right; }}
.hx-dot {{ display: inline-block; width: 6px; height: 6px; background: var(--red); margin-right: 8px;
  box-shadow: 0 0 8px var(--red); animation: blink 1.2s steps(2, jump-none) infinite; vertical-align: middle; }}

.hx-hero {{ position: relative; display: grid; grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr);
  align-items: center; gap: 24px; min-height: 340px; padding: 18px 0 8px; border-bottom: 1px solid var(--line);
  margin-bottom: 6px; overflow: hidden; }}
.hx-hero::before {{ content: ""; position: absolute; inset: 0; pointer-events: none;
  background-image: radial-gradient(rgba(255,255,255,.55) .6px, transparent .8px);
  background-size: 46px 46px; opacity: .18; }}
.hx-eyebrow {{ font-size: 11px; letter-spacing: .28em; color: var(--grey); text-transform: uppercase; }}
.hx-title {{ font-family: var(--display); font-size: clamp(34px, 5.6vw, 78px); line-height: .98;
  letter-spacing: .06em; text-transform: uppercase; color: #fff; margin: 14px 0 18px; position: relative; }}
.hx-title .glitch {{ position: relative; display: inline-block; }}
.hx-title .glitch::before, .hx-title .glitch::after {{ content: attr(data-text); position: absolute; left: 0; top: 0;
  width: 100%; overflow: hidden; }}
.hx-title .glitch::before {{ color: var(--red); transform: translate(2px, 0); clip-path: inset(0 0 70% 0);
  animation: glitch-a 4.2s infinite steps(1); mix-blend-mode: screen; }}
.hx-title .glitch::after {{ color: #7ad7ff; transform: translate(-2px, 0); clip-path: inset(65% 0 0 0);
  animation: glitch-b 3.7s infinite steps(1); mix-blend-mode: screen; opacity: .55; }}
@keyframes glitch-a {{ 0%,88%,100% {{ clip-path: inset(0 0 100% 0); }} 90% {{ clip-path: inset(10% 0 60% 0); transform: translate(4px,0); }}
  93% {{ clip-path: inset(55% 0 20% 0); transform: translate(-3px,0); }} 96% {{ clip-path: inset(30% 0 45% 0); transform: translate(2px,0); }} }}
@keyframes glitch-b {{ 0%,90%,100% {{ clip-path: inset(100% 0 0 0); }} 92% {{ clip-path: inset(70% 0 5% 0); transform: translate(-4px,0); }}
  95% {{ clip-path: inset(20% 0 62% 0); transform: translate(3px,0); }} }}
.hx-sub {{ max-width: 560px; font-size: 13px; letter-spacing: .06em; color: #cfcfcf; line-height: 1.7; }}
.hx-readouts {{ display: flex; flex-wrap: wrap; gap: 0; margin-top: 22px; border-top: 1px solid var(--line); }}
.hx-readouts div {{ padding: 10px 22px 4px 0; margin-right: 22px; }}
.hx-readouts small {{ display: block; color: var(--grey); font-size: 9.5px; letter-spacing: .22em; text-transform: uppercase; }}
.hx-readouts b {{ font-family: var(--display); font-weight: 400; font-size: 17px; letter-spacing: .06em; color: #fff; }}
.hx-orbit {{ width: 100%; max-height: 360px; object-fit: contain; filter: none !important; }}
.hx-corner {{ position: absolute; font-size: 10px; letter-spacing: .22em; color: var(--grey); text-transform: uppercase; }}
@media (max-width: 900px) {{ .hx-hero {{ grid-template-columns: 1fr; }} .hx-orbit {{ max-height: 260px; }} }}
</style>
"""


def _spiral_path(r0: float, r1: float, turns: float, n: int = 900) -> str:
    """SVG path of an outward spiral (radius grows like the Edelbaum spiral)."""
    th = np.linspace(0, 2 * np.pi * turns, n)
    s = th / th[-1]
    v0, v1 = 1 / np.sqrt(r0), 1 / np.sqrt(r1)          # circular speed falls linearly in time
    r = 1 / (v0 + (v1 - v0) * s) ** 2
    x, y = r * np.cos(th), -r * np.sin(th)
    return "M" + " L".join(f"{a:.2f},{b:.2f}" for a, b in zip(x, y))


def hero_html(sc, t_f_days: float, dv: float) -> str:
    """Animated header: title + a craft spiralling from LEO to GEO."""
    R = 150.0                                           # SVG radius of GEO
    k = R / (sc.r_target / 1e3)
    r_leo, r_geo = sc.r_init / 1e3 * k, R
    if sc.r_target / sc.r_init < 1.5:                   # close-orbit test: exaggerate so it is visible
        r_leo = R * 0.55
    earth = 6378.137 * k if sc.r_target / sc.r_init >= 1.5 else R * 0.5
    path = _spiral_path(r_leo, r_geo, 7)
    ticks = "".join(
        f'<line x1="{(R + 8) * np.cos(a):.1f}" y1="{(R + 8) * np.sin(a):.1f}" '
        f'x2="{(R + (14 if i % 6 == 0 else 11)) * np.cos(a):.1f}" y2="{(R + (14 if i % 6 == 0 else 11)) * np.sin(a):.1f}" '
        f'stroke="rgba(255,255,255,{0.55 if i % 6 == 0 else 0.22})" stroke-width="1"/>'
        for i, a in enumerate(np.linspace(0, 2 * np.pi, 72, endpoint=False)))
    svg = f"""
<svg viewBox="-190 -190 380 380" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <radialGradient id="hxEarth" cx="35%" cy="35%" r="75%">
      <stop offset="0%" stop-color="#2a2a2a"/><stop offset="70%" stop-color="#0b0b0b"/><stop offset="100%" stop-color="#000"/>
    </radialGradient>
    <filter id="hxGlow" x="-50%" y="-50%" width="200%" height="200%">
      <feGaussianBlur stdDeviation="3" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
    </filter>
  </defs>
  {ticks}
  <line x1="-185" y1="0" x2="185" y2="0" stroke="rgba(255,255,255,.07)"/>
  <line x1="0" y1="-185" x2="0" y2="185" stroke="rgba(255,255,255,.07)"/>
  <circle r="{r_geo:.1f}" fill="none" stroke="rgba(255,255,255,.55)" stroke-width="1" stroke-dasharray="2 5"/>
  <circle r="{r_leo:.1f}" fill="none" stroke="rgba(255,255,255,.35)" stroke-width="1"/>
  <circle r="{earth:.1f}" fill="url(#hxEarth)" stroke="rgba(255,255,255,.4)" stroke-width=".8"/>
  <path d="{path}" fill="none" stroke="rgba(255,30,30,.22)" stroke-width="1"/>
  <path d="{path}" fill="none" stroke="{RED}" stroke-width="1.4" stroke-dasharray="70 4000" filter="url(#hxGlow)">
    <animate attributeName="stroke-dashoffset" from="70" to="-3600" dur="14s" repeatCount="indefinite"/>
  </path>
  <g filter="url(#hxGlow)">
    <rect x="-3" y="-3" width="6" height="6" fill="#fff">
      <animateMotion dur="14s" repeatCount="indefinite" rotate="auto" path="{path}"/>
    </rect>
  </g>
  <text x="{r_leo + 4:.1f}" y="-4" fill="#8c8c8c" font-size="7" letter-spacing="1.5" font-family="Space Mono, monospace">LEO</text>
  <text x="{r_geo * .72:.1f}" y="{-r_geo * .72:.1f}" fill="#8c8c8c" font-size="7" letter-spacing="1.5" font-family="Space Mono, monospace">GEO</text>
</svg>"""
    return f"""
<div class="hx-hero">
  <span class="hx-corner" style="top:6px;right:0">{sc.name.upper()} // {sc.epoch_utc[:10]}</span>
  <div>
    <div class="hx-eyebrow"><span class="hx-dot"></span>Low-thrust orbit transfer · fuel-optimal control</div>
    <div class="hx-title"><span class="glitch" data-text="Transfer">Transfer</span><br>
      <span class="glitch" data-text="Lab">Lab</span><span style="color:{RED}">_</span></div>
    <div class="hx-sub">A 1 N ion engine raises a 1000 kg satellite from low Earth orbit to geostationary
      orbit. Solve it three ways (convex QP, collocation NLP and a physics-informed neural network),
      then fly every answer through the true physics.</div>
    <div class="hx-readouts">
      <div><small>Start</small><b>{sc.r_init/1e3:,.0f} km</b></div>
      <div><small>Target</small><b>{sc.r_target/1e3:,.0f} km</b></div>
      <div><small>Duration</small><b>{t_f_days:g} d</b></div>
      <div><small>Ideal Δv</small><b>{dv:,.0f} m/s</b></div>
    </div>
  </div>
  <div><img class="hx-orbit" alt="Animated low-thrust spiral from LEO to GEO"
       src="data:image/svg+xml;base64,{base64.b64encode(svg.strip().encode()).decode()}"></div>
</div>"""


def sidebar_brand_html() -> str:
    return ('<div class="hx-brand">TRANSFER<b>/</b>LAB</div>'
            '<div class="hx-rule"></div>')


def kv_html(pairs: list[tuple[str, str]]) -> str:
    return ('<div class="hx-rule"></div><div class="hx-kv">'
            + "".join(f"<span>{k}</span><span>{v}</span>" for k, v in pairs) + "</div>")


def register_plotly_template() -> None:
    axis = dict(gridcolor="rgba(255,255,255,0.07)", zerolinecolor="rgba(255,255,255,0.18)",
                linecolor="rgba(255,255,255,0.25)", tickcolor="rgba(255,255,255,0.25)",
                tickfont=dict(color=GREY, size=10), title=dict(font=dict(color=GREY, size=10)),
                showline=True, mirror=False, ticks="outside", ticklen=3)
    tpl = go.layout.Template(layout=go.Layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_MONO, color=WHITE, size=11),
        colorway=[RED, WHITE, "#9a9a9a", "#ffb347", "#7ad7ff"],
        xaxis=axis, yaxis=axis,
        legend=dict(font=dict(color=GREY, size=10), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#000", bordercolor=RED, font=dict(family=FONT_MONO, color=WHITE)),
        annotationdefaults=dict(font=dict(family=FONT_DISPLAY, color=WHITE, size=10)),
    ))
    pio.templates["transfer_lab"] = tpl
    pio.templates.default = "transfer_lab"
