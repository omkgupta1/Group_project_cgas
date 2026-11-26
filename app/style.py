"""Look and feel of the app: one CSS block, page headers and a few small animated HTML pieces.

Colours and fonts for Streamlit's own widgets are set in .streamlit/config.toml.
This file only styles the custom HTML we draw ourselves (header, hero, action chips, meter).
All animations are plain CSS (no JavaScript) and are switched off for users who ask for reduced motion.
"""

import base64

import streamlit as st

from cookproc.plotting import FAMILY_COLORS

CSS = """
<style>
:root { --ink:#2A2622; --muted:#6F665C; --line:#E6DDCF; --card:#FFFFFF; --accent:#B4532A; }

.block-container { max-width: 1200px; padding-top: 2.4rem; }
[data-testid="stDecoration"] { display: none; }   /* the coloured stripe at the top of the page */

/* ---------- page header ---------- */
.page-head { margin: 0 0 1.6rem; padding-bottom: 1.2rem; border-bottom: 1px solid var(--line); }
.kicker { font-size: .72rem; letter-spacing: .14em; text-transform: uppercase; color: var(--accent); font-weight: 700; }
.page-title { font-family: 'Fraunces', serif; font-weight: 600; font-size: 2.5rem; line-height: 1.1;
              color: var(--ink); margin: .35rem 0 .5rem; letter-spacing: -.01em; }
.page-intro { color: var(--muted); font-size: 1.02rem; max-width: 46rem; line-height: 1.55; }

/* ---------- metric cards ---------- */
[data-testid="stMetric"] { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 14px 18px; }
[data-testid="stMetricValue"] { font-family: 'Fraunces', serif; }

/* ---------- action chips (CHOP -> FRY -> ...) ---------- */
.flow { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 6px; margin: .3rem 0 .4rem; }
.chip { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px 4px 8px; border-radius: 999px;
        border: 1px solid; font-family: 'JetBrains Mono', monospace; font-size: .72rem; font-weight: 600;
        color: var(--ink); letter-spacing: .02em; white-space: nowrap;
        opacity: 0; animation: chip-in .35s ease-out forwards; }
.chip .dot { width: 8px; height: 8px; border-radius: 50%; }
.arrow { color: #B9AE9F; font-size: .8rem; opacity: 0; animation: fade-in .3s ease-out forwards; }
@keyframes chip-in { from { opacity: 0; transform: translateY(6px) scale(.92); } to { opacity: 1; transform: none; } }
@keyframes fade-in { to { opacity: 1; } }

/* highlighted action words in recipe text: a marker stroke that sweeps from left to right */
.hl { background-repeat: no-repeat; background-size: 0% 100%; padding: 0 2px; border-radius: 3px;
      animation: sweep .5s ease-out forwards; }
@keyframes sweep { to { background-size: 100% 100%; } }

.legend { font-size: .8rem; color: var(--muted); display: flex; flex-wrap: wrap; gap: 4px 14px; margin: .2rem 0 .6rem; }
.legend span { display: inline-flex; align-items: center; gap: 5px; }
.legend i { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }

/* ---------- hero on the Recipe Analyzer page ---------- */
.hero { display: grid; grid-template-columns: 1.3fr 1fr; gap: 2.4rem; align-items: center;
        margin-bottom: 1.8rem; padding-bottom: 1.8rem; border-bottom: 1px solid var(--line); }
.hero .page-title { font-size: 2.8rem; }
.hero-stats { display: flex; gap: 2.2rem; margin-top: 1.4rem; flex-wrap: wrap; }
.hero-stats b { display: block; font-family: 'Fraunces', serif; font-size: 1.6rem; font-weight: 600; color: var(--ink); }
.hero-stats span { font-size: .8rem; color: var(--muted); }
.hero-card { background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 1rem 1.3rem 1.2rem; }
.hero-card img { display: block; width: 100%; max-width: 250px; height: auto; margin: 0 auto .4rem; }
.demo-text { font-size: .95rem; color: var(--ink); line-height: 1.8; margin-bottom: .5rem; }
@media (max-width: 820px) { .hero { grid-template-columns: 1fr; } .hero .page-title { font-size: 2.1rem; } }

/* ---------- complexity meter ---------- */
.meter { height: 10px; background: #EFE8DC; border-radius: 999px; overflow: hidden; margin: .8rem 0 .3rem; }
.meter-fill { height: 100%; background: var(--accent); border-radius: 999px;
              animation: grow 1.1s cubic-bezier(.2, .7, .2, 1) both; }
@keyframes grow { from { width: 0; } }
.meter-scale { display: flex; justify-content: space-between; font-size: .75rem; color: var(--muted); margin-bottom: .6rem; }

/* ---------- pipeline on the About page ---------- */
.pipeline { display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin: .4rem 0 1.6rem; }
.step { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 14px 14px 12px;
        position: relative; opacity: 0; animation: chip-in .5s ease-out forwards; }
.step .num { font-family: 'JetBrains Mono', monospace; font-size: .7rem; color: var(--accent); font-weight: 600; }
.step b { display: block; font-family: 'Fraunces', serif; font-weight: 600; font-size: 1.05rem; margin: .2rem 0; color: var(--ink); }
.step small { color: var(--muted); font-size: .8rem; line-height: 1.4; display: block; }
.step:not(:last-child)::after { content: "→"; position: absolute; right: -11px; top: 42%; color: #B9AE9F; }
@media (max-width: 820px) { .pipeline { grid-template-columns: 1fr; } .step::after { display: none; } }

/* ---------- "Try your recipe now" card ---------- */
.st-key-try-box { background: var(--card); border-radius: 16px; padding: .6rem .8rem .4rem; }
.try-title { font-family: 'Fraunces', serif; font-weight: 600; font-size: 1.7rem; color: var(--ink); margin: .2rem 0 .2rem; }
.try-text { color: var(--muted); font-size: .95rem; }
.live-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: var(--accent);
            margin-right: 6px; vertical-align: middle; animation: pulse 1.6s ease-in-out infinite; }
@keyframes pulse { 0%, 100% { opacity: 1; transform: scale(1); } 50% { opacity: .35; transform: scale(.7); } }
[data-testid="InputInstructions"] { display: none; }   /* hide the "Press Cmd+Enter" hint, we have a button */

/* ---------- project name at the top of the sidebar ---------- */
[data-testid="stSidebarNav"]::before {
  content: "Cooking Process Mining"; display: block; font-family: 'Fraunces', serif; font-size: 1.25rem;
  font-weight: 600; color: var(--ink); line-height: 1.25; margin: 0 .5rem 1rem; padding: 0 0 1rem 2.2rem;
  border-bottom: 1px solid var(--line); background: PAN_ICON no-repeat 0 1px / 26px 22px; }

/* ---------- sidebar card ---------- */
.side-card { margin-top: .6rem; padding: .9rem 1rem; border: 1px solid var(--line); border-radius: 12px;
             background: var(--card); font-size: .8rem; color: var(--muted); line-height: 1.5; }

@media (prefers-reduced-motion: reduce) {
  .chip, .arrow, .step, .meter-fill, .live-dot { animation: none !important; opacity: 1 !important; }
  .hl { animation: none !important; background-size: 100% 100% !important; }
}
</style>
"""

# Animation CSS that lives inside the pan drawings: rising steam, hopping food, flickering flame.
PAN_CSS = """<style>
.steam { fill: none; stroke: #C9BFB1; stroke-width: 3; stroke-linecap: round; opacity: 0;
         animation: steam 3.2s ease-in-out infinite; }
@keyframes steam { 0% { opacity: 0; transform: translateY(8px); } 40% { opacity: .9; }
                   100% { opacity: 0; transform: translateY(-16px); } }
.bit { animation: hop 1.8s ease-in-out infinite; }
@keyframes hop { 0%, 55%, 100% { transform: translateY(0); } 25% { transform: translateY(-20px); } }
.flame { transform-box: fill-box; transform-origin: 50% 100%; animation: flicker .9s ease-in-out infinite alternate; }
@keyframes flicker { from { transform: scaleY(.85); } to { transform: scaleY(1.08); } }
@media (prefers-reduced-motion: reduce) { .steam, .bit, .flame { animation: none; opacity: 1; } }
</style>"""

# A pan on a flame, drawn with simple shapes (viewBox 240 x 190).
PAN_SVG = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 190">{PAN_CSS}
  <path class="steam" d="M96 70 C86 60 106 50 96 38 C88 28 102 22 96 14"/>
  <path class="steam" style="animation-delay:1.1s" d="M120 66 C110 56 130 46 120 34 C112 24 126 18 120 10"/>
  <path class="steam" style="animation-delay:2.1s" d="M144 70 C134 60 154 50 144 38 C136 28 150 22 144 14"/>
  <circle class="bit" cx="100" cy="92" r="6" fill="#C8442F"/>
  <circle class="bit" style="animation-delay:.25s" cx="124" cy="90" r="5" fill="#6B7F3A"/>
  <circle class="bit" style="animation-delay:.5s" cx="146" cy="93" r="5" fill="#E0A030"/>
  <rect x="44" y="94" width="152" height="9" rx="4.5" fill="#3A342F"/>
  <path d="M50 100 H190 Q186 132 160 136 H80 Q54 132 50 100 Z" fill="#2A2622"/>
  <rect x="192" y="95" width="46" height="8" rx="4" fill="#2A2622"/>
  <g transform="translate(96 166)"><path class="flame" d="M0 0 C-8 -9 -3 -19 0 -25 C3 -19 8 -9 0 0 Z" fill="#E08A2E"/></g>
  <g transform="translate(120 166)"><path class="flame" style="animation-delay:.3s" d="M0 0 C-9 -10 -3 -22 0 -29 C3 -22 9 -10 0 0 Z" fill="#B4532A"/></g>
  <g transform="translate(144 166)"><path class="flame" style="animation-delay:.6s" d="M0 0 C-8 -9 -3 -19 0 -25 C3 -19 8 -9 0 0 Z" fill="#E08A2E"/></g>
  <rect x="66" y="168" width="108" height="6" rx="3" fill="#D8CFC1"/>
</svg>"""

# Small version for the sidebar: just the pan and one wisp of steam.
SMALL_PAN_SVG = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 190">{PAN_CSS}
  <path class="steam" style="stroke-width:14" d="M120 80 C105 66 135 52 120 36 C108 22 128 14 120 4"/>
  <path d="M30 100 H210 Q205 150 170 156 H70 Q35 150 30 100 Z" fill="#2A2622"/>
</svg>"""


def svg_url(svg: str) -> str:
    """An SVG drawing as a data URL, so it can be used as an image (st.html removes inline <svg>).
    CSS animations inside the SVG keep running when it is shown as an image."""
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def svg_img(svg: str, width: int, alt: str) -> str:
    return f"<img src='{svg_url(svg)}' width='{width}' alt='{alt}'>"


def apply() -> None:
    """Add the CSS to the page. Called once in streamlit_app.py, so it applies to every page."""
    st.html(CSS.replace("PAN_ICON", f"url({svg_url(SMALL_PAN_SVG)})"))


def page_header(kicker: str, title: str, intro: str = "") -> None:
    """Small coloured label + serif title + one-line description, used at the top of every page."""
    st.html(f"<div class='page-head'><div class='kicker'>{kicker}</div>"
            f"<div class='page-title'>{title}</div><div class='page-intro'>{intro}</div></div>")


def chip(action: str, color: str, delay: float) -> str:
    """One action as a rounded chip with a dot in its family colour. `delay` (seconds) staggers the pop-in."""
    return (f"<span class='chip' style='background:{color}14;border-color:{color}55;animation-delay:{delay:.2f}s'>"
            f"<span class='dot' style='background:{color}'></span>{action}</span>")


def arrow(delay: float) -> str:
    return f"<span class='arrow' style='animation-delay:{delay:.2f}s'>→</span>"


def highlight(text: str, color: str, delay: float) -> str:
    """A word with a marker-pen highlight in its family colour that sweeps in after `delay` seconds."""
    return (f"<span class='hl' style='background-image:linear-gradient({color}33,{color}33);"
            f"border-bottom:2px solid {color};animation-delay:{delay:.2f}s'>{text}</span>")


def hero() -> None:
    """Top of the Recipe Analyzer: the project idea in one animation (recipe text -> action sequence)."""
    words = [("Chop", "CHOP", "PREP"), ("fry", "FRY", "HEAT_FAT"),
             ("Add", "ADD", "COMBINE"), ("simmer", "SIMMER", "HEAT_WET")]
    marked = {}
    chips = []
    for i, (word, action, family) in enumerate(words):
        color = FAMILY_COLORS[family]
        start = 0.6 + 0.6 * i                       # the word is highlighted, then its chip appears
        marked[word] = highlight(word, color, start)
        if i > 0:
            chips.append(arrow(start + 0.2))
        chips.append(chip(action, color, start + 0.3))
    sentence = (f"“{marked['Chop']} the onions and {marked['fry']} them in oil. "
                f"{marked['Add']} the tomatoes and {marked['simmer']} for 10 minutes.”")
    st.html(f"""
<div class="hero">
  <div>
    <div class="kicker">Cooking process mining</div>
    <div class="page-title">Read any recipe as a sequence of techniques.</div>
    <div class="page-intro">Paste cooking instructions below. The extractor finds every cooking action, builds the
    recipe's preparation fingerprint, scores how complex the process is and finds recipes that are cooked the same way.</div>
    <div class="hero-stats">
      <div><b>229,189</b><span>Food.com recipes</span></div>
      <div><b>129</b><span>cooking actions</span></div>
      <div><b>29</b><span>cuisines compared</span></div>
    </div>
  </div>
  <div class="hero-card">
    {svg_img(PAN_SVG, 250, "A pan cooking on a flame")}
    <div class="demo-text">{sentence}</div>
    <div class="flow">{''.join(chips)}</div>
  </div>
</div>""")


def try_header() -> None:
    """Heading of the recipe input card on the Recipe Analyzer page."""
    st.html("<div class='kicker'><span class='live-dot'></span>Live demo</div>"
            "<div class='try-title'>Try your recipe now</div>"
            "<div class='try-text'>Paste the instructions of any recipe (from a cookbook, a food blog or your "
            "family's kitchen), one step per line, or start from an example. Then press <b>Analyse recipe</b>.</div>")


def meter(score: float) -> None:
    """Horizontal bar that fills up to the CPCI score (0-100)."""
    st.html(f"<div class='meter'><div class='meter-fill' style='width:{score:.0f}%'></div></div>"
            "<div class='meter-scale'><span>simple</span><span>complex</span></div>")


def pipeline(steps: list[tuple[str, str]]) -> None:
    """Numbered cards joined by arrows, appearing one after another (About page)."""
    cards = [f"<div class='step' style='animation-delay:{0.15 * i:.2f}s'><span class='num'>0{i + 1}</span>"
             f"<b>{title}</b><small>{text}</small></div>" for i, (title, text) in enumerate(steps)]
    st.html(f"<div class='pipeline'>{''.join(cards)}</div>")


def sidebar_card() -> None:
    with st.sidebar:
        st.html("<div class='side-card'>Cooking techniques and preparation patterns mined from 229,189 Food.com recipes.<br>"
                "Om Kumar Gupta · Divyansh Singh<br>IIIT Delhi</div>")
