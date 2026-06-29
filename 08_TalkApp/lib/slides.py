"""Shared slide-deck framework for the theory pages.

Design tokens are adapted from the project's Streamlit reference deck
(2026-06-random-forest) so the talk apps look consistent. We render **one slide
at a time** with Prev/Next + a slide counter (a stage deck, not a long scroll),
keeping a plain-Markdown fallback so a broken HTML block can never kill the deck.
"""

from __future__ import annotations

import streamlit as st

# --------------------------------------------------------------------------- #
# Self-contained CSS injected into each slide's iframe.
# --------------------------------------------------------------------------- #
SLIDE_CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
:root{
  --bg-base:#0B0E14; --bg-surface:#151921; --bg-elevated:#1C2230; --bg-inset:#111520;
  --border:#2D333B; --border-accent:#3B4252;
  --text-primary:#E6EDF3; --text-secondary:#9CA3AF; --text-tertiary:#6B7280;
  --accent:#60A5FA; --accent-dim:rgba(96,165,250,.12); --accent2:#A78BFA;
  --green:#34D399; --green-dim:rgba(52,211,153,.10);
  --amber:#FBBF24; --amber-dim:rgba(251,191,36,.10);
  --rose:#F87171; --rose-dim:rgba(248,113,113,.10);
  --font-sans:'Inter',system-ui,-apple-system,sans-serif;
  --font-mono:'JetBrains Mono','Fira Code','Consolas',monospace;
  --sp-2:.5rem; --sp-3:.75rem; --sp-4:1rem; --sp-5:1.25rem; --sp-6:1.5rem; --sp-8:2rem; --sp-10:2.5rem;
  --radius-md:10px; --radius-lg:14px;
}
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html{font-size:17px;-webkit-font-smoothing:antialiased}
body{font-family:var(--font-sans);background:var(--bg-base);color:var(--text-primary);line-height:1.7}
.slide{background:var(--bg-surface);border:1px solid var(--border);border-radius:var(--radius-lg);
  padding:var(--sp-10) var(--sp-8);box-shadow:0 4px 14px rgba(0,0,0,.35);position:relative;
  min-height:560px;animation:fadeUp .35s ease both;max-width:1000px;margin:0 auto}
@keyframes fadeUp{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:translateY(0)}}
.slide-num{position:absolute;top:var(--sp-4);right:var(--sp-6);font-size:.75rem;color:var(--text-tertiary);
  font-weight:600;letter-spacing:.04em;text-transform:uppercase}
.slide h1{font-size:2.4rem;font-weight:800;letter-spacing:-.02em;line-height:1.15;margin-bottom:var(--sp-2)}
.slide .subtitle{font-size:1.35rem;font-weight:500;color:var(--accent);margin-bottom:var(--sp-6)}
.slide h2{font-size:1.6rem;font-weight:700;color:var(--accent);margin-top:var(--sp-6);margin-bottom:var(--sp-4);
  padding-bottom:var(--sp-2);border-bottom:2px solid var(--border-accent)}
.slide h3{font-size:1.2rem;font-weight:600;margin-top:var(--sp-5);margin-bottom:var(--sp-3)}
.slide p{font-size:1.1rem;margin-bottom:var(--sp-4);line-height:1.7}
.slide ul,.slide ol{margin-left:var(--sp-5);margin-bottom:var(--sp-4)}
.slide li{font-size:1.1rem;margin-bottom:var(--sp-3);line-height:1.6}
.slide li::marker{color:var(--accent)}
.slide strong{font-weight:600;color:var(--text-primary)}
.hl{color:var(--accent);font-weight:600}
.hl-green{color:var(--green);font-weight:600}
.hl-purple{color:var(--accent2);font-weight:600}
.math{background:var(--bg-elevated);border-left:3px solid var(--accent);border-radius:6px;
  padding:var(--sp-4) var(--sp-5);margin:var(--sp-4) 0;font-family:var(--font-mono);
  font-size:1.05rem;line-height:1.8;overflow-x:auto}
.concept-card{background:var(--accent-dim);border:1px solid rgba(96,165,250,.20);border-radius:var(--radius-md);
  padding:var(--sp-5) var(--sp-6);margin:var(--sp-5) 0}
.concept-card h3{margin-top:0;color:var(--accent)}
.callout{border-radius:var(--radius-md);padding:var(--sp-4) var(--sp-5);margin:var(--sp-5) 0;
  font-size:1.05rem;line-height:1.6;display:flex;gap:var(--sp-3);align-items:flex-start}
.callout .icon{font-size:1.4rem;flex-shrink:0}.callout p{margin:0}
.callout-tip{background:var(--green-dim);border:1px solid rgba(52,211,153,.25)}.callout-tip .icon{color:var(--green)}
.callout-warn{background:var(--amber-dim);border:1px solid rgba(251,191,36,.25)}.callout-warn .icon{color:var(--amber)}
.callout-note{background:var(--accent-dim);border:1px solid rgba(96,165,250,.20)}.callout-note .icon{color:var(--accent)}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:var(--sp-6);margin:var(--sp-5) 0}
.epigraph{font-style:italic;color:var(--text-secondary);border-left:3px solid var(--accent2);
  padding:var(--sp-3) var(--sp-5);margin:var(--sp-6) 0;font-size:1.15rem;line-height:1.6}
/* layer diagram (CNN) */
.netflow{display:flex;flex-wrap:wrap;gap:var(--sp-2);align-items:center;margin:var(--sp-4) 0;font-family:var(--font-mono);font-size:.95rem}
.layer{background:var(--bg-elevated);border:1px solid var(--border-accent);border-radius:6px;padding:.4rem .7rem;white-space:nowrap}
.layer.down{border-left:3px solid var(--accent)}
.layer.up{border-left:3px solid var(--green)}
.layer.skip{border-left:3px solid var(--accent2)}
.arrow{color:var(--text-tertiary)}
.grid-demo{display:grid;grid-template-columns:repeat(7,1fr);gap:3px;max-width:360px;margin:var(--sp-4) 0}
.grid-demo div{aspect-ratio:1;background:var(--bg-elevated);border:1px solid var(--border);border-radius:3px}
.grid-demo div.kernel{background:var(--accent-dim);border-color:var(--accent)}
.grid-demo div.hit{background:var(--green-dim);border-color:var(--green)}
.footer{text-align:center;font-size:.9rem;color:var(--text-tertiary);margin-top:var(--sp-6);
  padding-top:var(--sp-4);border-top:1px solid var(--border)}
"""


def _wrap(slide_html: str) -> str:
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<style>{SLIDE_CSS}</style></head><body>{slide_html}</body></html>"
    )


def render_deck(deck_key: str, slides: list[str], height: int = 640) -> None:
    """Render a one-slide-at-a-time deck with Prev/Next nav and a counter.

    ``slides`` is a list of HTML fragments (each typically a ``<section class=
    'slide'>``). State is kept per ``deck_key`` so multiple decks coexist.
    """
    n = len(slides)
    idx_key = f"slide_idx_{deck_key}"
    st.session_state.setdefault(idx_key, 0)
    # Clamp in case the deck length changed on reload.
    st.session_state[idx_key] = max(0, min(st.session_state[idx_key], n - 1))
    idx = st.session_state[idx_key]

    # --- Navigation ------------------------------------------------------- #
    prev_col, mid_col, next_col = st.columns([1, 3, 1])
    with prev_col:
        if st.button("← Prev", key=f"{deck_key}_prev", use_container_width=True, disabled=idx == 0):
            st.session_state[idx_key] = max(0, idx - 1)
            st.rerun()
    with next_col:
        if st.button("Next →", key=f"{deck_key}_next", use_container_width=True, disabled=idx >= n - 1):
            st.session_state[idx_key] = min(n - 1, idx + 1)
            st.rerun()
    with mid_col:
        # Jump-to-slide selector doubles as the counter.
        chosen = st.select_slider(
            "Slide", options=list(range(n)),
            value=idx, format_func=lambda i: f"{i + 1} / {n}",
            key=f"{deck_key}_slider", label_visibility="collapsed",
        )
        if chosen != idx:
            st.session_state[idx_key] = chosen
            st.rerun()

    # --- Slide ------------------------------------------------------------ #
    try:
        st.components.v1.html(_wrap(slides[idx]), height=height, scrolling=True)
    except Exception:  # noqa: BLE001 — never let a fancy slide kill the deck
        st.markdown("⚠️ HTML slide failed to render — showing fallback text.")
        st.markdown(_strip_html(slides[idx]))


def _strip_html(html: str) -> str:
    """Very rough HTML→text fallback so the deck degrades to readable Markdown."""
    import re

    text = re.sub(r"<br\s*/?>", "\n", html)
    text = re.sub(r"</(p|li|h1|h2|h3|div|section)>", "\n", text)
    text = re.sub(r"<li[^>]*>", "- ", text)
    text = re.sub(r"<[^>]+>", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()
