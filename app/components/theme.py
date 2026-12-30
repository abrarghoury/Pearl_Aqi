"""Shared UI theme: colors, icons and global CSS. Presentation only."""
import re
import streamlit as st

# AQI category label -> (background, text on background)
CAT = {
    "Good": ("#4E7D4A", "#FFFFFF"),
    "Moderate": ("#D9A520", "#16264C"),
    "Unhealthy (Sensitive)": ("#B55A14", "#FFFFFF"),
    "Unhealthy": ("#B23A2E", "#FFFFFF"),
    "Very Unhealthy": ("#74427A", "#FFFFFF"),
    "Hazardous": ("#6E1F33", "#FFFFFF"),
}


def cat_colors(label: str):
    return CAT.get(label, CAT["Hazardous"])


_PATHS = {
    "pin": '<path d="M12 21s-7-6.1-7-11a7 7 0 0 1 14 0c0 4.9-7 11-7 11z"/><circle cx="12" cy="10" r="2.5"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="m8 12.5 2.8 2.8L16.5 9.5"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.01"/>',
    "alert": '<path d="M12 3 2.5 20h19z"/><path d="M12 10v4M12 17v.01"/>',
}


def icon(name: str, size: int = 20) -> str:
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" '
            f'style="vertical-align:middle;flex:none">{_PATHS[name]}</svg>')


def html(markup: str):
    # Indented lines would be read as Markdown code blocks, so strip them
    st.markdown(re.sub(r"(?m)^[ \t]+", "", markup), unsafe_allow_html=True)


_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Poppins:wght@600;700;800&display=swap');
:root{--navy:#16264C;--sand:#E9D6B1;--page:#F6EDDA;--card:#FFFAF0;--orange:#F58A1F;--muted:#56607A;
--shadow:0 8px 24px rgba(92,66,20,.13);}
html,body,.stApp,.stMarkdown,button,input{font-family:'Inter',system-ui,sans-serif;}
h1,h2,h3,h4,.disp{font-family:'Poppins','Inter',sans-serif!important;color:var(--navy);text-wrap:balance;}
.block-container{padding-top:3.5rem;padding-bottom:2rem;max-width:1180px;}
hr{border-color:var(--sand);margin:1.5rem 0;}
.card{background:var(--card);border:1px solid var(--sand);border-radius:16px;box-shadow:var(--shadow);}

section[data-testid="stSidebar"]{background:var(--navy);}
section[data-testid="stSidebar"] hr{border-color:rgba(233,214,177,.22);margin:14px 0;}
section[data-testid="stSidebar"] button{min-height:48px;border-radius:12px;white-space:nowrap;font-weight:600;
transition:transform .15s ease,background-color .15s ease;}
section[data-testid="stSidebar"] button p{font-size:14px;white-space:nowrap;}
section[data-testid="stSidebar"] button[kind="secondary"]{background:transparent;border:1px solid rgba(233,214,177,.28);color:var(--sand);}
section[data-testid="stSidebar"] button[kind="secondary"]:hover{background:rgba(233,214,177,.12);color:#fff;transform:translateX(3px);}
section[data-testid="stSidebar"] button[kind="primary"]{background:var(--orange);border-color:var(--orange);color:var(--navy);}
section[data-testid="stSidebar"] button:active{transform:scale(.98);}
button:focus-visible{outline:3px solid var(--orange)!important;outline-offset:2px;}

@keyframes rise{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
@keyframes fill{from{transform:scaleX(0)}to{transform:scaleX(1)}}
@keyframes shimmer{to{background-position:-200% 0}}
.rise{animation:rise .45s cubic-bezier(.2,.7,.2,1) both;}
.lift{transition:transform .18s ease;}.lift:hover{transform:translateY(-3px);}
.fill{transform-origin:left;animation:fill .7s .2s cubic-bezier(.2,.7,.2,1) both;}
.skel{border-radius:16px;margin-bottom:16px;background:linear-gradient(90deg,#EFE2C4 25%,#FAF3E3 50%,#EFE2C4 75%);
background-size:200% 100%;animation:shimmer 1.3s linear infinite;}

.hero{display:flex;flex-wrap:wrap;overflow:hidden;margin-bottom:20px;}
.hero-text{flex:1 1 320px;padding:28px 32px;}
.hero-img{flex:1 1 320px;width:100%;height:260px;object-fit:cover;object-position:center 55%;}
.scale{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px;}

@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important;}}
</style>
"""


def inject():
    st.markdown(_CSS, unsafe_allow_html=True)


def skeleton_html() -> str:
    return ('<div class="skel" style="height:260px"></div>'
            '<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:16px">'
            + '<div class="skel" style="height:190px"></div>' * 3 + '</div>')
