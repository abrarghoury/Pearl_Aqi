"""
app/components/page_prediction.py
Page 1 — 3-Day AQI Forecast Dashboard (Day 1, 2, 3 cards + alerts)
"""

import streamlit as st
from datetime import timedelta
from app.predict import get_aqi_category
from app.components import theme


# Upar wala banner: left text, right image
def _hero_banner_html(prediction: dict) -> str:
    current_aqi = int(prediction["latest_aqi"])
    label = get_aqi_category(prediction["latest_aqi"])["label"]
    bg, fg = theme.cat_colors(label)
    latest_date = prediction["latest_date"].strftime("%d %b %Y")
    image_url = "https://images.pexels.com/photos/37292055/pexels-photo-37292055.jpeg?auto=compress&w=1200"
    return f"""
    <div class="card hero rise">
    <div class="hero-text">
    <div style="display:flex;gap:6px;align-items:center;color:#9A4F08;font-weight:600;font-size:14px;">{theme.icon("pin", 18)} Istanbul, Turkey</div>
    <div class="disp" style="font-size:34px;font-weight:800;line-height:1.15;margin:10px 0 8px;">3-day air quality forecast</div>
    <div style="color:#56607A;font-size:14px;margin-bottom:18px;">Last updated: {latest_date}</div>
    <div style="display:flex;flex-wrap:wrap;gap:12px;align-items:center;">
    <span class="disp" style="font-size:18px;font-weight:700;">Current AQI: {current_aqi}</span>
    <span style="background:{bg};color:{fg};padding:6px 14px;border-radius:20px;font-size:13px;font-weight:700;">{label}</span>
    </div></div>
    <img class="hero-img" src="{image_url}" width="1200" height="800" alt="Istanbul skyline">
    </div>
    """


# Ek din ka card aur uski gauge bar
def _prediction_card(relative_label, full_date_label, aqi_value, category, confidence, order) -> str:
    bg, fg = theme.cat_colors(category["label"])
    pct = min(100, max(0, (aqi_value / 500) * 100))
    ticks = "".join(
        f'<span style="position:absolute;left:{v / 5}%;transform:translateX(-{v / 5}%);">{v}</span>'
        for v in (0, 100, 200, 300, 500)
    )
    return f"""
    <div class="rise" style="animation-delay:{order * 0.08}s;">
    <div class="card lift" style="padding:20px;border-top:6px solid {bg};margin-bottom:12px;">
    <div style="font-size:13px;color:#56607A;font-weight:600;">{relative_label}</div>
    <div style="font-size:15px;font-weight:700;">{full_date_label}</div>
    <div class="disp" style="font-size:48px;font-weight:800;line-height:1.2;margin:8px 0;">{int(round(aqi_value))}</div>
    <span style="display:inline-block;background:{bg};color:{fg};padding:4px 12px;border-radius:16px;font-size:12px;font-weight:700;white-space:nowrap;">{category["label"]}</span>
    <div style="font-size:13px;color:#56607A;margin:10px 0 14px;">Confidence: <b style="color:#16264C;">{confidence}</b></div>
    <div style="background:#EFE2C4;border-radius:6px;height:8px;overflow:hidden;">
    <div class="fill" style="width:{pct:.1f}%;background:{bg};height:8px;border-radius:6px;"></div></div>
    <div style="position:relative;height:18px;font-size:11px;color:#56607A;margin-top:3px;">{ticks}</div>
    </div></div>
    """


# Category ke hisab se mashwara
def _health_advisory(label: str) -> dict:
    # What people should actually do based on AQI category
    advisories = {
        "Good": {
            "icon": "check",
            "text": "Air quality is satisfactory. Enjoy outdoor activities.",
        },
        "Moderate": {
            "icon": "info",
            "text": "Acceptable air quality. Unusually sensitive people should limit prolonged outdoor exertion.",
        },
        "Unhealthy (Sensitive)": {
            "icon": "info",
            "text": "Sensitive groups (elderly, children, asthma) should reduce outdoor activity.",
        },
        "Unhealthy": {
            "icon": "alert",
            "text": "Everyone may begin to experience health effects. Limit outdoor exertion.",
        },
        "Very Unhealthy": {
            "icon": "alert",
            "text": "Health alert — everyone should avoid prolonged outdoor activity.",
        },
        "Hazardous": {
            "icon": "alert",
            "text": "Health emergency. Avoid all outdoor activity. Wear N95 if must go out.",
        },
    }
    return advisories.get(label, advisories["Moderate"])


# Mashwaray wala dabba
def _advisory_box_html(advisory: dict, worst_label: str) -> str:
    color = theme.cat_colors(worst_label)[0]
    return f"""
    <div class="card rise" style="display:flex;gap:14px;align-items:center;padding:18px 20px;border-left:6px solid {color};">
    <span style="color:{color};display:flex;">{theme.icon(advisory["icon"], 28)}</span>
    <div style="font-size:15px;line-height:1.5;"><b>{worst_label}:</b> {advisory["text"]}</div>
    </div>
    """


# Main forecast page
def render(prediction: dict):
    """
    Main render function called by app.py.
    prediction dict comes directly from predict.run_prediction().
    """
    theme.html(_hero_banner_html(prediction))

    # Pull confidence levels from model metadata
    confidence_map = {
        m["target"]: m.get("confidence", "—")
        for m in prediction.get("model_metadata", [])
    }

    pred_date = prediction["prediction_date"]

    # Full, human-readable date shown on each card, e.g. "1 July 2026"
    def _full_date(d):
        day = str(d.day)  # no leading zero, e.g. "1" not "01"
        return f"{day} {d.strftime('%B %Y')}"

    day_configs = [
        {
            "key":             "day1",
            "relative_label":  "Day 1",
            "full_date_label": _full_date(pred_date),
            "confidence":      confidence_map.get("aqi_day1", "High"),
        },
        {
            "key":             "day2",
            "relative_label":  "Day 2",
            "full_date_label": _full_date(pred_date + timedelta(days=1)),
            "confidence":      confidence_map.get("aqi_day2", "Moderate"),
        },
        {
            "key":             "day3",
            "relative_label":  "Day 3",
            "full_date_label": _full_date(pred_date + timedelta(days=2)),
            "confidence":      confidence_map.get("aqi_day3", "Low"),
        },
    ]

    # Render 3 cards side by side
    cols = st.columns(3, gap="medium")

    for order, (col, cfg) in enumerate(zip(cols, day_configs)):
        data = prediction[cfg["key"]]
        with col:
            theme.html(_prediction_card(
                cfg["relative_label"], cfg["full_date_label"], data["aqi"],
                data["category"], cfg["confidence"], order,
            ))

    st.markdown("<div style='margin-top:10px;'></div>", unsafe_allow_html=True)

    # Worst-case category across 3 days drives the alert banner
    all_labels = [prediction[k]["category"]["label"] for k in ["day1", "day2", "day3"]]
    all_labels.append(get_aqi_category(prediction["latest_aqi"])["label"])
    severity_order = [
        "Good", "Moderate", "Unhealthy (Sensitive)",
        "Unhealthy", "Very Unhealthy", "Hazardous",
    ]
    worst_label = max(all_labels, key=lambda l: severity_order.index(l))
    advisory    = _health_advisory(worst_label)

    st.markdown("---")
    st.markdown("### Health advisory")
    theme.html(_advisory_box_html(advisory, worst_label))

    # AQI reference scale at the bottom
    st.markdown("---")
    st.markdown("### AQI scale")

    scale_items = [
        ("0–50", "Good"), ("51–100", "Moderate"), ("101–150", "Unhealthy (Sensitive)"),
        ("151–200", "Unhealthy"), ("201–300", "Very Unhealthy"), ("301–500", "Hazardous"),
    ]
    cells = "".join(
        f'<div class="lift" style="background:{theme.cat_colors(label)[0]};color:{theme.cat_colors(label)[1]};'
        f'border-radius:12px;padding:12px 8px;text-align:center;font-size:12px;font-weight:600;">'
        f'<div class="disp" style="font-size:16px;font-weight:700;color:inherit!important;">{rng}</div>{label}</div>'
        for rng, label in scale_items
    )
    theme.html(f'<div class="scale">{cells}</div>')
