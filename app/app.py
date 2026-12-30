"""
app/app.py
Main Streamlit entry point.
Run: streamlit run app/app.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
import streamlit as st
from datetime import timedelta

from app.components import page_prediction, page_trend, page_shap, page_model_metrics, theme
from app.predict import run_prediction, get_aqi_category
from config.settings import settings

logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title            = f"AQI Forecast — {settings.CITY_NAME}",
    layout                = "wide",
    initial_sidebar_state = "expanded",
)

theme.inject()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

# Sidebar: current AQI, 3 din, pages aur models
def _render_sidebar(prediction: dict) -> str:
    with st.sidebar:

        # Logo / title
        st.markdown(
            f"""
            <div style="text-align:center; padding:16px 0 20px 0;">
                <div style="font-size:19px; font-weight:800; color:#FFF6E2; margin-top:8px;">
                    AQI Forecast
                </div>
                <div style="font-size:12px; color:#B9C0D4; margin-top:3px;">
                    {settings.CITY_NAME}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            "<hr style='border-color:rgba(233,214,177,.22); margin:0 0 16px 0;'>",
            unsafe_allow_html=True,
        )

        # Current AQI card
        current_aqi = int(prediction["latest_aqi"])
        category = get_aqi_category(prediction["latest_aqi"])
        bg, fg = theme.cat_colors(category["label"])
        latest_date = prediction["latest_date"].strftime("%d %b %Y")

        st.markdown(
            f"""
            <div style="
                background:rgba(255,250,240,.07);
                border:1px solid {bg};
                border-radius:12px;
                padding:16px;
                text-align:center;
                margin-bottom:16px;
            ">
                <div style="color:#B9C0D4; font-size:12px; font-weight:600;
                            letter-spacing:1px; margin-bottom:6px;">
                    Current AQI, {latest_date}
                </div>
                <div style="font-size:52px; font-weight:900;
                            color:#FFF6E2;line-height:1; margin-bottom:8px;">
                    {current_aqi}
                </div>
                <div style="
                    display:inline-block;
                    background:{bg};
                    color:{fg} !important;
                    padding:5px 16px;
                    border-radius:20px;
                    font-size:12px;
                    font-weight:700;
                ">
                    {category['label']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 3-day forecast rows
        st.markdown(
            "<div style='color:#B9C0D4; font-size:12px; font-weight:700; "
            "letter-spacing:1.5px; margin-bottom:8px;'>3-day forecast</div>",
            unsafe_allow_html=True,
        )

        pred_date = prediction["prediction_date"]
        day_dates = [
            pred_date,
            pred_date + timedelta(days=1),
            pred_date + timedelta(days=2),
        ]

        for key, date_obj in zip(["day1", "day2", "day3"], day_dates):
            d   = prediction[key]
            cat = d["category"]
            st.markdown(
                f"""
                <div style="
                    display:flex;
                    justify-content:space-between;
                    align-items:center;
                    padding:9px 12px;
                    margin-bottom:6px;
                    background:rgba(255,250,240,.07);
                    border-radius:8px;
                    border-left:4px solid {theme.cat_colors(cat['label'])[0]};
                ">
                    <span style="color:#E9D6B1; font-size:12px; font-weight:500;">
                        {date_obj.strftime('%d %b')}
                    </span>
                    <span style="display:flex; align-items:center; gap:6px;">
                        <span style="color:#FFF6E2; font-weight:800; font-size:15px;">
                            {int(d['aqi'])}
                        </span>
                        <span style="font-size:12px; color:#FFF6E2; font-weight:600;">
                            {cat['label']}
                        </span>
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            "<hr style='border-color:rgba(233,214,177,.22); margin:14px 0;'>",
            unsafe_allow_html=True,
        )

        # Navigation
        st.markdown(
            "<div style='color:#B9C0D4; font-size:12px; font-weight:700; "
            "letter-spacing:1.5px; margin-bottom:10px;'>Pages</div>",
            unsafe_allow_html=True,
        )

        pages = {
            "Predictive AQI Forecast":        "prediction",
            "Historical Trends & Patterns":   "trend",
            "Explainable AI (SHAP Insights)": "shap",
            "Model Performance & Evaluation": "metrics",
        }

        if "active_page" not in st.session_state:
            st.session_state.active_page = "prediction"

        for page_label, page_key in pages.items():
            is_active = st.session_state.active_page == page_key
            if st.button(
                page_label,
                key                 = f"nav_{page_key}",
                use_container_width = True,
                type                = "primary" if is_active else "secondary",
            ):
                st.session_state.active_page = page_key
                st.rerun()

        st.markdown(
            "<hr style='border-color:rgba(233,214,177,.22); margin:14px 0;'>",
            unsafe_allow_html=True,
        )

        # Active models
        metadata = prediction.get("model_metadata", [])
        if metadata:
            st.markdown(
                "<div style='color:#B9C0D4; font-size:12px; font-weight:700; "
                "letter-spacing:1.5px; margin-bottom:8px;'>Active models</div>",
                unsafe_allow_html=True,
            )
            label_map = {
                settings.TARGET_DAY1: "Day 1",
                settings.TARGET_DAY2: "Day 2",
                settings.TARGET_DAY3: "Day 3",
            }
            for m in metadata:
                target     = m.get("target", "")
                model_name = m.get("model_name", "—")
                version    = m.get("version",    "—")
                r2         = m.get("test_r2",    "—")
                day_label  = label_map.get(target, target)

                st.markdown(
                    f"""
                    <div style="
                        padding:8px 10px;
                        margin-bottom:5px;
                        background:rgba(255,250,240,.07);
                        border-radius:8px;
                        border:1px solid rgba(233,214,177,.22);
                    ">
                        <div style="display:flex; justify-content:space-between; margin-bottom:2px;">
                            <span style="color:#FFF6E2; font-size:12px; font-weight:600;">
                                {day_label}
                            </span>
                            <span style="color:#B9C0D4; font-size:12px;">{version}</span>
                        </div>
                        <div style="color:#B9C0D4; font-size:12px;">
                            {model_name}
                            <span style="color:#FFA84F; font-weight:600;"> R² {r2}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown(
            "<hr style='border-color:rgba(233,214,177,.22); margin:14px 0;'>",
            unsafe_allow_html=True,
        )

        # Refresh button
        if st.button("Refresh Data", use_container_width=True, type="secondary"):
            st.cache_data.clear()
            st.rerun()

        st.markdown(
            """
            <div style="text-align:center; color:#8F99B5; font-size:12px;
                        margin-top:16px; line-height:1.8;">
                Data: Open-Meteo API<br>
                Store: MongoDB Atlas<br>
                Models retrain daily
            </div>
            """,
            unsafe_allow_html=True,
        )

    return st.session_state.active_page


# ---------------------------------------------------------------------------
# Error screen
# ---------------------------------------------------------------------------

# Kuch phat jaye to ye screen
def _render_error(msg: str):
    st.markdown(
        f"""
        <div style="
            background:#FBE9E4;
            border:1px solid #B23A2E;
            border-radius:12px;
            padding:40px;
            text-align:center;
            margin-top:60px;
        ">
            <div style="color:#B23A2E; margin-bottom:16px;">{theme.icon("alert", 40)}</div>
            <div style="color:#8E2A20; font-size:18px; font-weight:700; margin-bottom:12px;">
                Pipeline Error
            </div>
            <div style="color:#16264C; font-size:14px; line-height:1.7;">{msg}</div>
            <div style="color:#56607A; font-size:13px; margin-top:20px;">
                Run feature pipeline → training pipeline → refresh.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

# Yahan se app chalti hai: data lao, sidebar, phir page
def main():
    loader = st.empty()
    loader.markdown(theme.skeleton_html(), unsafe_allow_html=True)
    with st.spinner("Loading predictions..."):
        try:
            prediction = run_prediction()
        except RuntimeError as e:
            loader.empty()
            _render_error(str(e))
            logger.error("Prediction failed: %s", e, exc_info=True)
            st.stop()
        except Exception as e:
            loader.empty()
            _render_error(f"Unexpected error: {e}")
            logger.error("Unexpected error: %s", e, exc_info=True)
            st.stop()

    loader.empty()

    active_page = _render_sidebar(prediction)

    if active_page == "prediction":
        page_prediction.render(prediction)
    elif active_page == "trend":
        page_trend.render(prediction)
    elif active_page == "shap":
        page_shap.render(prediction)
    elif active_page == "metrics":
        page_model_metrics.render(prediction)
    else:
        page_prediction.render(prediction)


if __name__ == "__main__":
    main()
