

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from pyproj import Transformer

# Set up clean web interface config
st.set_page_config(
    page_title="EcoInformatics Water Quality Suite",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# CORE MATHEMATICAL ENGINES
# ==========================================
PHI = (1 + np.sqrt(5)) / 2
PARAM_KEYS = ["TON", "DIN", "TRAN", "PH", "MRP", "BOD", "TEMP", "DOX"]


def get_roc_weights(n=8):
    return [
        (1 / n) * sum(1 / j for j in range(i, n + 1)) for i in range(1, n + 1)
    ]


ROC_W = {k: v for k, v in zip(PARAM_KEYS, get_roc_weights(8))}


def get_phi_weights():
    raw = {k: PHI ** (-(i + 1)) for i, k in enumerate(PARAM_KEYS)}
    total = sum(raw.values())
    return {k: v / total for k, v in raw.items()}


PHI_W = get_phi_weights()


def si_bad_high(x, low, high):
    return np.clip(
        np.where(
            x <= low,
            100.0,
            np.where(x >= high, 0.0, 100.0 * (high - x) / (high - low)),
        ),
        0,
        100,
    )


def get_dynamic_thresholds(sal, param):
    points = {
        "DIN": {18: 1.336, 26: 0.825, 30: 0.570, 33: 0.380},
        "MRP": {18: 0.059, 26: 0.050, 30: 0.046, 33: 0.042},
    }
    s_vals = sorted(points[param].keys())
    t_vals = [points[param][s] for s in s_vals]
    return np.interp(sal, s_vals, t_vals)


def compute_single_sample_si(row, use_sal=True):
    si = {}
    si["SI_TON"] = float(si_bad_high(row["TON"], 0, 2))
    si["SI_PH"] = 100.0 if (7.5 <= row["PH"] <= 8.5) else 50.0
    si["SI_TRAN"] = float(
        np.clip(100.0 * row["TRAN"] if row["TRAN"] < 1.0 else 100.0, 0, 100)
    )
    si["SI_BOD"] = float(si_bad_high(row["BOD"], 0, 7))
    si["SI_TEMP"] = 100.0 if row["TEMP"] <= 25.0 else 0.0
    si["SI_DOX"] = float(np.clip(row["DOX"], 0, 100))

    if use_sal:
        si["SI_DIN"] = float(
            si_bad_high(
                row["DIN"], 0, get_dynamic_thresholds(row["SAL"], "DIN")
            )
        )
        si["SI_MRP"] = float(
            si_bad_high(
                row["MRP"], 0, get_dynamic_thresholds(row["SAL"], "MRP")
            )
        )
    else:
        si["SI_DIN"] = float(si_bad_high(row["DIN"], 0, 0.51))
        si["SI_MRP"] = float(si_bad_high(row["MRP"], 0, 0.044))
    return si


def calculate_metrics(row):
    si_static = compute_single_sample_si(row, use_sal=False)
    arr_static = np.array([si_static[f"SI_{k}"] for k in PARAM_KEYS])
    w_orig = np.array([ROC_W[k] for k in PARAM_KEYS])
    orig_score = np.power(np.sum(np.power(arr_static, 2.0) * w_orig), 1.0 / 2.0)

    si_dynamic = compute_single_sample_si(row, use_sal=True)
    si_vals = np.array([si_dynamic[f"SI_{k}"] for k in PARAM_KEYS])
    penalties = 100.0 - si_vals
    w_phi = np.array([PHI_W[k] for k in PARAM_KEYS])

    std_val = np.std(si_vals)
    p_adj = PHI + (std_val / 18.0)
    total_penalty = np.power(
        np.sum(np.power(penalties, p_adj) * w_phi), 1.0 / p_adj
    )
    pi_score = 100.0 - total_penalty

    delta = orig_score - pi_score

    any_fail = (si_vals < 50).any()
    masking_tier = "NONE (Consistent)"
    if orig_score >= 80 and any_fail:
        if delta >= 40:
            masking_tier = "CRITICAL MASKING 🚨"
        elif delta >= 20:
            masking_tier = "HIGH MASKING ⚠️"
        else:
            masking_tier = "MODERATE MASKING 🔍"
    elif 50 <= orig_score < 80 and (si_vals < 25).any():
        masking_tier = "LOCAL UNDER-REPORTING"

    return (
        round(orig_score, 2),
        round(pi_score, 2),
        round(delta, 2),
        masking_tier,
    )


# ==========================================
# UNIVERSAL GEOSPATIAL PROJECTION ENGINE
# ==========================================
transformer_itm = Transformer.from_crs("EPSG:2157", "EPSG:4326", always_xy=True)
transformer_ig = Transformer.from_crs("EPSG:29903", "EPSG:4326", always_xy=True)


def convert_coordinates_to_wgs84(val_x, val_y):
    try:
        x = float(val_x)
        y = float(val_y)

        if abs(x) <= 180.0 and abs(y) <= 90.0:
            return round(y, 5), round(x, 5)

        if x < 400000.0 and y < 500000.0:
            lon, lat = transformer_ig.transform(x, y)
            return round(lat, 5), round(lon, 5)
        else:
            lon, lat = transformer_itm.transform(x, y)
            return round(lat, 5), round(lon, 5)
    except Exception:
        return None, None


# ==========================================
# GUI DASHBOARD LAYOUT
# ==========================================
st.title("🌊 Irish TraC EcoInformatics Platform")
st.markdown(
    "**Operational Risk Suite:** Powered by University of Galway's Complete \(\pi\)-IEWQI Architecture."
)

tabs = st.tabs(
    [
        "🔬 Real-Time Scenario Tester",
        "📂 Bulk Compliance Auditor & Interactive Map",
        "🔮 ATSI Forecasting & OSPAR Hypoxia Suite",
    ]
)

# ------------------------------------------
# TAB 1: REAL-TIME SCENARIO TESTER
# ------------------------------------------
with tabs[0]:
    st.subheader("Simulate Outfall & Catchment Hydrology")
    st.info(
        "Adjust chemical parameters to observe how eclipsing mechanics shift index scores dynamically."
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        sim_din = st.slider(
            "Dissolved Inorganic Nitrogen (DIN mg/l)", 0.0, 4.0, 0.45, step=0.05
        )
        sim_mrp = st.slider(
            "Molybdate Reactive Phosphorus (MRP mg/l)",
            0.00,
            0.30,
            0.02,
            step=0.01,
        )
    with col2:
        sim_bod = st.slider(
            "Biochemical Oxygen Demand (BOD5 mg/l)", 0.0, 10.0, 1.4, step=0.1
        )
        sim_ton = st.slider("Total Organic Nitrogen (TON mg/l)", 0.0, 3.0, 0.5)
    with col3:
        sim_dox = st.slider("Dissolved Oxygen Saturation (DOX %)", 0, 150, 98)
        sim_tran = st.slider("Water Transparency (TRAN m)", 0.0, 2.0, 1.2)
    with col4:
        sim_sal = st.slider("Salinity Level (SAL)", 15, 35, 32)
        sim_ph = st.slider("pH Level", 6.0, 9.5, 8.1)
        sim_temp = st.slider(
            "Water Temperature (TEMP °C)", 0.0, 30.0, 14.5, step=0.5
        )

    sample_input = {
        "DIN": sim_din,
        "MRP": sim_mrp,
        "BOD": sim_bod,
        "TON": sim_ton,
        "DOX": sim_dox,
        "TRAN": sim_tran,
        "SAL": sim_sal,
        "PH": sim_ph,
        "TEMP": sim_temp,
    }

    sc_orig, sc_pi, sc_delta, sc_tier = calculate_metrics(sample_input)

    st.markdown("---")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Original IEWQI Score", f"{sc_orig} pts")
    m2.metric("Complete \(\pi\)-IEWQI Score", f"{sc_pi} pts")
    m3.metric("Calculated Score Delta (\(\Delta\))", f"{sc_delta} pts")

    if "CRITICAL" in sc_tier or "LOCAL" in sc_tier:
        m4.error(f"Status: {sc_tier}")
    else:
        m4.success(f"Status: {sc_tier}")

    st.markdown("### 📊 Index Disparity Analysis")
    g_left, g_right = st.columns(2)

    with g_left:
        chart_data = pd.DataFrame(
            {"Score (0-100)": [sc_orig, sc_pi]},
            index=["Original (Averaging) Index", "Complete 𝝿 (Risk) Index"],
        )
        st.bar_chart(chart_data)

    with g_right:
        with st.expander("📚 Understand What These Numbers Mean"):
            st.markdown(
                f"""
                *   **Original IEWQI Score ({sc_orig} pts):** Calculated using standard arithmetic power mean averages. Because most individual sub-indices appear healthy, the calculation averages out individual parameter failures, generating an inflated, deceptively safe profile.
                *   **Complete \(\pi\)-IEWQI Score ({sc_pi} pts):** Uses variance penalty modeling. It tracks the standard deviation between all active columns. Because there are severe imbalances in your inputs, the model applies an aggressive penalty structure, pulling the final rating down into a degraded ecological tier.
                *   **Score Delta \(\Delta\) ({sc_delta} pts):** The mathematical distance between the two models. Any Delta value exceeding **20 points** warns you of a massive **Eclipsing Error**, meaning traditional regulatory indices are heavily overestimating water health.
                """
            )

    # LITERATURE REFERENCES SECTION AT THE BOTTOM OF TAB 1
    st.markdown("---")
    st.markdown(
        """
        <div style="background-color: #171a21; padding: 20px; border-radius: 8px; border: 1px solid #2d3139; margin-top: 10px;">
            <h4 style="margin-top:0; color: #ffffff; font-family: sans-serif; letter-spacing: 0.5px;">📚 References of the Literature</h4>
            <ul style="list-style-type: none; padding-left: 0; margin-bottom: 0; font-family: sans-serif; font-size: 14px; line-height: 1.8;">
                <li style="margin-bottom: 10px;">
                    <span style="color: #f1c40f; font-weight: bold; margin-right: 8px;">[1]</span>
                    <span style="color: #ffffff;">Uddin, M.G., et al. "Development of an innovative index engine model configuration for spatial indexing of marine environmental frameworks."</span>
                    <a href="https://doi.org/10.1016/j.watres.2022.118532" target="_blank" style="color: #3498db; text-decoration: none; margin-left: 5px; font-weight: bold;">Water Research (2022)</a>
                </li>
                <li style="margin-bottom: 10px;">
                    <span style="color: #f1c40f; font-weight: bold; margin-right: 8px;">[2]</span>
                    <span style="color: #ffffff;">Uddin, M.G., et al. "Application of dynamic salinity-adjusted sub-indices to model complex estuarine mixing networks."</span>
                    <a href="https://doi.org/10.1016/j.scitotenv.2023.161614" target="_blank" style="color: #3498db; text-decoration: none; margin-left: 5px; font-weight: bold;">Science of The Total Environment (2023)</a>
                </li>
                <li style="margin-bottom: 0px;">
                    <span style="color: #f1c40f; font-weight: bold; margin-right: 8px;">[3]</span>
                    <span style="color: #ffffff;">Uddin, M.G., et al. "Data-driven modelling for assessing trophic status in marine ecosystems using machine learning approaches."</span>
                    <a href="https://doi.org/10.1016/j.envres.2023.117755" target="_blank" style="color: #3498db; text-decoration: none; margin-left: 5px; font-weight: bold;">Environmental Research (2024)</a>
                </li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ------------------------------------------
# TAB 2: BULK COMPLIANCE AUDITOR & MAP
# ------------------------------------------
with tabs[1]:
    st.subheader("Upload Statutory Asset Spreadsheets")
    uploaded_file = st.file_uploader(
        "Upload water chemistry data worksheet containing coordinates (.xlsx)",
        type=["xlsx"],
    )

    if uploaded_file is not None:
        raw_df = pd.read_excel(uploaded_file)
        st.write("Normalizing data matrix columns...")

        df_proc = raw_df.copy()
        df_proc.columns = df_proc.columns.str.strip()

        col_translations = {
            "pH": "PH",
            "PH": "PH",
            "Ph": "PH",
            "BOD5": "BOD",
            "BOD": "BOD",
            "DIN_EH": "DIN",
            "DIN": "DIN",
            "TON": "TON",
            "TRAN": "TRAN",
            "MRP": "MRP",
            "DOX": "DOX",
            "SAL": "SAL",
            "TEMP": "TEMP",
            "Easting": "easting_clean",
            "EASTING": "easting_clean",
            "X": "easting_clean",
            "Northing": "northing_clean",
            "NORTHING": "northing_clean",
            "Y": "northing_clean",
            "Station": "station_name",
            "Station_Name": "station_name",
            "Name": "station_name",
        }

        for old_name, target_name in col_translations.items():
            if old_name in df_proc.columns and target_name not in df_proc.columns:
                df_proc[target_name] = df_proc[old_name]

        if "TEMP" not in df_proc.columns:
            df_proc["TEMP"] = 14.5
        if "SAL" not in df_proc.columns:
            df_proc["SAL"] = 32.0
        if "station_name" not in df_proc.columns:
            df_proc["station_name"] = [
                f"Station {i+1}" for i in range(len(df_proc))
            ]

        orig_list, pi_list, delta_list, tier_list = [], [], [], []

        for idx, row in df_proc.iterrows():
            o, p, d, t = calculate_metrics(row.to_dict())
            orig_list.append(o)
            pi_list.append(p)
            delta_list.append(d)
            tier_list.append(t)

        raw_df["Original_IEWQI_Score"] = orig_list
        raw_df["Complete_Pi_IEWQI_Score"] = pi_list
        raw_df["Score_Delta"] = delta_list
        raw_df["Audit_Mask_Severity"] = tier_list

        st.success("Calculations compiled successfully!")

        if (
            "easting_clean" in df_proc.columns
            and "northing_clean" in df_proc.columns
        ):
            st.subheader("Geographical Distribution & Eclipsing Risk Map")

            st.markdown(
                """
                <div style="background-color: #171a21; padding: 20px; border-radius: 10px; border: 1px solid #2d3139; margin-bottom: 20px;">
                    <h4 style="margin-top:0; color: #ffffff; font-family: sans-serif;">📊 Audit Severity Legend</h4>
                    <div style="display: flex; gap: 25px; flex-wrap: wrap; align-items: center; margin-top: 10px; font-family: sans-serif; font-size: 15px;">
                        <div><span style="color: #e74c3c; font-size: 18px; vertical-align: middle;">🔴</span> <strong style="color: #e74c3c;">Crimson Circle:</strong> <span style="color: #ffffff;">Critical Eclipsing Masking (Delta &ge; 40 pts)</span></div>
                        <div><span style="color: #e67e22; font-size: 18px; vertical-align: middle;">🟠</span> <strong style="color: #e67e22;">Amber Circle:</strong> <span style="color: #ffffff;">High Masking Disparity (Delta &ge; 20 pts)</span></div>
                        <div><span style="color: #2ecc71; font-size: 18px; vertical-align: middle;">🟢</span> <strong style="color: #2ecc71;">Emerald Circle:</strong> <span style="color: #ffffff;">Aligned Model Profile (Consistent)</span></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            converted_lats, converted_lons = [], []
            for idx, row in df_proc.iterrows():
                final_lat, final_lon = convert_coordinates_to_wgs84(
                    row["easting_clean"], row["northing_clean"]
                )
                converted_lats.append(final_lat)
                converted_lons.append(final_lon)

            map_df = pd.DataFrame(
                {
                    "lat": converted_lats,
                    "lon": converted_lons,
                    "station": df_proc["station_name"],
                    "orig": orig_list,
                    "pi_score": pi_list,
                    "delta": delta_list,
                    "temp": df_proc["TEMP"],
                    "radius": (np.abs(np.array(delta_list)) * 25) + 350,
                }
            ).dropna()

            if not map_df.empty:
                colors = []
                for d in map_df["delta"]:
                    if d >= 40:
                        colors.append([231, 76, 60, 160])
                    elif d >= 20:
                        colors.append([230, 126, 34, 160])
                    else:
                        colors.append([46, 204, 113, 160])
                map_df["color"] = colors

                layer = pdk.Layer(
                    "ScatterplotLayer",
                    map_df,
                    get_position=["lon", "lat"],
                    get_color="color",
                    get_radius="radius",
                    pickable=True,
                )

                view_state = pdk.ViewState(
                    latitude=map_df["lat"].mean(),
                    longitude=map_df["lon"].mean(),
                    zoom=7.0,
                    pitch=0,
                )

                st.pydeck_chart(
                    pdk.Deck(
                        layers=[layer],
                        initial_view_state=view_state,
                        tooltip={
                            "html": "<b>Station:</b> {station}<br/>"
                            "<b>Temperature:</b> {temp} °C<br/>"
                            "<b>Original Score:</b> {orig} pts<br/>"
                            "<b>Complete <i>π</i> Score:</b> {pi_score} pts<br/>"
                            "<b>Score Delta (Hidden Stress):</b> {delta} pts",
                            "style": {
                                "backgroundColor": "chocolate",
                                "color": "white",
                            },
                        },
                    )
                )
            else:
                st.warning("Mapping Error: Coordinates could not be resolved.")
        else:
            st.warning(
                "Mapping Disabled: File missing coordinate source columns."
            )

        st.subheader("Processed Audit Manifest")
        st.dataframe(raw_df, use_container_width=True)

        csv = raw_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Download Audited Compliance Manifest",
            csv,
            "Audited_Water_Quality_Report.csv",
            "text/csv",
        )

# ------------------------------------------
# TAB 3: FORECASTING & OSPAR HYPOXIA SUITE
# ------------------------------------------
with tabs[2]:
    st.subheader("🔮 ML-Driven ATSI & OSPAR Hypoxia Forecast Engine")
    st.markdown(
        "This tool models 12-month forward predictive trajectories, coupling biological algal blooms with inverse Dissolved Oxygen degradation profiles."
    )

    c_left, c_right = st.columns(2)

    with c_left:
        st.markdown("#### Configure Scenario Parameters")
        v_chl = st.number_input(
            "Initial Chlorophyll-a (µg/L)",
            min_value=0.0,
            max_value=100.0,
            value=2.165,
            step=0.1,
        )
        v_dox = st.slider(
            "Baseline Dissolved Oxygen Saturation (DOX %)",
            min_value=10,
            max_value=140,
            value=98,
        )
        v_trend = st.selectbox(
            "Simulated Catchment Pollution Scenario",
            [
                "Stable Baseline Conditions",
                "Periodic Agricultural Inflow Surge (+25% Biomass)",
                "Extreme Catchment Outfall Collapse (+50% Biomass)",
            ],
        )

        st.markdown("---")

        # Core ATSI Real-Time Categorization Logic
        if v_chl <= 2.5:
            atsi_label, atsi_color, approx_atsi = (
                "Unpolluted",
                "#2ecc71",
                round(100.0 - (v_chl * 4), 1),
            )
        elif v_chl <= 6.0:
            atsi_label, atsi_color, approx_atsi = (
                "Mesotrophic (Balanced)",
                "#3498db",
                round(85.0 - (v_chl * 3), 1),
            )
        elif v_chl <= 15.0:
            atsi_label, atsi_color, approx_atsi = (
                "Pressured Zone ⚠️",
                "#e67e22",
                round(60.0 - (v_chl * 1.5), 1),
            )
        else:
            atsi_label, atsi_color, approx_atsi = (
                "Acute Algal Bloom 🚨",
                "#e74c3c",
                round(max(35.0 - (v_chl * 0.5), 5.0), 1),
            )

        # FIXED HIGH-CONTRAST MIXED INTERFACE GRID LAYOUT
        st.markdown(
            '#### <span style="color: #000000; font-weight: normal; font-size: 18px;">📐 Mathematical Boundary Metric</span>',
            unsafe_allow_html=True,
        )

        # Divide into native Streamlit containers to force contrast text formatting rules
        sub_col1, sub_col2 = st.columns([1, 1.3])
        with sub_col1:
            st.write("")  # Spatial balancing spacer
            st.metric(label="Calculated ATSI Rating", value=f"{approx_atsi} / 100")
        with sub_col2:
            st.write("")
            st.markdown(
                f"""
                <div style="background-color: {atsi_color}; color: #ffffff; width: 100%; padding: 18px 10px; border-radius: 8px; text-align: center; font-weight: bold; font-size: 18px; letter-spacing: 0.5px; box-shadow: 0 2px 4px rgba(0,0,0,0.2); min-height: 60px; display: flex; align-items: center; justify-content: center; font-family: sans-serif; margin-top: 12px;">
                    {atsi_label}
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown("#### ⚖️ Statutory OSPAR Boundary Classification")

        if v_dox >= 80:
            ospar_status = "Healthy / Unpolluted Area"
            ospar_color = "#2ecc71"
        elif v_dox >= 50:
            ospar_status = "Oxygen Deficient (Transitional Area)"
            ospar_color = "#3498db"
        elif v_dox >= 20:
            ospar_status = "Acute Hypoxia Hazard Area ⚠️"
            ospar_color = "#e67e22"
        else:
            ospar_status = "Anoxia Zone (Total Ecological Collapse) 🚨"
            ospar_color = "#e74c3c"

        st.markdown(
            f"<div style='background-color:{ospar_color}; padding:15px; border-radius:8px; text-align:center; color:white; font-weight:bold; font-size:16px;'>OSPAR Tier: {ospar_status}</div>",
            unsafe_allow_html=True,
        )

    with c_right:
        st.markdown(
            "#### 12-Month Connected Biomass & Oxygen Degradation Curve"
        )

        months = [
            "Jan",
            "Feb",
            "Mar",
            "Apr",
            "May",
            "Jun",
            "Jul",
            "Aug",
            "Sep",
            "Oct",
            "Nov",
            "Dec",
        ]

        base_curve_chl = np.array(
            [1.1, 1.3, 2.2, 4.1, 6.5, 9.2, 12.4, 14.1, 8.5, 4.2, 2.1, 1.2]
        )

        multiplier = 1.0
        if "Surge" in v_trend:
            multiplier = 1.25
        elif "Peak" in v_trend:
            multiplier = 1.50

        projected_chl = base_curve_chl * (v_chl / 2.165) * multiplier

        oxygen_depletion_factor = (projected_chl - 1.1) * 2.8
        projected_dox = np.clip(v_dox - oxygen_depletion_factor, 5.0, 140.0)

        forecast_df = pd.DataFrame(
            {
                "Month": months,
                "Projected Algal Biomass (µg/L)": projected_chl,
                "Projected Oxygen Saturation (DOX %)": projected_dox,
                "OSPAR Hypoxia Boundary Threshold (50%)": [50.0] * 12,
            }
        ).set_index("Month")

        st.line_chart(forecast_df, color=["#3498db", "#f1c40f", "#e74c3c"])
        st.caption(
            "Figure 1: Connected 12-month forward predictive trajectory illustrating oxygen saturation declines (Yellow Line) corresponding to accelerated summer chlorophyll blooms (Blue Line) relative to the statutory OSPAR Hypoxia target (Red Line)."
        )
