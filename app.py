import streamlit as st
import numpy as np
import core as m

st.set_page_config(page_title="Digital Twin", layout="wide")
st.title("Digital Twin / Predictive Degradation")

# Sidebar inputs
st.sidebar.header("Inputs")
fabric = st.sidebar.selectbox("Fabric", ["Cotton", "Silk", "Wool"], index=0)
projection_years = st.sidebar.slider("Projection years", 1, 100, 5)

w_mech = st.sidebar.slider("w_mech", 0.0, 3.0, 1.0, 0.1)
w_chem = st.sidebar.slider("w_chem", 0.0, 3.0, 1.0, 0.1)
w_bio  = st.sidebar.slider("w_bio", 0.0, 3.0, 1.0, 0.1)
w_light = st.sidebar.slider("w_light", 0.0, 3.0, 1.0, 0.1)

bg_choice = st.sidebar.selectbox("Light background", ["ignore", "black", "white"], index=0)
dose_limit = st.sidebar.number_input("Dose limit (Mlx·h)", min_value=0.0, value=50.0, step=1.0)

st.sidebar.markdown("---")
use_api = st.sidebar.checkbox("Use API data (if authorized)", value=True)
sample_n = st.sidebar.slider("Sample points (fallback)", 10, 200, 30, 5)

# Session init
if "data_ready" not in st.session_state:
    st.session_state.data_ready = False
    st.session_state.df_sensor = None
    st.session_state.rh_series = None
    st.session_state.temp_series = None
    st.session_state.timestamps = None
    st.session_state.data_source = None


def load_data():
    """
    Loads data from API if possible; otherwise falls back to sample.
    Never crashes the app.
    """
    if use_api:
        try:
            m.download_raspberry_readings(output_file=m.SENSOR_DATA_FILE)
            df, rh, temp, ts = m.process_sensor_json(m.SENSOR_DATA_FILE)
            return df, rh, temp, ts, "API"
        except m.ApiUnauthorizedError:
            # guaranteed fallback
            df, rh, temp, ts = m.sample_sensor_data(n=sample_n)
            return df, rh, temp, ts, "SAMPLE (API 401 Unauthorized)"
        except Exception as e:
            df, rh, temp, ts = m.sample_sensor_data(n=sample_n)
            return df, rh, temp, ts, f"SAMPLE (API error: {e})"
    else:
        df, rh, temp, ts = m.sample_sensor_data(n=sample_n)
        return df, rh, temp, ts, "SAMPLE (toggle off)"


colA, colB = st.columns([1, 1])

with colA:
    if st.button("Load data"):
        with st.spinner("Loading data..."):
            df_sensor, rh_series, temp_series, timestamps, src = load_data()

        st.session_state.df_sensor = df_sensor
        st.session_state.rh_series = rh_series
        st.session_state.temp_series = temp_series
        st.session_state.timestamps = timestamps
        st.session_state.data_source = src
        st.session_state.data_ready = True

with colB:
    if st.session_state.data_ready:
        st.info(f"Data source: **{st.session_state.data_source}**")
    else:
        st.info("Press **Load data** first.")

if st.session_state.data_ready:
    st.subheader("Sensor data (preview)")
    st.dataframe(st.session_state.df_sensor.head(30))

st.markdown("---")

if st.button("Run simulation"):
    if not st.session_state.data_ready:
        st.error("Press **Load data** first.")
        st.stop()

    rh_series = st.session_state.rh_series
    temp_series = st.session_state.temp_series
    timestamps = st.session_state.timestamps

    avg_temp = float(np.mean(temp_series))

    with st.spinner("Running simulation..."):
        res = m.run_full_simulation(
            fabric=fabric,
            avg_temp=avg_temp,
            rh_series=rh_series,
            timestamps=timestamps,
            effect_model="offset",
            w_mech=w_mech,
            w_chem=w_chem,
            w_bio=w_bio,
            w_light=w_light,
            bg_choice=bg_choice,
            dose_limit=dose_limit,
            projection_years=projection_years,
            make_plots=True,
            output_file=m.OUTPUT_JSON_FILE
        )

    st.success(f"Done ✅ Output JSON saved as {m.OUTPUT_JSON_FILE}")

    # Show plots (images)
    st.subheader("RH Comparison")
    st.pyplot(res["fig_rh"])

    st.subheader("Degradation per Scenario")
    st.pyplot(res["fig_deg"])

    st.subheader("Output JSON")
    st.json(res["output_json"])