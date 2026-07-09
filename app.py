import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from google import genai
from google.genai import types

# 1. Page Configuration
st.set_page_config(
    page_title="Geospatial Analytics Studio",
    layout="wide"
)

st.title("Intelligent Satellite & Geospatial Image Metadata Analytics Engine")
st.write("Process multi-spectral satellite metadata fields, isolate environmental stress markers, and formulate automated land-mitigation playbooks.")

# 2. Sidebar Configuration for System Authentication
st.sidebar.header("System Authentication")
api_key = st.sidebar.text_input("Enter Gemini API Key (Starts with AIzaSy):", type="password")

st.sidebar.markdown("""
### Geospatial Data Pipeline:
1. Metadata Ingestion: Simulates coordinate grid streams with localized telemetry indices.
2. Stress Isolation: Flags regions breaching safe agricultural and moisture scales.
3. Spatial Distribution: Plots high-resolution multivariate regional health charts.
4. Agritech Remediation: AI drafts data-grounded land-recovery blueprints.
""")

st.write("---")

# 3. Structural Geospatial Data Generation Engine
@st.cache_data
def generate_geospatial_stream():
    np.random.seed(42)
    zones = [f"ZONE-{i:03d}" for i in range(1, 21)]
    
    # Generate geographic coordinate grids with matching climate indicators
    latitudes = np.random.uniform(28.5, 30.5, size=20)
    longitudes = np.random.uniform(70.5, 72.5, size=20)
    
    # NDVI scale balances from 0.0 (dead/rock) to 1.0 (dense healthy forest)
    ndvi_values = [0.65, 0.72, 0.18, 0.61, 0.58, 0.22, 0.69, 0.74, 0.15, 0.63, 
                   0.70, 0.55, 0.21, 0.67, 0.71, 0.60, 0.19, 0.64, 0.68, 0.57]
    
    soil_moisture_pct = [42, 48, 12, 39, 35, 15, 45, 51, 9, 41, 
                         47, 33, 14, 43, 49, 38, 11, 40, 44, 36]
    
    df = pd.DataFrame({
        "ZoneID": zones,
        "Latitude": latitudes,
        "Longitude": longitudes,
        "NDVI": ndvi_values,
        "SoilMoisturePct": soil_moisture_pct
    })
    return df

geospatial_df = generate_geospatial_stream()

st.subheader("1. Inbound Satellite Remote-Sensing Ledger")
st.write("Continuous coordinates telemetry capturing vegetation indexes and environmental markers:")
st.dataframe(geospatial_df, use_container_width=True)

# 4. Feature Engineering & Environmental Anomaly Matrix
st.write("---")
st.subheader("2. Regional Spatial Stress Vector Mapping")

# Programmatically flag locations under severe ecological or crop health stress
NDVI_ALERT_THRESHOLD = 0.30

geospatial_df["EcologicalStatus"] = geospatial_df["NDVI"].apply(
    lambda x: "Severe Aridity / Stress" if x < NDVI_ALERT_THRESHOLD else "Optimal Health"
)

col1, col2 = st.columns([1, 1])

with col1:
    st.write("### Spatial Coordinate Stress Matrix")
    fig = px.scatter(
        geospatial_df,
        x="Longitude",
        y="Latitude",
        color="EcologicalStatus",
        size="SoilMoisturePct",
        hover_data=["ZoneID", "NDVI"],
        title="Geospatial Stress Map Grid (Size = Soil Moisture Volume %)",
        template="plotly_dark",
        color_discrete_map={"Optimal Health": "#00CC96", "Severe Aridity / Stress": "#EF553B"}
    )
    # Improve visual spacing to match geographic coordinate orientations
    fig.update_layout(xaxis_title="Longitude Coordinate", yaxis_title="Latitude Coordinate")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.write("### Critical Resource Allocation Index")
    critical_zones = geospatial_df[geospatial_df["EcologicalStatus"] == "Severe Aridity / Stress"]
    st.write(f"System identified **{len(critical_zones)} high-stress quadrants** requiring immediate field intervention:")
    st.dataframe(critical_zones, use_container_width=True)

# 5. Automated AI Agritech Playbook Formulation
st.write("---")
st.subheader("3. Autonomous Regional Remediation Strategy Center")
st.write("Isolate a high-stress spatial coordinate to direct AI generation of automated land recovery strategies:")

selected_zone = st.selectbox("Select target high-stress land sector ID:", critical_zones["ZoneID"].unique())
target_zone_profile = critical_zones[critical_zones["ZoneID"] == selected_zone].iloc[0]

if st.button("Formulate Agritech Field Directives"):
    if not api_key:
        st.error("Please provide a valid Gemini API key starting with 'AIzaSy' in the sidebar configuration layout.")
    else:
        with st.spinner("Compiling multi-spectral imagery metrics, running geological evaluations, and mapping coordinates..."):
            try:
                client = genai.Client(api_key=api_key)
                
                # Bundle structured numerical coordinate matrices straight into system prompts
                agritech_context = f"""
                You are an expert Geospatial Data Scientist, Precision Agriculture Specialist, and Environmental Remediation Engineer.
                Review the following multi-spectral satellite telemetry metadata isolated for a high-risk sector:
                
                - Targeted sector ID: {target_zone_profile['ZoneID']}
                - Grid Location Matrix: Latitude {target_zone_profile['Latitude']:.6f} | Longitude {target_zone_profile['Longitude']:.6f}
                - Measured Normalized Difference Vegetation Index (NDVI): {target_zone_profile['NDVI']} (Flagged Scale: Critical De-vegetation)
                - Localized Top-Soil Moisture Volumetric Index: {target_zone_profile['SoilMoisturePct']}%
                
                Your objective is to generate a comprehensive Geospatial Remediation & Field Intervention Directive.
                Your final response text must feature these explicit structural modules:
                1. Regional Ecological Diagnostic: Analyze the relationship between this zone's precise coordinates, severe moisture deficits, and low vegetative biomass density.
                2. Automated Precision Irrigation Frameworks: Detail a targeted irrigation and water-conservation strategy scaled to the low soil moisture metrics.
                3. Ground-Cover Reclamation Steps: Outline 3 structured steps for re-vegetation, soil enrichment, or cover-cropping customized for this land index profiles.
                
                Present your findings using clean markdown formatting and simple table blocks without using any icons, emojis, or decorative symbols.
                """
                
                response = client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=f"Generate remote-sensing land-management strategies for quadrant: {selected_zone}",
                    config=types.GenerateContentConfig(
                        system_instruction=agritech_context,
                        temperature=0.2
                    )
                )
                
                st.success("Targeted Regional Recovery Script Compiled and Ready for Deployment!")
                st.write("### AI Environmental Remediation Blueprint")
                st.markdown(response.text)
                
            except Exception as e:
                st.error(f"Geospatial Inference Engine Fault: {e}")