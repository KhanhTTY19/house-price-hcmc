"""Demo: estimate the asking price of one house with the final model of Phase 10 (LightGBM, 36 features).

Run from the repository folder:  streamlit run demo/app.py
Needs phase10_modeling/out/final_model/model.pkl and phase7_feature_engineering/out/osm_map.pkl.  No stored listing is read.
"""
import os

import numpy as np
import pandas as pd
import streamlit as st

from listing import ROOT, I, features, read_listing, street_key
from admin_units import bare
from clean_nhatot import HI, LO
from geocode import StreetMap

HOUSE = {"Nhà hẻm": "House in an alley (nhà hẻm)", "Nhà mặt tiền": "House on a street front (nhà mặt tiền)", "Biệt thự/Nhà liền kề": "Villa or townhouse (biệt thự, nhà liền kề)"}
LEGAL = {"Đã có sổ": "Certificate issued (đã có sổ)", "Đang chờ sổ": "Waiting for the certificate (đang chờ sổ)", "Sổ chung / công chứng vi bằng": "Shared certificate or bailiff record (sổ chung, vi bằng)",
         "Giấy tờ hợp lệ": "Valid papers (giấy tờ hợp lệ)", "Giấy tờ viết tay": "Handwritten papers (giấy tờ viết tay)", "Không có sổ": "No certificate (không có sổ)"}
NAMES = {"floors": "Floors", "bedrooms": "Bedrooms", "toilets": "Toilets", "width_m": "Width (m)", "length_m": "Length (m)", "road_width_m": "Road or alley width (m)",
         "floor_area_m2": "Total floor area (m²)", "legal_status": "Legal papers", "direction": "Direction", "furnishing": "Furnishing", "condition": "Condition",
         "completion_cert": "Completion certificate", "plot_shape": "Plot shape", "car_access": "A car reaches the house", "wide_access": "Two cars pass, or a truck enters",
         "alley_through": "Alley leads to another road", "dist_to_frontage_m": "Distance to the main street (m)", "corner_or_two_fronts": "Corner plot or two fronts",
         "has_elevator": "Elevator", "has_rooftop": "Rooftop terrace", "has_mezzanine": "Mezzanine", "car_parking_in_house": "Car parking in the house"}
FEW = 5                                                            # as in the tables of Phase 5: no price level for a street with fewer houses


@st.cache_resource(show_spinner="Loading the model and the street map ...")
def load():
    limits = pd.read_csv(os.path.join(ROOT, "phase5_eda", "tables", "5_1_numerical_statistics.csv"), index_col="attribute")
    within = pd.read_csv(os.path.join(ROOT, "phase10_modeling", "tables", "holdout_within.csv"), index_col="final_model").loc["final"]
    return I.load(), StreetMap(), limits, within


def number(place, text, name, whole=False):
    """Only values between the smallest and the largest value of the training data"""
    kind = int if whole else float
    low, high = map(kind, limits.loc[name, ["min", "max"]])
    return place.number_input(text, low, high, None, kind(1), placeholder="Not stated", key=name)


def example():
    """An invented listing"""
    d, w = "Quận Gò Vấp", ref.new["an hội đông"]
    st.session_state.update({"district": d, f"ward {d}": w, f"street {d} {w}": f"{d} | thống nhất", "house_type": "Nhà hẻm", "land_area_m2": 60.0, "width_m": 4.0, "bedrooms": 3, "toilets": 3,
                             "length_m": None, "floors": None, "road_width_m": None, "legal": None,                 # read from the text
                             "title": "Bán nhà hẻm xe hơi Thống Nhất, 4x15, 3 tầng, sổ hồng riêng",
                             "description": "Nhà 1 trệt 2 lầu, có sân thượng, hẻm 6m thông, xe hơi vào tận nhà, nở hậu, hướng Đông Nam, gần chợ và trường học, nội thất đầy đủ."})


st.set_page_config(page_title="House price demo", layout="wide")
bundle, streets, limits, within = load()
ref, prices = streets.ref, bundle["area_prices"]
st.title("Asking price of a house in Ho Chi Minh City")
st.caption("Group 3, IT4142E. LightGBM with 36 features, trained on listings of Nhà Tốt and Alonhadat from October to December 2026. Fields with * are required.")
left, right = st.columns([1, 1.1], gap="large")

with left:
    st.button("Fill in an example", on_click=example)
    district = st.selectbox("Old district (before 07/2025) *", bundle["categories"]["district_old_ref"], index=None, placeholder="Choose a district", key="district")
    old_codes = {code: ward for (d, ward), code in ref.current.items() if district and d == bare(district)}
    wards = sorted(ref.district_new[bare(district)], key=ref.new_name.get) if district else []
    ward = st.selectbox("New ward", wards, index=None, format_func=ref.new_name.get, placeholder="Not stated", key=f"ward {district}")
    old_wards = {c for c in old_codes if ward in ref.code_new[c]}

    def street_label(key):
        parts = key.split(" | ")
        return parts[-1].title() + (f" (old ward {old_codes.get(parts[1], '').title()})" if len(parts) == 3 else "")

    by_houses = prices["street_log_price_m2"][2].sort_values(ascending=False, kind="stable").index
    known = [k for k in by_houses if k.split(" | ")[0] == district and (k.count("|") == 1 or not ward or k.split(" | ")[1] in old_wards)]
    picked = st.selectbox("Street: choose from the list or type another name", known, index=None, format_func=lambda k: street_label(k) if k in known else k,
                          placeholder="Not stated", accept_new_options=True, key=f"street {district} {ward}")
    house_type = st.selectbox("House type *", list(HOUSE), index=None, format_func=HOUSE.get, placeholder="Choose a type", key="house_type")
    a, b, c = st.columns(3)
    form = {"house_type_std": house_type, "land_area_m2": number(a, "Land area (m²) *", "land_area_m2"), "width_m": number(b, "Width (m)", "width_m"), "length_m": number(c, "Length (m)", "length_m")}
    a, b, c = st.columns(3)
    form |= {"floors": number(a, "Floors", "floors", True), "bedrooms": number(b, "Bedrooms", "bedrooms", True), "toilets": number(c, "Toilets", "toilets", True)}
    a, b = st.columns([1, 2])
    form |= {"road_width_m": number(a, "Road width (m)", "road_width_m"), "legal_status": b.selectbox("Legal papers", list(LEGAL), index=None, format_func=LEGAL.get, placeholder="Not stated", key="legal")}
    title = st.text_input("Listing title (Vietnamese)", key="title")
    description = st.text_area("Description (Vietnamese). The program reads the other attributes from it: car access, rooftop, direction, furnishing ...", height=130, key="description")
    go = st.button("Estimate", type="primary")

with right:
    if not go:
        st.info("Fill in the form and press **Estimate**. Empty fields are read from the title and the description; what is not stated stays missing.")
        st.stop()
    if not (district and house_type and form["land_area_m2"]):
        st.error("Please give the old district, the house type and the land area.")
        st.stop()
    h, read = read_listing(form, title, description)
    key, message = (picked, None) if picked in known or not picked else street_key(picked, district, old_wards)
    h |= {"district_old_ref": district, "ward_new_code": ward, "street_key": key}
    x, found = features(h, streets, old_wards)
    price, made = I.predict(bundle, x)[0], I.model_input(bundle, x).iloc[0]
    houses = made.street_house_group_count

    a, b = st.columns(2)
    a.metric("Estimated asking price", f"{price / 1e9:,.2f} billion VND")
    b.metric("Per m² of land", f"{price / h['land_area_m2'] / 1e6:,.0f} million VND")
    st.caption(f"On the Holdout Test, {within.within_10_pct:.0f} % of the estimates were within 10 % of the asking price, {within.within_20_pct:.0f} % within 20 % and {within.within_50_pct:.0f} % within 50 %. "
               "This is an asking price, not a sale price and not a valuation.")
    if message:
        st.warning(message)
    elif not key:
        st.info("No street given. The estimate uses only the district" + (" and the ward." if ward else "."))
    elif houses == 0:
        st.warning("This street is not in the training data, so its price level is unknown and the estimate is less reliable.")
    if h["width_m"] and h["length_m"] and not LO <= h["width_m"] * h["length_m"] / h["land_area_m2"] <= HI:
        st.warning("Width × length does not fit the land area. Please check the three values.")

    show = lambda v: "Yes" if v is True or v is np.True_ else "No" if v is False or v is np.False_ else f"{v:g}" if isinstance(v, (int, float, np.number)) else str(v)
    st.markdown("**Read from the title and the description**")
    if read:
        st.table(pd.DataFrame({"Attribute": [NAMES[n] for n in NAMES if n in read], "Value": [show(h[n]) for n in NAMES if n in read]}).set_index("Attribute"))
    else:
        st.write("Nothing was read.")
    level = lambda name: "not given" if pd.isna(made[name]) else f"{np.exp(made[name]) / 1e6:,.0f} million VND per m²"
    st.markdown("**Calculated by the program**")
    st.table(pd.DataFrame([
        ("Estimated floor area (land area × floors)", "floors not given" if pd.isna(made.estimated_floor_area_m2) else f"{made.estimated_floor_area_m2:,.0f} m²"),
        ("Price level of the old district", level("district_log_price_m2")), ("Price level of the new ward", level("ward_log_price_m2")),
        ("Price level of the street", level("street_log_price_m2") if pd.isna(houses) or houses >= FEW else f"not shown (fewer than {FEW} houses)"),
        ("Houses on this street in the training data", "street not given" if pd.isna(houses) else f"{houses:,.0f}"),
        ("Point of the street on the map", found if pd.isna(made.street_latitude) else f"{made.street_latitude:.5f}, {made.street_longitude:.5f}")], columns=["Feature", "Value"]).set_index("Feature"))
