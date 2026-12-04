"""
app.py
------
User interface of MediFind, built with Streamlit.

Run:  streamlit run app.py
"""

import pandas as pd
import streamlit as st

from medifind import (DemandPredictor, SmartSearch, find_alternatives,
                      load_data, stock_alerts, stock_status)

st.set_page_config(page_title="MediFind", page_icon="💊", layout="wide")


# ---------------- load data and train model (cached so it runs once) ----------------
@st.cache_data
def get_data():
    meds, sales = load_data()
    meds["status"] = meds.apply(stock_status, axis=1)
    return meds, sales


@st.cache_resource
def get_model(_sales):
    model = DemandPredictor()
    model.train(_sales)
    return model


meds, sales = get_data()
searcher = SmartSearch(meds)
predictor = get_model(sales)

STATUS_ICON = {"Available": "🟢", "Low Stock": "🟠", "Out of Stock": "🔴"}

# ---------------- sidebar navigation ----------------
st.sidebar.title("💊 MediFind")
st.sidebar.caption("Smart Medical Store Stock & Medicine Finder")
page = st.sidebar.radio("Go to", ["Find Medicine", "Stock Dashboard",
                                  "Demand Prediction (ML)", "Update Stock"])

# =====================================================================
# PAGE 1: Find Medicine
# =====================================================================
if page == "Find Medicine":
    st.title("🔍 Find a Medicine")
    st.write("Search by brand name or salt. Spelling mistakes are okay, "
             "for example *paracitamol*, *azitromycin*, *metformn*.")

    query = st.text_input("Medicine name or salt", placeholder="Type here...")
    if query:
        results = searcher.search(query)
        if results.empty:
            st.error("No matching medicine found in the store.")
        for _, med in results.iterrows():
            with st.container(border=True):
                c1, c2, c3 = st.columns([3, 2, 2])
                c1.subheader(med["name"])
                c1.write(f"**Salt:** {med['salt']}")
                c1.caption(f"Category: {med['category']}  |  Match score: {med['match_score']}")
                c2.metric("Stock (units)", int(med["stock"]))
                c2.write(f"{STATUS_ICON[med['status']]} **{med['status']}**")
                c3.metric("Price", f"₹{med['price']}")
                c3.write(f"📍 Rack **{med['rack']}**  \n📅 Expiry {med['expiry_date'].date()}")

                if med["stock"] == 0:
                    alt = find_alternatives(meds, med["medicine_id"])
                    if alt.empty:
                        st.warning("Out of stock and no alternative with the same salt is available.")
                    else:
                        st.info("Out of stock. These medicines have the **same salt** and are available:")
                        st.dataframe(alt[["name", "salt", "price", "stock", "rack"]],
                                     hide_index=True, use_container_width=True)

# =====================================================================
# PAGE 2: Stock Dashboard
# =====================================================================
elif page == "Stock Dashboard":
    st.title("📦 Stock Dashboard")
    alerts = stock_alerts(meds)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total medicines", len(meds))
    c2.metric("🔴 Out of stock", len(alerts["out_of_stock"]))
    c3.metric("🟠 Low stock", len(alerts["low_stock"]))
    c4.metric("⏰ Expiring in 30 days", len(alerts["near_expiry"]))

    st.subheader("Alerts")
    a1, a2, a3 = st.columns(3)
    a1.write("**Out of stock**")
    a1.dataframe(alerts["out_of_stock"][["name", "rack"]], hide_index=True)
    a2.write("**Low stock**")
    a2.dataframe(alerts["low_stock"][["name", "stock", "reorder_level"]], hide_index=True)
    a3.write("**Near expiry**")
    a3.dataframe(alerts["near_expiry"][["name", "days_left", "stock"]], hide_index=True)

    st.subheader("All medicines")
    cats = ["All"] + sorted(meds["category"].unique())
    cat = st.selectbox("Filter by category", cats)
    view = meds if cat == "All" else meds[meds["category"] == cat]
    st.dataframe(view[["medicine_id", "name", "salt", "category", "price", "stock",
                       "status", "rack", "expiry_date"]],
                 hide_index=True, use_container_width=True)

    st.subheader("Stock by category")
    st.bar_chart(meds.groupby("category")["stock"].sum())

# =====================================================================
# PAGE 3: Demand Prediction (Machine Learning)
# =====================================================================
elif page == "Demand Prediction (ML)":
    st.title("📈 Demand Prediction (Machine Learning)")
    st.write("The model learns from 52 weeks of sales history and predicts how many "
             "units of each medicine will be sold **next week**. It then suggests how "
             "much to reorder so the store has enough stock for 2 weeks.")

    st.subheader("Model comparison (tested on last 8 weeks)")
    st.dataframe(predictor.results, hide_index=True)
    st.success(f"Best model selected: **{predictor.best_name}** "
               f"(lower MAE = better; MAE is the average error in units)")

    forecast = predictor.predict_next_week(sales, meds)
    st.subheader("Reorder suggestions")
    need = forecast[forecast["reorder_qty"] > 0]
    st.dataframe(need[["name", "stock", "predicted_demand", "reorder_qty", "rack"]],
                 hide_index=True, use_container_width=True)
    st.bar_chart(need.head(10).set_index("name")["reorder_qty"])

    st.subheader("Sales history of a medicine")
    name = st.selectbox("Choose medicine", meds["name"].sort_values())
    med_id = meds.loc[meds["name"] == name, "medicine_id"].iloc[0]
    hist = sales[sales["medicine_id"] == med_id].set_index("week_start")["quantity_sold"]
    st.line_chart(hist)
    pred = int(forecast.loc[forecast["medicine_id"] == med_id, "predicted_demand"].iloc[0])
    st.info(f"Predicted sales of **{name}** next week: **{pred} units**")

# =====================================================================
# PAGE 4: Update Stock (sell or add)
# =====================================================================
elif page == "Update Stock":
    st.title("✏️ Update Stock")
    name = st.selectbox("Medicine", meds["name"].sort_values())
    row = meds[meds["name"] == name].iloc[0]
    st.write(f"Current stock: **{int(row['stock'])}** units  |  Rack {row['rack']}")

    action = st.radio("Action", ["Sell", "Add new stock"], horizontal=True)
    qty = st.number_input("Quantity", min_value=1, step=1, value=1)

    if st.button("Save"):
        file = pd.read_csv("data/medicines.csv")
        idx = file.index[file["name"] == name][0]
        if action == "Sell" and qty > file.at[idx, "stock"]:
            st.error("Not enough stock to sell this quantity.")
        else:
            file.at[idx, "stock"] += qty if action == "Add new stock" else -qty
            file.to_csv("data/medicines.csv", index=False)
            st.cache_data.clear()
            st.success(f"Stock updated. New stock of {name}: {file.at[idx, 'stock']} units")
