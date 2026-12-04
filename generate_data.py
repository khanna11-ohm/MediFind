"""
generate_data.py
----------------
Creates the sample dataset for the MediFind project.

It produces two CSV files inside the data/ folder:
  1. medicines.csv -> details of every medicine in the store (stock, price, rack, expiry)
  2. sales.csv     -> 52 weeks of weekly sales history for every medicine
                      (used to train the Machine Learning demand-prediction model)

Run once:  python generate_data.py
"""

import os
from datetime import date, timedelta

import numpy as np
import pandas as pd

np.random.seed(42)  # fixed seed so the data is the same every time

# (brand name, salt / generic name, category, price in Rs, base weekly demand, seasonal?)
# seasonal: "winter" = more sales in cold/flu season, "monsoon" = more in rainy season, None = steady
MEDICINES = [
    ("Dolo 650", "Paracetamol 650mg", "Fever & Pain", 30, 60, "monsoon"),
    ("Crocin Advance", "Paracetamol 500mg", "Fever & Pain", 25, 45, "monsoon"),
    ("Calpol 500", "Paracetamol 500mg", "Fever & Pain", 22, 30, "monsoon"),
    ("Combiflam", "Ibuprofen + Paracetamol", "Fever & Pain", 40, 35, None),
    ("Brufen 400", "Ibuprofen 400mg", "Fever & Pain", 18, 20, None),
    ("Saridon", "Propyphenazone + Paracetamol + Caffeine", "Fever & Pain", 42, 25, None),
    ("Disprin", "Aspirin 350mg", "Fever & Pain", 12, 15, None),
    ("Azithral 500", "Azithromycin 500mg", "Antibiotic", 120, 18, "winter"),
    ("Azee 500", "Azithromycin 500mg", "Antibiotic", 115, 14, "winter"),
    ("Augmentin 625", "Amoxicillin + Clavulanic Acid", "Antibiotic", 210, 12, "winter"),
    ("Mox 500", "Amoxicillin 500mg", "Antibiotic", 85, 10, "winter"),
    ("Ciplox 500", "Ciprofloxacin 500mg", "Antibiotic", 60, 9, "monsoon"),
    ("Cetzine", "Cetirizine 10mg", "Allergy & Cold", 20, 40, "winter"),
    ("Okacet", "Cetirizine 10mg", "Allergy & Cold", 18, 25, "winter"),
    ("Allegra 120", "Fexofenadine 120mg", "Allergy & Cold", 190, 15, "winter"),
    ("Montair LC", "Montelukast + Levocetirizine", "Allergy & Cold", 180, 14, "winter"),
    ("Sinarest", "Paracetamol + Phenylephrine + Chlorpheniramine", "Allergy & Cold", 55, 30, "winter"),
    ("Vicks Action 500", "Paracetamol + Phenylephrine + Caffeine", "Allergy & Cold", 48, 22, "winter"),
    ("Benadryl Syrup", "Diphenhydramine", "Cough", 110, 20, "winter"),
    ("Ascoril LS", "Ambroxol + Levosalbutamol + Guaifenesin", "Cough", 120, 18, "winter"),
    ("Pan 40", "Pantoprazole 40mg", "Acidity & Digestion", 150, 30, None),
    ("Pantocid 40", "Pantoprazole 40mg", "Acidity & Digestion", 145, 20, None),
    ("Omez 20", "Omeprazole 20mg", "Acidity & Digestion", 60, 22, None),
    ("Rantac 150", "Ranitidine 150mg", "Acidity & Digestion", 35, 12, None),
    ("Digene Gel", "Antacid (Magnesium + Aluminium Hydroxide)", "Acidity & Digestion", 130, 15, None),
    ("Eno", "Sodium Bicarbonate + Citric Acid", "Acidity & Digestion", 10, 50, None),
    ("ORS Electral", "Oral Rehydration Salts", "Acidity & Digestion", 22, 35, "monsoon"),
    ("Loperamide 2mg", "Loperamide 2mg", "Acidity & Digestion", 25, 10, "monsoon"),
    ("Glycomet 500", "Metformin 500mg", "Diabetes", 30, 40, None),
    ("Glyciphage 500", "Metformin 500mg", "Diabetes", 28, 25, None),
    ("Amaryl 1", "Glimepiride 1mg", "Diabetes", 95, 15, None),
    ("Telma 40", "Telmisartan 40mg", "Blood Pressure", 110, 30, None),
    ("Telsartan 40", "Telmisartan 40mg", "Blood Pressure", 90, 15, None),
    ("Amlong 5", "Amlodipine 5mg", "Blood Pressure", 45, 25, None),
    ("Stamlo 5", "Amlodipine 5mg", "Blood Pressure", 40, 12, None),
    ("Ecosprin 75", "Aspirin 75mg", "Heart", 5, 30, None),
    ("Atorva 10", "Atorvastatin 10mg", "Heart", 95, 20, None),
    ("Thyronorm 50", "Levothyroxine 50mcg", "Thyroid", 140, 18, None),
    ("Shelcal 500", "Calcium + Vitamin D3", "Vitamins", 110, 20, None),
    ("Becosules", "Vitamin B Complex", "Vitamins", 45, 25, None),
    ("Limcee", "Vitamin C 500mg", "Vitamins", 25, 30, "winter"),
    ("Zincovit", "Multivitamin + Zinc", "Vitamins", 105, 18, None),
    ("Betadine Ointment", "Povidone Iodine", "First Aid", 95, 10, None),
    ("Soframycin", "Framycetin", "First Aid", 60, 8, None),
    ("Volini Spray", "Diclofenac", "First Aid", 180, 12, None),
]

RACKS = ["A", "B", "C", "D", "E"]


def seasonal_factor(week, season):
    """Returns a multiplier that raises demand during the medicine's season."""
    if season == "winter":          # weeks ~45-52 and 1-8 (Nov - Feb)
        return 1.0 + 0.6 * np.cos(2 * np.pi * (week - 2) / 52)
    if season == "monsoon":         # weeks ~26-38 (July - Sept)
        return 1.0 + 0.6 * np.cos(2 * np.pi * (week - 32) / 52)
    return 1.0


def main():
    os.makedirs("data", exist_ok=True)
    today = date(2026, 12, 4)
    start = today - timedelta(weeks=52)

    med_rows, sales_rows = [], []

    for i, (name, salt, cat, price, base, season) in enumerate(MEDICINES, start=1):
        med_id = f"M{i:03d}"

        # ---- weekly sales history (trend + season + random noise) ----
        trend = np.random.uniform(-0.002, 0.006)      # small growth / decline
        for w in range(52):
            week_start = start + timedelta(weeks=w)
            woy = week_start.isocalendar()[1]
            qty = base * (1 + trend * w) * seasonal_factor(woy, season)
            qty = max(0, int(round(qty + np.random.normal(0, base * 0.12))))
            sales_rows.append({
                "medicine_id": med_id,
                "week_start": week_start.isoformat(),
                "week_of_year": woy,
                "quantity_sold": qty,
            })

        # ---- current stock situation ----
        r = np.random.rand()
        if r < 0.12:
            stock = 0                                   # out of stock
        elif r < 0.30:
            stock = np.random.randint(1, base)          # low stock
        else:
            stock = np.random.randint(base, base * 4)   # healthy stock

        # expiry between 10 days and 2 years from today
        expiry = today + timedelta(days=int(np.random.choice(
            [np.random.randint(10, 60), np.random.randint(90, 730)], p=[0.15, 0.85])))

        med_rows.append({
            "medicine_id": med_id,
            "name": name,
            "salt": salt,
            "category": cat,
            "price": price,
            "stock": stock,
            "reorder_level": int(base * 0.8),
            "rack": f"{RACKS[i % 5]}-{(i % 8) + 1}",
            "expiry_date": expiry.isoformat(),
        })

    pd.DataFrame(med_rows).to_csv("data/medicines.csv", index=False)
    pd.DataFrame(sales_rows).to_csv("data/sales.csv", index=False)
    print(f"Created data/medicines.csv ({len(med_rows)} medicines)")
    print(f"Created data/sales.csv ({len(sales_rows)} weekly sales records)")


if __name__ == "__main__":
    main()
