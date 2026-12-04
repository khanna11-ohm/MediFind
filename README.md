# MediFind: Smart Medical Store Stock and Medicine Finder

An AI/ML-based system that helps a medical store find medicines quickly, track stock,
suggest same-salt alternatives, and predict next week's demand.

## How to run (Windows / Mac / Linux)

1. Install Python 3.9 or newer (python.org). On Windows, tick "Add Python to PATH".
2. Open a terminal / Command Prompt inside this folder.
3. Install libraries:
   ```
   pip install -r requirements.txt
   ```
4. Create the dataset (only needed once):
   ```
   python generate_data.py
   ```
5. Start the app:
   ```
   streamlit run app.py
   ```
   It opens in your browser at http://localhost:8501

## Files

| File | Purpose |
|---|---|
| generate_data.py | Creates sample data: 45 medicines and 52 weeks of sales |
| medifind.py | Core logic: smart search, alternatives, alerts, ML model |
| app.py | Streamlit user interface (4 pages) |
| data/medicines.csv | Medicine stock, price, rack, expiry |
| data/sales.csv | Weekly sales history (2,340 records) |

## Things to try in the demo

- Search `paracitamol` (wrong spelling): it still finds Paracetamol medicines.
- Search `dolo`: Dolo 650 is out of stock, so no alternative appears.
  Search `crocin`: out of stock, so it suggests **Calpol 500** (same salt).
- Stock Dashboard: out-of-stock, low-stock and expiry alerts.
- Demand Prediction: model comparison and reorder list.
- Update Stock: sell or add units, and the dashboard updates.
