# src/test_client.py
# Sends the first few test patients to the running API and compares the answers
# with the true diagnosis. Start the server first: python -m uvicorn app:app --app-dir src
import pandas as pd
import requests
from config import PROJECT_ROOT

URL = "http://127.0.0.1:8000/assess"  # change this if the server runs on a different address
COUNT = 5                             # number of test patients to send

df = pd.read_csv(PROJECT_ROOT / "data" / "test.csv").head(COUNT)
results = []

# to_dict("records") gives plain Python values, which requests can turn into JSON
for row in df.to_dict("records"):
    patient = {k: v for k, v in row.items() if k not in ("patient_id", "diagnosis")}
    response = requests.post(URL, json=patient, timeout=120)
    if response.ok:
        answer = response.json()
    else:
        print(f"{row['patient_id']}: API error {response.status_code}")
        answer = {}
    results.append({"patient_id": row["patient_id"],
                    "true": row["diagnosis"],
                    **answer})

out = pd.DataFrame(results)
out_path = PROJECT_ROOT / "results" / "api_results.csv"
out.to_csv(out_path, index=False)
print(out.reindex(columns=["patient_id", "true", "likely_category", "risk_level"]))
print(f"Saved: {out_path}")
