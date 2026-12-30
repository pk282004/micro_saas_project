import sqlite3
import numpy as np
import pandas as pd

def create_database(db_path: str = "data/expenses.db") -> None:
    np.random.seed(42)
    n_rows = 200

    vendors = ["AWS", "Slack", "HubSpot", "Figma", "Zoom"]
    base_prices = {"AWS": 120.0, "Slack": 80.0, "HubSpot": 250.0, "Figma": 60.0, "Zoom": 50.0}

    records = []
    for i in range(1, n_rows + 1):
        vendor = np.random.choice(vendors)
        expected_amount = base_prices[vendor]
        active_seats = int(np.random.randint(5, 25))
        days_since_last_login = int(np.random.randint(0, 60))

        # Simulate ~25% overcharges / silent bill leaks
        is_overcharge = int(np.random.choice([0, 1], p=[0.75, 0.25]))

        if is_overcharge == 1:
            # Either a sudden 25%-80% price jump OR paying for zombie seats (>30 days inactive)
            hike_factor = np.random.uniform(1.25, 1.80)
            billed_amount = round(expected_amount * hike_factor, 2)
            if np.random.rand() > 0.5:
                days_since_last_login = int(np.random.randint(31, 90))
        else:
            # Normal minor fluctuation (+/- 3%)
            billed_amount = round(expected_amount * np.random.uniform(0.97, 1.03), 2)

        records.append((i, vendor, expected_amount, billed_amount, active_seats, days_since_last_login, is_overcharge))

    df = pd.DataFrame(
        records,
        columns=[
            "bill_id",
            "vendor",
            "expected_amount",
            "billed_amount",
            "active_seats",
            "days_since_last_login",
            "is_overcharge",
        ],
    )

    conn = sqlite3.connect(db_path)
    df.to_sql("bills", conn, if_exists="replace", index=False)
    conn.close()
    print(f"Saved {len(df)} rows to {db_path} (table: 'bills').")

if __name__ == "__main__":
    create_database()