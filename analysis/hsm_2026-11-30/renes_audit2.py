"""Renes audit step 2: missingness by vessel (parent key), before any outcome analysis."""
import sys
import pandas as pd
path = sys.argv[1]
e1 = pd.read_excel(path, sheet_name="Experiment_1")
e2 = pd.read_excel(path, sheet_name="Experiment_2")
e1.columns = [str(c).strip() for c in e1.columns]
e2.columns = [str(c).strip() for c in e2.columns]
print("Exp1 day range", e1["day"].min(), e1["day"].max(), "days with enzyme values:", sorted(e1.dropna(subset=['B-gluc activity (nmol/L/h)'])["day"].unique().tolist()))
print("Exp2 days with enzyme values:", sorted(e2.dropna(subset=['B-glucosidase activity (nmol/L/h)'])["day"].unique().tolist()))
print()
print("Exp2 enzyme NaN count by vessel (temperature, pH, replicate):")
m = e2.assign(nan=e2["B-glucosidase activity (nmol/L/h)"].isna()).groupby(["Temperature treatment","pH treatment","replicate within treatment"])["nan"].sum()
print(m.to_string())
print()
print("Exp1 bacterial carbon production NaN by vessel:")
print(e1[e1["Bacterial carbon production (ng C/L/hour)"].isna()][["day","Temperature treatment","replicate within treatment"]].to_string())
print()
print("Exp2 BCP and abundance at day 28 vs Exp1 day 28 by temperature/replicate (raw):")
print(e1[e1.day==28][["Temperature treatment","replicate within treatment","Bacterial abundance (Cells/mL)","Bacterial carbon production (ng C/L/hour)"]].to_string())
