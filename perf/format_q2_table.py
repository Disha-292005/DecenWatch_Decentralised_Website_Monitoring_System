import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import perf.eval_all_questions as eq
import pandas as pd

df, roles = eq.load_data()
res_q2 = eq.run_q2(df, roles)

# Let's inspect columns
cols = res_q2.columns.tolist()

# Print markdown table
headers = [
    "alpha", "T_S", "Honest Quar %", "Flaky Quar %", 
    "Blatant Quar %", "Flapping Quar %", "On-Off Quar %", "Collusion Quar %", "Subtle Drift Quar %",
    "Blatant T_first", "Flapping T_first", "On-Off T_first", "Collusion T_first", "Subtle Drift T_first",
    "Meets Criteria?"
]

print("| " + " | ".join(headers) + " |")
print("| " + " | ".join([":---:"] * len(headers)) + " |")

for _, row in res_q2.iterrows():
    h_q = f"{row['honest_quar_frac']*100:.2f}%"
    f_q = f"{row['flaky_quar_frac']*100:.2f}%"
    b_q = f"{row['blatant_quar_frac']*100:.2f}%"
    fl_q = f"{row['flapping_quar_frac']*100:.2f}%"
    oo_q = f"{row['onoff_quar_frac']*100:.2f}%"
    c_q = f"{row['collusion_quar_frac']*100:.2f}%"
    sd_q = f"{row['subtle_drift_quar_frac']*100:.2f}%"
    
    b_t = str(int(row['blatant_t_first'])) if row['blatant_t_first'] < 900 else "Never"
    fl_t = str(int(row['flapping_t_first'])) if row['flapping_t_first'] < 900 else "Never"
    oo_t = str(int(row['onoff_t_first'])) if row['onoff_t_first'] < 900 else "Never"
    c_t = str(int(row['collusion_t_first'])) if row['collusion_t_first'] < 900 else "Never"
    sd_t = str(int(row['subtle_drift_t_first'])) if row['subtle_drift_t_first'] < 900 else "Never"
    
    safe = "**YES**" if row['Safe_and_Effective'] else "NO"
    
    vals = [
        f"{row['alpha']:.1f}", f"{row['T_S']:.2f}",
        h_q, f_q, b_q, fl_q, oo_q, c_q, sd_q,
        b_t, fl_t, oo_t, c_t, sd_t,
        safe
    ]
    print("| " + " | ".join(vals) + " |")
