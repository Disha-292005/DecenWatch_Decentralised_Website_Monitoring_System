#!/usr/bin/env python3
"""Independent checker. Run from the repo root:
   python independent_check.py revision_package/text/ch5_5.5.12_ablation.md
Checks (not shared with Antigravity's verify_numbers.py):
 1. abl_canonical_decomp rows against the canonical Table 5.9 embedded below.
 2. abl_security / abl_participation means and SDs against data/security_ablation_runs.csv (series P1).
 3. abl_overhead means against data/component_timing_summary.csv.
Exit code 1 if any mismatch."""
import re, sys, csv, math, os, statistics as st

T59 = """10,1,360,201,0.897,1.600
20,1,359,202,0.900,1.595
30,2,724,411,0.899,1.595
40,2,722,410,0.901,1.597
50,2,719,408,0.901,1.600
60,3,1111,638,0.902,1.594
70,3,1110,639,0.900,1.599
80,3,1111,638,0.900,1.598
90,4,1538,887,0.901,1.594
100,4,1541,882,0.898,1.603
110,4,1544,889,0.899,1.597
120,4,1536,886,0.902,1.597
130,5,2003,1156,0.900,1.598
140,5,2005,1155,0.899,1.601
150,5,1999,1156,0.901,1.600
160,5,2002,1155,0.902,1.599
170,6,2500,1446,0.898,1.601
180,6,2498,1448,0.901,1.599
190,6,2509,1450,0.898,1.599
200,6,2500,1444,0.902,1.600"""
CAN = {int(r.split(',')[0]): [float(x) for x in r.split(',')[1:]] for r in T59.splitlines()}

def tables(md):
    out, cur, label = {}, None, None
    for line in md.splitlines():
        m = re.search(r'\[Table (\w+)\]', line)
        if m: label = m.group(1); cur = []; out[label] = cur; continue
        if cur is not None and line.startswith('|') and not re.match(r'\|[-: |]+\|?$', line.strip()):
            cur.append([c.strip() for c in line.strip().strip('|').split('|')])
        elif cur and not line.startswith('|') and line.strip(): cur = None
    return out

def num(s):
    m = re.search(r'-?\d+(?:\.\d+)?', s.replace(',', '')); return float(m.group()) if m else None

def main(path):
    md = open(path, encoding='utf-8').read(); T = tables(md); bad = 0
    def fail(msg):
        nonlocal bad; bad += 1; print('FAIL', msg)
    # 1 canonical
    rows = T.get('abl_canonical_decomp', [])[1:]
    if not rows: fail('abl_canonical_decomp table not found')
    for r in rows:
        n = int(num(r[0])); k, tps, pow_, ratio, red = int(num(r[1])), num(r[2]), num(r[3]), num(r[5]), num(r[6])
        if n not in CAN: fail(f'N={n} not in canonical Table 5.9'); continue
        ck, ctps, cpow, lp, lw = CAN[n]
        if (k, tps, pow_) != (ck, ctps, cpow): fail(f'N={n}: shards/TPS/PoW {k},{tps},{pow_} != canonical {int(ck)},{ctps},{cpow}')
        if abs(ratio - ctps/cpow) > 0.0011: fail(f'N={n}: ratio {ratio} != {ctps/cpow:.3f}')
        exp_red = (1 - lp/lw) * 100
        if abs(red - exp_red) > 0.06: fail(f'N={n}: latency reduction {red} != {exp_red:.2f} %')
    if len(rows) != 20: fail(f'canonical table has {len(rows)} rows, expected 20 (or caption must say "selected rows")')
    # 2 security CSV
    p = 'revision_package/data/security_ablation_runs.csv'
    if os.path.exists(p):
        d = {}
        for r in csv.DictReader(open(p)):
            if r['series'] == 'P1': d.setdefault(r['config'], []).append((float(r['attack_success_pct']), float(r['malicious_participation_share'])))
        for tab, col, idx in (('abl_security', 2, 0), ('abl_participation', 2, 1)):
            for r in T.get(tab, [])[1:]:
                cfg = re.sub(r'[*]', '', r[0]).split()[0]
                if cfg in d:
                    vals = [x[idx] for x in d[cfg]]
                    mean, sd = st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0)
                    nums = re.findall(r'-?\d+(?:\.\d+)?', r[col])
                    if len(nums) >= 2 and (abs(float(nums[0]) - mean) > 0.006 or abs(float(nums[1]) - sd) > 0.006):
                        fail(f'{tab} {cfg}: text {nums[:2]} vs CSV {mean:.2f} ± {sd:.2f}')
    else: print('SKIP security CSV not found at', p)
    # 3 overhead
    p = 'revision_package/data/component_timing_summary.csv'
    if os.path.exists(p):
        c = {r['component']: float(r['mean_time_ms']) for r in csv.DictReader(open(p))}
        for r in T.get('abl_overhead', [])[1:]:
            key = next((k for k in c if k.split()[0].lower() in r[0].lower()), None)
            if key and abs(num(r[1]) - c[key]) > max(0.006, 0.01*c[key]): fail(f'overhead {r[0]}: text {r[1]} vs CSV {c[key]:.5f}')
    else: print('SKIP timing CSV not found at', p)
    print('RESULT:', 'ALL CHECKS PASSED' if not bad else f'{bad} MISMATCHES')
    sys.exit(1 if bad else 0)

if __name__ == '__main__': main(sys.argv[1])
