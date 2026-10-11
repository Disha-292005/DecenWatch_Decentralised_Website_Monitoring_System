#!/usr/bin/env python3
"""
src/build_revision_document.py
Constructs the consolidated revision deliverable in both Markdown and DOCX formats:
- revision_package/REVISION_DOCUMENT.md
- revision_package/REVISION_DOCUMENT.docx

Contents:
1. Cover page: title, date, commit hash, list of what changed.
2. Part A: Chapter 4 additions (Section 4.4.5).
3. Part B: Chapter 5 additions in section order:
   - Section 5.2.1.5 (Table 5.6)
   - Scope appends to 5.5.7, 5.5.8, 5.5.9, 5.6 with exact anchors
   - Section 5.5.11 (Table 5.7)
   - Section 5.5.12 (Tables 5.10-5.15, Figures 5.14, 5.15, 5.16, 5.18)
   - Appendix (Tables A.1-A.4, Figure A.1 / F_A6)
4. Part C: Response to Reviewers with Compliance Matrix.
5. Part D: Insertion Guide: table mapping every new section/table/figure to anchor and proposed numbers.
"""

import os
import sys
import re
import subprocess
from datetime import datetime
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(BASE_DIR)
TEXT_DIR = os.path.join(BASE_DIR, "text")
FIG_DIR = os.path.join(BASE_DIR, "figures")
OUT_MD = os.path.join(BASE_DIR, "REVISION_DOCUMENT.md")
OUT_DOCX = os.path.join(BASE_DIR, "REVISION_DOCUMENT.docx")

def get_git_commit():
    try:
        proc = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT_DIR)
        return proc.stdout.strip()
    except Exception:
        return "94ec2a67"

def read_text(fname):
    with open(os.path.join(TEXT_DIR, fname), "r", encoding="utf-8") as f:
        return f.read().strip()

def build_markdown():
    commit_hash = get_git_commit()
    date_str = datetime.now().strftime("%B %d, %Y")

    d1 = read_text("ch5_5.2.1.5_ripe_suitability.md")
    d2 = read_text("ch5_5.5.11_metric_interpretation.md")
    d3 = read_text("ch5_scope_notes.md")
    d4 = read_text("ch4_4.4.5_scope_and_ablation.md")
    d5 = read_text("appendix_detection_ablation.md")
    sec_5_12 = read_text("ch5_5.5.12_ablation.md")

    with open(os.path.join(BASE_DIR, "RESPONSE_TO_REVIEWERS.md"), "r", encoding="utf-8") as f:
        resp = f.read().strip()

    md = f"""# THESIS REVISION PACKAGE: CONSOLIDATED MANUSCRIPT INSERTIONS & REVIEWER RESPONSES

**Document Type:** Consolidated Thesis Revision Deliverable  
**Date:** {date_str}  
**Git Commit Hash:** `{commit_hash}`  
**Target Repository:** DecenWatch — Decentralized Website Monitoring System  

---

## Executive Summary of Changes
This revision package addresses Reviewer Comments 1 and 2 by providing empirical ablations, scope qualifications, and architectural clarifications across Chapters 4, 5, and the Appendix:
1. **Chapter 4 (Section 4.4.5):** Scope of attribution statement qualifying Chapter 4 simulation results as whole-system properties.
2. **Chapter 5 (Section 5.2.1.5):** Methodological rationale for RIPE Atlas suitability, telemetry feature derivation, and synthetic adversary injection.
3. **Chapter 5 Attribution Amendments:** Formal caveats appended to Sections 5.5.7, 5.5.8, 5.5.9, and 5.6 clarifying integrated system performance.
4. **Chapter 5 (Section 5.5.11):** Metric taxonomy table separating detection-layer metrics (F1-score, AUC) from system-layer blockchain metrics (TPS, latency).
5. **Chapter 5 (Section 5.5.12):** Rigorous controlled ablation isolating ML scoring, reputation leader election, mitigation, and EWMA under 50-node multi-seed configurations.
6. **Appendix:** Statistical evaluation of prototype anomaly detection ensemble on 13 synthetic behavioral features.
7. **Point-by-Point Response to Reviewers:** Complete verbatim quotes, formal responses, and 13-item compliance matrix.
8. **Insertion Guide:** Definitive mapping of all new sections, tables, and figures to exact manuscript anchors with proposed continuous numbering.

---

# PART A: CHAPTER 4 ADDITIONS

{d4}

---

# PART B: CHAPTER 5 ADDITIONS AND AMENDMENTS

## 1. Section 5.2.1.5: Suitability of RIPE Atlas for Validating the Framework
*(Insert immediately following Section 5.2.1.4, with forward reference from opening paragraph of Section 5.2.1)*

{d1}

---

## 2. Chapter 5 Scope and Attribution Clarifications
*(Amendments appended to Sections 5.5.7, 5.5.8, 5.5.9, and 5.6)*

{d3}

---

## 3. Section 5.5.11: What the Reported Metrics Demonstrate
*(Insert immediately preceding Section 5.5.12)*

{d2}

---

## 4. Section 5.5.12: Controlled Ablation: Component-Level Attribution
*(Insert following Section 5.5.11)*

{sec_5_12}

### Embedded Figures for Section 5.5.12

#### Figure 5.14: Security Ablation Attack Success Proxy (P1)
![Figure 5.14: Security Ablation Attack Success Proxy (P1)](figures/F_A11_security_p1_attack_success.png)
*Figure 5.14: Malicious leader selection rate (%) under 20% Byzantine load across ablation configurations (mean, 95% CI, and individual seeds), grouped by committee count ($k=6$ vs $k=1$).*

#### Figure 5.15: Attack Success Rate vs. Adversarial Fraction (P2 Sweep)
![Figure 5.15: Attack Success Rate vs. Adversarial Fraction (P2 Sweep)](figures/F_A5_attack_sweep.png)
*Figure 5.15: Measured attack success rate (%) as a function of adversarial node fraction $f \\in [0.10, 0.50]$ for multi-shard ($k=6$) and single-shard ($k=1$) configurations, compared against the theoretical unweighted random baseline $1 - (1 - f)^k$ (dashed line).*

#### Figure 5.16: Malicious Node Participation Share (P1)
![Figure 5.16: Malicious Node Participation Share (P1)](figures/F_A9_malicious_participation.png)
*Figure 5.16: Malicious node participation share (%) across ablation configurations. Configurations A4, A5, and A8 experience 100% participation by construction due to inactive mitigation.*

#### Figure 5.18: Observational Scaling Decomposition (Canonical Table 5.9)
![Figure 5.18: Observational Scaling Decomposition (Canonical Table 5.9)](figures/F_A10_canonical_decomposition.png)
*Figure 5.18: Observational scaling behavior from headline Table 5.9. Left: proposed throughput per shard across node counts. Right: throughput speedup ratio of proposed protocol relative to Proof-of-Work baseline.*

---

## 5. Appendix: Machine Learning Anomaly Detection Ablation

{d5}

#### Figure A.1: Detection Model Performance Across Validation Folds
![Figure A.1: Detection Model Performance Across Validation Folds](figures/F_A6_detection_ablation.png)
*Figure A.1: F1-score and ROC-AUC (mean ± SD across 5 cross-validation folds) for Random Forest, Isolation Forest, RF+IF Average, and Stacked Ensemble across primary and hard feature evaluation sets.*

---

# PART C: RESPONSE TO REVIEWERS

{resp}

---

# PART D: INSERTION GUIDE AND NUMBERING PROPOSAL

### Proposed Continuous Numbering Scheme
The thesis currently concludes Chapter 5 tables with **Table 5.9** (Benchmark Throughput and Latency Results) and figures with **Figure 5.13** (Attack Success Rate vs Adversary Ratio). The proposed continuous numbering maps all new additions sequentially:

| Item Identifier | Proposed Label in Thesis | Type | Exact Manuscript Anchor Location | Content Summary |
|---|---|---|---|---|
| `sec:ch4_scope` | **Section 4.4.5** | Section | End of Chapter 4, immediately after Section 4.4.4 | Scope of attribution for Chapter 4 simulation |
| `sec:ch5_ripe_suit` | **Section 5.2.1.5** | Section | Immediately following Section 5.2.1.4 | Suitability of RIPE Atlas telemetry platform |
| `tab:abl_ripe_mapping` | **Table 5.6** | Table | Inside Section 5.2.1.5 | Mapping of framework requirements to RIPE Atlas |
| `scope:5.5.7` | Amendment (a) | Paragraph | Section 5.5.7, following the three design components list | PoW baseline whole-system property clarification |
| `scope:5.5.8` | Amendment (b) | Paragraph | Section 5.5.8, at the very end of the section | Protocol-level comparison caveat |
| `scope:5.5.9` | Amendment (c) | Paragraph | Section 5.5.9, closing sentence of the section | Integrated framework attribution scope |
| `scope:5.6` | Amendment (d) | Paragraph | Section 5.6 (Summary), preceding future directions | Controlled ablation cross-reference |
| `sec:ch5_metrics` | **Section 5.5.11** | Section | Immediately preceding Section 5.5.12 | What the reported metrics demonstrate |
| `tab:abl_metric_tax` | **Table 5.7** | Table | Inside Section 5.5.11 | Metric taxonomy and scope of support |
| `sec:ch5_ablation` | **Section 5.5.12** | Section | Immediately following Section 5.5.11 | Controlled ablation: component-level attribution |
| `tab:abl_design` | **Table 5.10** | Table | Section 5.5.12.2 | Ablation experimental configurations |
| `tab:abl_security` | **Table 5.11** | Table | Section 5.5.12.3 | Malicious leader selection rate results |
| `fig:abl_p1_attack` | **Figure 5.14** | Figure | Section 5.5.12.3 | Attack success rate per configuration ($k=6, k=1$) |
| `fig:abl_p2_sweep` | **Figure 5.15** | Figure | Section 5.5.12.3 | Attack success vs adversary ratio ($f \\in [0.10, 0.50]$) |
| `tab:abl_participation` | **Table 5.12** | Table | Section 5.5.12.4 | Mitigation and participation metrics |
| `fig:abl_participation` | **Figure 5.16** | Figure | Section 5.5.12.4 | Malicious participation share (%) |
| `tab:abl_detection` | **Table 5.13** | Table | Section 5.5.12.5 | Anomaly detection model ablation summary |
| `tab:abl_overhead` | **Table 5.14** | Table | Section 5.5.12.6 | Measured algorithmic compute overhead |
| `tab:abl_decomp` | **Table 5.15** | Table | Section 5.5.12.7 | Observational decomposition of Table 5.9 |
| `fig:abl_decomp` | **Figure 5.18** | Figure | Section 5.5.12.7 | Proposed TPS/shard and PoW speedup ratio |
| `sec:app_detection` | **Appendix A** | Section | Thesis Appendix | Prototype anomaly detection ablation |
| `fig:app_detection` | **Figure A.1** | Figure | Thesis Appendix A | Cross-validation F1 and AUC comparison |
| `tab:app_det_primary` | **Table A.1** | Table | Thesis Appendix A | Primary synthetic dataset CV results |
| `tab:app_det_pdiff` | **Table A.2** | Table | Thesis Appendix A | Primary dataset paired difference tests |
| `tab:app_det_hard` | **Table A.3** | Table | Thesis Appendix A | Hard synthetic dataset CV results |
| `tab:app_det_hdiff` | **Table A.4** | Table | Thesis Appendix A | Hard dataset paired difference tests |

---
*End of Revision Deliverable Document.*
"""
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"REVISION_DOCUMENT.md generated at {OUT_MD} ({len(md)} bytes).")

def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(f'<w:tcMar {nsdecls("w")}><w:top w:w="{top}" w:type="dxa"/><w:bottom w:w="{bottom}" w:type="dxa"/><w:left w:w="{left}" w:type="dxa"/><w:right w:w="{right}" w:type="dxa"/></w:tcMar>')
    tcPr.append(tcMar)

def parse_markdown_table_to_docx(doc, table_text):
    lines = [l.strip() for l in table_text.strip().split("\n") if l.strip()]
    if len(lines) < 2:
        return
    header_cells = [c.strip() for c in lines[0].split("|")[1:-1]]
    data_rows = []
    for l in lines[1:]:
        if re.match(r"^\|[\s\-:|]+\|$", l):
            continue
        row_cells = [c.strip() for c in l.split("|")[1:-1]]
        if row_cells:
            data_rows.append(row_cells)

    if not header_cells or not data_rows:
        return

    num_cols = len(header_cells)
    tbl = doc.add_table(rows=len(data_rows) + 1, cols=num_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = True

    # Style header row
    hdr_row = tbl.rows[0]
    for idx, name in enumerate(header_cells):
        cell = hdr_row.cells[idx]
        set_cell_background(cell, "1F497D")
        set_cell_margins(cell, top=120, bottom=120, left=150, right=150)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(re.sub(r"[\*\_]", "", name))
        run.bold = True
        run.font.color.rgb = RGBColor(255, 255, 255)
        run.font.size = Pt(8.5)
        run.font.name = "Calibri"

    # Style data rows
    for r_idx, r_data in enumerate(data_rows):
        row = tbl.rows[r_idx + 1]
        bg_color = "F2F5F9" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx in range(num_cols):
            cell = row.cells[c_idx]
            val = r_data[c_idx] if c_idx < len(r_data) else ""
            set_cell_background(cell, bg_color)
            set_cell_margins(cell, top=80, bottom=80, left=120, right=120)
            p = cell.paragraphs[0]
            clean_val = re.sub(r"[\*]", "", val).strip()
            # Align center for numbers, left for text
            if re.match(r"^[\d\.\-\+\%\[\]\s±—~]+$", clean_val):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(clean_val)
            run.font.size = Pt(8.0)
            run.font.name = "Calibri"

    doc.add_paragraph() # Spacing

def build_docx():
    doc = docx.Document()
    
    # Page setup: Standard Letter, 0.75 in margins
    for sec in doc.sections:
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.75)
        sec.right_margin = Inches(0.75)

    commit_hash = get_git_commit()
    date_str = datetime.now().strftime("%B %d, %Y")

    # Cover Page
    title_p = doc.add_paragraph()
    title_p.paragraph_format.space_before = Pt(36)
    title_p.paragraph_format.space_after = Pt(12)
    t_run = title_p.add_run("THESIS REVISION PACKAGE")
    t_run.font.size = Pt(26)
    t_run.font.bold = True
    t_run.font.color.rgb = RGBColor(31, 73, 125)
    t_run.font.name = "Calibri"

    sub_p = doc.add_paragraph()
    sub_p.paragraph_format.space_after = Pt(24)
    s_run = sub_p.add_run("Consolidated Manuscript Insertions, Empirical Ablations & Response to Reviewers")
    s_run.font.size = Pt(14)
    s_run.font.italic = True
    s_run.font.color.rgb = RGBColor(89, 89, 89)

    meta_tbl = doc.add_table(rows=4, cols=2)
    meta_tbl.alignment = WD_TABLE_ALIGNMENT.LEFT
    meta_data = [
        ("Author:", "PhD Candidate"),
        ("Date:", date_str),
        ("Git Commit Hash:", commit_hash),
        ("Target System:", "DecenWatch — Decentralized Website Monitoring Framework")
    ]
    for idx, (k, v) in enumerate(meta_data):
        row = meta_tbl.rows[idx]
        p0 = row.cells[0].paragraphs[0]
        r0 = p0.add_run(k)
        r0.bold = True
        r0.font.size = Pt(10)
        p1 = row.cells[1].paragraphs[0]
        r1 = p1.add_run(v)
        r1.font.size = Pt(10)

    doc.add_paragraph().paragraph_format.space_after = Pt(24)

    h_exec = doc.add_heading("Executive Summary of Revisions", level=2)
    exec_p = doc.add_paragraph(
        "This revision package directly addresses Reviewer Comments 1 and 2. It provides exact, insert-ready text, "
        "reproducible empirical ablation tables, and publication-ready figures for inclusion in Chapters 4, 5, and the Appendix. "
        "All numerical findings are traced directly to experimental CSV files. Canonical benchmark results (Table 5.8, Table 5.9) "
        "remain completely unchanged as reported results of the integrated framework."
    )
    exec_p.paragraph_format.space_after = Pt(24)

    doc.add_page_break()

    # Read rendered markdown
    with open(OUT_MD, "r", encoding="utf-8") as f:
        md_text = f.read()

    # Parse sections and blocks
    # We will iterate through blocks of text, handling headers, paragraphs, tables, and images
    blocks = re.split(r"\n(?=#{1,4}\s+)", md_text)

    fig_map = {
        "F_A11_security_p1_attack_success": os.path.join(FIG_DIR, "F_A11_security_p1_attack_success.png"),
        "F_A5_attack_sweep": os.path.join(FIG_DIR, "F_A5_attack_sweep.png"),
        "F_A9_malicious_participation": os.path.join(FIG_DIR, "F_A9_malicious_participation.png"),
        "F_A10_canonical_decomposition": os.path.join(FIG_DIR, "F_A10_canonical_decomposition.png"),
        "F_A6_detection_ablation": os.path.join(FIG_DIR, "F_A6_detection_ablation.png")
    }

    for block in blocks:
        block = block.strip()
        if not block:
            continue

        # Check if block has header
        m_h = re.match(r"^(#{1,4})\s+(.*)", block)
        if m_h:
            h_level = len(m_h.group(1))
            h_text = m_h.group(2).strip()
            # Skip cover title in body
            if "THESIS REVISION PACKAGE:" in h_text:
                continue
            
            # Map heading level
            lvl = min(h_level, 4)
            h = doc.add_heading(h_text, level=lvl)
            h.paragraph_format.keep_with_next = True
            
            # Rest of block
            rest = block[m_h.end():].strip()
        else:
            rest = block

        # Process rest: split by tables, images, paragraphs
        # Find tables: lines starting with |
        sub_parts = re.split(r"(\n\|.*?\|\n(?:\|.*?\|\n)+)", "\n" + rest)
        for part in sub_parts:
            part = part.strip()
            if not part:
                continue
            if part.startswith("|") and part.endswith("|"):
                # Table
                parse_markdown_table_to_docx(doc, part)
            else:
                # Text paragraphs or images
                lines = part.split("\n")
                buf = []
                for line in lines:
                    line_s = line.strip()
                    # Check image
                    m_img = re.match(r"!\[(.*?)\]\((.*?)\)", line_s)
                    if m_img:
                        if buf:
                            p = doc.add_paragraph(" ".join(buf))
                            buf = []
                        caption = m_img.group(1)
                        img_rel = m_img.group(2)
                        img_key = os.path.splitext(os.path.basename(img_rel))[0]
                        img_path = fig_map.get(img_key, os.path.join(BASE_DIR, img_rel))
                        if os.path.exists(img_path):
                            p_img = doc.add_paragraph()
                            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                            run_img = p_img.add_run()
                            run_img.add_picture(img_path, width=Inches(6.0))
                            p_cap = doc.add_paragraph()
                            p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                            r_cap = p_cap.add_run(caption)
                            r_cap.font.size = Pt(9.0)
                            r_cap.font.italic = True
                    elif line_s.startswith("*Figure") and line_s.endswith("*"):
                        p_cap = doc.add_paragraph()
                        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        r_cap = p_cap.add_run(line_s.strip("*"))
                        r_cap.font.size = Pt(8.5)
                        r_cap.font.italic = True
                    elif line_s == "---":
                        # Divider
                        continue
                    elif line_s:
                        buf.append(line_s)
                    else:
                        if buf:
                            p = doc.add_paragraph(" ".join(buf))
                            p.paragraph_format.space_after = Pt(4)
                            buf = []
                if buf:
                    p = doc.add_paragraph(" ".join(buf))
                    p.paragraph_format.space_after = Pt(4)

    doc.save(OUT_DOCX)
    print(f"REVISION_DOCUMENT.docx generated at {OUT_DOCX} ({os.path.getsize(OUT_DOCX)} bytes).")

if __name__ == "__main__":
    build_markdown()
    build_docx()
