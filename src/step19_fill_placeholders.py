#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step19_fill_placeholders.py | Topic: 8
Purpose: Fill bootstrap placeholder values in v14 .tex files and recompile PDFs
"""
import json, subprocess
from pathlib import Path

WORK = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")
V14  = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state/final_submission/submitted_latex_packages/v14")
RESULTS = WORK / "outputs" / "metrics" / "step18_fullpipeline_bootstrap.json"

if not RESULTS.exists():
    print("ERROR: step18 results not found. Run step18_fullpipeline_bootstrap.py first.")
    raise SystemExit(1)

with open(RESULTS) as f:
    r = json.load(f)

opt    = r["full_pipeline_optimism"]
corr   = r["full_pipeline_corrected_auroc"]
add    = r["additional_optimism_from_hmm"]
delta  = r["corrected_delta_vs_E"]
valid  = r["valid_resamples"]

# Format nicely
opt_str   = f"{opt:.3f}"
corr_str  = f"{corr:.3f}"
add_str   = f"{add:.3f}"
delta_str = f"+{delta:.3f}" if delta >= 0 else f"{delta:.3f}"
valid_str = str(valid)

print(f"Full-pipeline optimism:     {opt_str}")
print(f"Corrected AUROC:            {corr_str}")
print(f"Additional HMM optimism:    {add_str}")
print(f"Corrected ΔAUROC vs E:      {delta_str}")
print(f"Valid resamples:            {valid_str}")

# Placeholder map
SUBS = {
    "[FULL\\_PIPELINE\\_OPTIMISM]":   opt_str,
    "[FULL\\_CORRECTED\\_AUROC]":     corr_str,
    "[ADDITIONAL\\_HMM\\_OPTIMISM]":  add_str,
    "[CORRECTED\\_DELTA\\_VS\\_E]":   delta_str,
    "[VALID\\_RESAMPLES]":            valid_str,
}

TARGET_FILES = [
    V14 / "main_manuscript" / "manuscript.tex",
    V14 / "supplementary"   / "supplementary.tex",
    V14 / "cover_letter"    / "cover_letter.tex",
]

for f in TARGET_FILES:
    txt = f.read_text()
    n_replaced = 0
    for placeholder, value in SUBS.items():
        count = txt.count(placeholder)
        if count > 0:
            txt = txt.replace(placeholder, value)
            n_replaced += count
            print(f"  {f.name}: replaced '{placeholder}' → '{value}' ({count}x)")
    f.write_text(txt)
    print(f"  {f.name}: {n_replaced} total replacements")

# Recompile PDFs
compile_targets = [
    (V14 / "main_manuscript", "manuscript.tex"),
    (V14 / "supplementary",   "supplementary.tex"),
    (V14 / "cover_letter",    "cover_letter.tex"),
]

for cwd, tex in compile_targets:
    for _ in range(2):  # Two passes for cross-references
        result = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", tex],
            cwd=cwd, capture_output=True, text=True
        )
        errors = [ln for ln in result.stdout.splitlines() if ln.startswith("!")]
        if errors:
            print(f"LaTeX ERROR in {tex}:")
            for e in errors:
                print(f"  {e}")
        else:
            print(f"  {tex}: compiled OK")

print("\nAll done. v14 PDFs are ready with bootstrap results.")
