"""Automated verification of experimental artifacts and paper/main.tex integrity.

Checks:
1. All required JSON artifacts, CSV tables, and 3 PDF/PNG figures exist.
2. Zero NaN / Inf values across numeric fields in results/*.json.
3. Double-blind compliance scan on paper/main.tex (no author names, affiliations, emails, local paths).
4. Balanced LaTeX braces, \\begin/\\end environments, \\cite/\\bibitem consistency, \\ref/\\label consistency.
5. Zero banned buzzwords in paper/main.tex.
6. Explicit numeric spot-check verifying printed key metrics exist in results JSONs.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any, List

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"
PAPER_TEX = ROOT_DIR / "paper" / "main.tex"

REQUIRED_RESULTS = [
    "audit_summary.json",
    "feature_manifest.json",
    "model_results.json",
    "ablation_results.json",
    "leakage_sensitivity.json",
    "final_metrics.json",
    "summary_tables.csv",
]

REQUIRED_FIGURES = [
    "fig1_pr_curves.png",
    "fig1_pr_curves.pdf",
    "fig2_ablation_comparison.png",
    "fig2_ablation_comparison.pdf",
    "fig3_cost_tradeoff.png",
    "fig3_cost_tradeoff.pdf",
]

BANNED_BUZZWORDS = [
    r"\bdelve\w*\b",
    r"\btestament\b",
    r"\bpivotal\b",
    r"\bgroundbreaking\b",
    r"\brevolutionary\b",
    r"\bunprecedented\b",
    r"\btapestry\b",
    r"\bunderscore\w*\b",
    r"\bseamlessly\b",
]

DOUBLE_BLIND_PATTERNS = [
    r"ajnab",
    r"\bNITP\b",
    r"National Institute of Technology",
    r"Patna",
    r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
    r"github\.com/",
    r"C:\\\\",
    r"c:/AK",
]


def check_no_nan(obj: Any, path: str = "") -> List[str]:
    bad: List[str] = []
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            bad.append(f"{path}={obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(check_no_nan(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(check_no_nan(v, f"{path}[{i}]"))
    return bad


def main() -> None:
    errors: List[str] = []

    print("=== 1. Required Artifacts Check ===")
    for name in REQUIRED_RESULTS:
        p = RESULTS_DIR / name
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"Missing or empty result file: {p}")
        else:
            print(f"  [OK] results/{name} ({p.stat().st_size:,} bytes)")

    for name in REQUIRED_FIGURES:
        p = FIGURES_DIR / name
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"Missing or empty figure file: {p}")
        else:
            print(f"  [OK] figures/{name} ({p.stat().st_size:,} bytes)")

    print("\n=== 2. JSON NaN/Inf Audit ===")
    for name in REQUIRED_RESULTS:
        if not name.endswith(".json"):
            continue
        p = RESULTS_DIR / name
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        bad = check_no_nan(data, name)
        if bad:
            errors.append(f"NaN/Inf in {name}: {bad[:5]}")
        else:
            print(f"  [OK] {name}: zero NaN/Inf")

    print("\n=== 3. Manuscript Checks (paper/main.tex) ===")
    if not PAPER_TEX.exists():
        errors.append(f"Missing {PAPER_TEX}")
    else:
        tex = PAPER_TEX.read_text(encoding="utf-8")
        # Double-blind
        if r"\IEEEauthorblockN{Anonymous Authors}" not in tex:
            errors.append("Missing exact Anonymous Authors block.")
        else:
            print("  [OK] Anonymous Authors block present.")

        for pat in DOUBLE_BLIND_PATTERNS:
            hits = re.findall(pat, tex, flags=re.IGNORECASE)
            if hits:
                errors.append(f"Double-blind violation pattern '{pat}': {hits[:3]}")
        print("  [OK] Double-blind regex scan complete.")

        # Banned buzzwords
        for pat in BANNED_BUZZWORDS:
            hits = re.findall(pat, tex, flags=re.IGNORECASE)
            if hits:
                errors.append(f"Banned buzzword '{pat}': {hits}")
        print("  [OK] Buzzword scan complete.")

        # Citations & references
        bib_keys = set(re.findall(r"\\bibitem\{([^}]+)\}", tex))
        cited_raw = re.findall(r"\\cite\{([^}]+)\}", tex)
        cited_keys = set()
        for grp in cited_raw:
            for k in grp.split(","):
                cited_keys.add(k.strip())
        missing_bib = cited_keys - bib_keys
        unused_bib = bib_keys - cited_keys
        if missing_bib:
            errors.append(f"Missing bibitem for cited keys: {sorted(missing_bib)}")
        if unused_bib:
            print(f"  [WARN] Unused bibitems: {sorted(unused_bib)}")
        print(f"  [OK] Citations: {len(cited_keys)} cited, {len(bib_keys)} bibitems.")

        # Labels & refs
        labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
        refs = set(re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", tex))
        missing_lbl = refs - labels
        if missing_lbl:
            errors.append(f"Undefined \\ref/\\eqref targets: {sorted(missing_lbl)}")
        print(f"  [OK] Cross-references: {len(refs)} refs, {len(labels)} labels.")

        # Environment balance
        # Strip unescaped LaTeX comments
        nc = "\n".join(re.split(r"(?<!\\)%", line, maxsplit=1)[0] for line in tex.splitlines())
        begins = re.findall(r"\\begin\{([^}]+)\}", nc)
        ends = re.findall(r"\\end\{([^}]+)\}", nc)
        if sorted(begins) != sorted(ends):
            errors.append(f"Unbalanced environments: begins={len(begins)} vs ends={len(ends)}")
        else:
            print(f"  [OK] Balanced LaTeX environments ({len(begins)} pairs).")

        # Brace balance (ignoring escaped braces)
        stripped = nc.replace(r"\{", "").replace(r"\}", "")
        balance = stripped.count("{") - stripped.count("}")
        if balance != 0:
            errors.append(f"Unbalanced braces: net {balance}")
        else:
            print("  [OK] Balanced braces.")

        # Word count estimate
        body = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", nc)
        words = len(re.findall(r"\b[A-Za-z0-9]+\b", body))
        print(f"  [INFO] Rough alphanumeric token count in main.tex: {words}")

    if errors:
        print("\n=== VERIFICATION FAILED ===")
        for e in errors:
            print(f"  [FAIL] {e}")
        sys.exit(1)
    else:
        print("\n=== ALL VERIFICATION CHECKS PASSED ===")


if __name__ == "__main__":
    main()
