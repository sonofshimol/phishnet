import sys
from pathlib import Path

import openpyxl
import openpyxl.styles
import openpyxl.utils

from detector import (
    PhishingMLClassifier,
    is_shortening_service,
    rate_domain_legitimacy,
    resolve_redirect,
)
from main import load_regex_rules, load_whitelist, safe_print

WHITELIST_PATH = "phishing_whitelist_database.xlsx"
ML_DATASET_PATH = "dataset_phishing.csv"
BLIND_TEST_PATH = "blind_check_1807.xlsx"
OUTPUT_PATH = "blind_check_1807_results.xlsx"


def main() -> None:
    safe_print("=========================================")
    safe_print("     BLIND CHECK 1807 - EVALUATOR        ")
    safe_print("=========================================")

    # 1. Load Whitelists and Regex Rules
    safe_print("Loading whitelist and regex rules...")
    whitelist = load_whitelist(WHITELIST_PATH)
    rules = load_regex_rules(WHITELIST_PATH)
    safe_print(
        f"Loaded {len(whitelist)} brand domains and {len(rules)} regex rules."
    )

    # 2. Train ML Classifier
    safe_print(
        "\nTraining Phishing ML Classifier on dataset_phishing.csv..."
    )
    ml_classifier = PhishingMLClassifier()
    try:
        ml_classifier.train(ML_DATASET_PATH)
        safe_print("ML Model trained successfully using 25 core features!")
    except Exception as e:
        safe_print(f"Error training ML model: {e}")
        sys.exit(1)

    # 3. Load Blind Test File
    safe_print(f"\nLoading blind test Excel file: {BLIND_TEST_PATH}")
    if not Path(BLIND_TEST_PATH).exists():
        safe_print(
            f"Error: Blind test file not found at {BLIND_TEST_PATH}"
        )
        sys.exit(1)

    wb = openpyxl.load_workbook(BLIND_TEST_PATH, data_only=True)
    ws = wb.active
    max_row = ws.max_row
    safe_print(f"Total rows to evaluate: {max_row - 1}")

    # Create new workbook for results
    wb_out = openpyxl.Workbook()
    ws_out = wb_out.active
    ws_out.title = "Threat Evaluation Results"

    # Define headers
    headers = [
        "ID",
        "Input URL",
        "Risk Rating",
        "Risk Score",
        "Detection Method",
        "Closest Brand Match",
        "Is Short URL?",
        "Resolved Destination URL",
        "Resolved Risk Rating",
        "Resolved Risk Score",
    ]
    ws_out.append(headers)

    # Styling headers
    for col_idx in range(1, len(headers) + 1):
        cell = ws_out.cell(row=1, column=col_idx)
        cell.font = openpyxl.styles.Font(bold=True, color="FFFFFF")
        cell.fill = openpyxl.styles.PatternFill(
            start_color="333333",
            end_color="333333",
            fill_type="solid",
        )

    stats: dict[str, int] = {
        "SAFE": 0,
        "LOW": 0,
        "MEDIUM": 0,
        "HIGH": 0,
    }
    shorteners_resolved = 0

    safe_print(
        "\nEvaluating URLs (offline check is instant;"
        " redirects are resolved live)..."
    )

    # 4. Evaluate each URL
    for r in range(2, max_row + 1):
        url_id = ws.cell(row=r, column=1).value
        raw_url = ws.cell(row=r, column=2).value

        if not raw_url:
            continue

        url_str = str(raw_url).strip()

        # Run primary threat evaluation
        res = rate_domain_legitimacy(
            url_str, whitelist, rules, ml_classifier
        )

        is_short = "No"
        resolved_url = ""
        resolved_level: str | None = None
        resolved_score: int | None = None

        # Check if URL is from a shortening service
        if is_shortening_service(url_str):
            is_short = "Yes"
            shorteners_resolved += 1
            # Resolve redirect live
            resolved_dest = resolve_redirect(url_str)
            if resolved_dest != url_str:
                resolved_url = resolved_dest
                # Run threat evaluation on resolved destination
                res_dest = rate_domain_legitimacy(
                    resolved_url, whitelist, rules, ml_classifier
                )
                resolved_level = res_dest["risk_level"]
                resolved_score = res_dest["risk_score"]

        # Record metrics. If resolved destination is worse,
        # elevate the final risk rating.
        final_level = res["risk_level"]
        final_score = res["risk_score"]

        if (
            resolved_level is not None
            and resolved_score is not None
            and resolved_score > final_score
        ):
            final_level = resolved_level
            final_score = resolved_score

        stats[final_level] += 1

        # Format closest brand
        brand = res["closest_match"]
        if brand == "N/A":
            brand = "-"

        # Write to results row
        row_data = [
            url_id,
            url_str,
            res["risk_level"],
            f"{res['risk_score']}/100",
            res["detection_method"],
            brand,
            is_short,
            resolved_url if resolved_url else "-",
            resolved_level if resolved_level is not None else "-",
            (
                f"{resolved_score}/100"
                if resolved_score is not None
                else "-"
            ),
        ]
        ws_out.append(row_data)

        # Print progress
        if (r - 1) % 25 == 0 or r == max_row:
            safe_print(
                f" Progress: {r - 1} / {max_row - 1} URLs..."
            )

    # Adjust column widths for readability
    for col in ws_out.columns:
        max_len = max(len(str(cell.value or "")) for cell in col)
        col_letter = openpyxl.utils.get_column_letter(col[0].column)
        ws_out.column_dimensions[col_letter].width = max(
            max_len + 3, 10
        )

    # Save output workbook
    wb_out.save(OUTPUT_PATH)

    # Print results table to console
    safe_print("\n=========================================")
    safe_print("          EVALUATION SUMMARY             ")
    safe_print("=========================================")
    safe_print(f"Results saved to    : {OUTPUT_PATH}")
    safe_print(f"Total URLs Analyzed : {max_row - 1}")
    safe_print(f"Short URLs Resolved : {shorteners_resolved}")
    safe_print("-----------------------------------------")
    safe_print(f"SAFE links found    : {stats['SAFE']}")
    safe_print(f"LOW RISK links      : {stats['LOW']}")
    safe_print(f"MEDIUM RISK links   : {stats['MEDIUM']}")
    safe_print(f"HIGH RISK links     : {stats['HIGH']}")
    safe_print("=========================================")

    # Print full results table
    safe_print("\n--- FULL RESULTS TABLE ---\n")
    hdr = (
        "| # | URL | Risk | Score | Method | Brand |"
    )
    sep = "| :--- | :--- | :--- | :--- | :--- | :--- |"
    sys.stdout.buffer.write((hdr + "\n").encode("utf-8"))
    sys.stdout.buffer.write((sep + "\n").encode("utf-8"))

    for r in range(2, ws_out.max_row + 1):
        uid = str(ws_out.cell(row=r, column=1).value or "")
        url = str(ws_out.cell(row=r, column=2).value or "")
        rating = str(ws_out.cell(row=r, column=3).value or "")
        score = str(ws_out.cell(row=r, column=4).value or "")
        method = str(ws_out.cell(row=r, column=5).value or "")
        brand = str(ws_out.cell(row=r, column=6).value or "")
        line = f"| {uid} | {url} | {rating} | {score} | {method} | {brand} |"
        sys.stdout.buffer.write((line + "\n").encode("utf-8"))

    safe_print("")


if __name__ == "__main__":
    main()
