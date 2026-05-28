import argparse
import sys
from pathlib import Path
from typing import Final

import openpyxl
import pandas as pd

from detector import (
    PhishingMLClassifier,
    is_shortening_service,
    rate_domain_legitimacy,
    resolve_redirect,
)

CSV_PATH: Final[str] = "Phishing_Legitimate_full.csv"
ML_DATASET_PATH: Final[str] = "dataset_phishing.csv"
WHITELIST_PATH: Final[str] = "phishing_whitelist_database.xlsx"


def safe_print(text: str) -> None:
    """Prints text safely, handling potential console encoding limitations.

    Specifically handles limitations such as CP1255 on Windows.
    """
    try:
        print(text)
    except UnicodeEncodeError:
        try:
            sys.stdout.buffer.write((text + "\n").encode("utf-8"))
        except Exception:
            # Fallback: strip out unicode characters that cannot be encoded
            print(text.encode("ascii", "ignore").decode())


def load_whitelist(path: str) -> list[str]:
    """Loads legitimate whitelisted domains from the Excel database."""
    file_path = Path(path)
    if not file_path.exists():
        safe_print(
            f"Warning: Whitelist database not found at {path}. Using default list."
        )
        return [
            "bankhapoalim.co.il",
            "leumi.co.il",
            "iec.co.il",
            "israelpost.co.il",
            "clalit.co.il",
        ]

    try:
        wb = openpyxl.load_workbook(file_path, data_only=True)
        ws = wb.active
        domains: list[str] = []
        # Legitimate domains list starts from row 13
        for row in range(13, ws.max_row + 1):
            val = ws.cell(row=row, column=3).value
            if val:
                domains.append(str(val).strip())
        return list(set(domains))
    except Exception as e:
        safe_print(f"Error reading whitelist database: {e}. Using fallback.")
        return [
            "bankhapoalim.co.il",
            "leumi.co.il",
            "iec.co.il",
            "israelpost.co.il",
            "clalit.co.il",
        ]


def load_regex_rules(path: str) -> list[tuple[str, str]]:
    """Loads Regex rules from rows 5 to 8 of the Excel database."""
    file_path = Path(path)
    if not file_path.exists():
        return []
    try:
        wb = openpyxl.load_workbook(file_path, data_only=True)
        ws = wb.active
        rules: list[tuple[str, str]] = []
        # Extract patterns and results from rows 5, 6, 7, 8
        for row in [5, 6, 7, 8]:
            pattern = ws.cell(row=row, column=2).value
            result = ws.cell(row=row, column=3).value
            if pattern and result:
                clean_pattern = str(pattern).strip().replace("\\\\", "\\")
                rules.append((clean_pattern, str(result).strip()))
        return rules
    except Exception as e:
        safe_print(f"Error loading regex rules: {e}")
        return []


def load_dataset(path: str) -> pd.DataFrame:
    """Loads the main phishing dataset and returns a pandas DataFrame."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    return pd.read_csv(file_path)


def analyze_dataset(df: pd.DataFrame) -> None:
    """Prints basic information about the dataset in a type-safe manner."""
    safe_print("=========================================")
    safe_print("      DATASET STATISTICAL OVERVIEW       ")
    safe_print("=========================================")
    safe_print(f"Total URL Samples : {df.shape[0]}")
    safe_print(f"Feature Dimension : {df.shape[1]}")

    # Class label distribution
    if "CLASS_LABEL" in df.columns:
        counts = df["CLASS_LABEL"].value_counts()
        legit = counts.get(0, 0)
        phish = counts.get(1, 0)
        safe_print(f"Legitimate Links  : {legit} ({legit / df.shape[0] * 100:.1f}%)")
        safe_print(f"Phishing Links    : {phish} ({phish / df.shape[0] * 100:.1f}%)")
    safe_print("=========================================\n")


def perform_domain_check(
    url: str,
    whitelist: list[str],
    rules: list[tuple[str, str]],
    ml_classifier: PhishingMLClassifier,
) -> None:
    """Evaluates a single URL and prints the typosquatting report."""
    result = rate_domain_legitimacy(url, whitelist, rules, ml_classifier)

    safe_print("=========================================")
    safe_print("      HYBRID ANTI-PHISHING EVALUATION    ")
    safe_print("=========================================")
    safe_print(f"Input URL        : {result['unknown_url']}")
    safe_print(f"Base Domain      : {result['unknown_base']}")
    safe_print("-----------------------------------------")
    safe_print(f"Detection Method : {result['detection_method']}")
    safe_print(f"Closest Brand    : {result['closest_match']}")
    safe_print(f"Brand Base       : {result['closest_base']}")
    safe_print(f"Edit Distance    : {result['edit_distance']} edits")
    safe_print(f"Similarity Ratio : {result['similarity_ratio'] * 100:.1f}%")
    safe_print("-----------------------------------------")

    score = result["risk_score"]
    level = result["risk_level"]

    if level == "SAFE":
        safe_print(f"RISK RATING      : \033[92mSAFE\033[0m ({score}/100)")
        safe_print(
            "Verification     : Domain is verified as legitimate and whitelisted."
        )
    elif level == "LOW":
        safe_print(f"RISK RATING      : \033[94mLOW RISK\033[0m ({score}/100)")
        safe_print("Verification     : Domain is unrelated to whitelisted brands.")
    elif level == "MEDIUM":
        safe_print(f"RISK RATING      : \033[93mMEDIUM RISK\033[0m ({score}/100)")
        safe_print("Verification     : Moderate risk features. Exercise caution.")
    elif level == "HIGH":
        safe_print(f"RISK RATING      : \033[91m!!! HIGH RISK !!!\033[0m ({score}/100)")
        if result["is_tld_spoof"]:
            safe_print("Threat Type      : TLD Spoofing / Impersonation Attack")
            safe_print(
                f"Warning          : Base domain matches whitelisted brand\n"
                f"                   '{result['closest_base']}'\n"
                f"                   but uses an unauthorized TLD!"
            )
        elif result["edit_distance"] <= 2:
            safe_print("Threat Type      : Typosquatting / Homograph Attack")
            safe_print(
                f"Warning          : Domain is extremely similar to whitelisted brand\n"
                f"                   '{result['closest_base']}'\n"
                f"                   (edit distance <= 2)!"
            )
        else:
            safe_print("Threat Type      : Generic Phishing URL Structure")
            safe_print(
                "Warning          : High probability of phishing lexical features\n"
                "                   detected by the Machine Learning classifier!"
            )
    safe_print("=========================================\n")

    # If the URL is from a known shortening service, resolve redirect and
    # evaluate destination
    if is_shortening_service(url):
        safe_print("🔄 Short URL detected! Attempting to resolve redirect...")
        resolved_url = resolve_redirect(url)
        if resolved_url != url:
            safe_print(f"🎯 Resolved Destination: {resolved_url}\n")
            safe_print("Evaluating the resolved destination URL:")
            perform_domain_check(resolved_url, whitelist, rules, ml_classifier)
        else:
            safe_print(
                "⚠️ Could not resolve redirect (destination URL did not "
                "change or request failed).\n"
            )


def run_demo(
    whitelist: list[str],
    rules: list[tuple[str, str]],
    ml_classifier: PhishingMLClassifier,
) -> None:
    """Runs a live demonstration with typical real-world cases."""
    demo_links = [
        "https://www.bankhapoalim.co.il/login",  # Exact whitelisted (Safe)
        "http://bankhapoal1m.co.il",  # Typosquatting (High)
        "http://leumi.cc/update-center",  # TLD Spoof (High)
        "http://payonlines.net/bill?inv=",  # Generic Phishing (High ML)
        "https://wee.ai/s/Ynmq22v",  # Shortener / Redirect (Medium/High)
        "https://gov.il.security-portal.xyz",  # Suspicious government spoof (High ML)
        "https://education.gov.il/students",  # Government whitelist (Safe Regex)
        "https://wikipedia.org/wiki/Main_Page",  # Unrelated (Low)
    ]

    safe_print("=========================================")
    safe_print("      LIVELY TYPOSQUATTING DEMO          ")
    safe_print("=========================================")
    safe_print(f"Legitimate Whitelist Database contains {len(whitelist)} brands.")
    safe_print(f"Active regex heuristic rules loaded: {len(rules)}\n")

    for idx, url in enumerate(demo_links, 1):
        safe_print(f"Demo Case #{idx}:")
        perform_domain_check(url, whitelist, rules, ml_classifier)


def main() -> None:
    """Main program router."""
    parser = argparse.ArgumentParser(
        description="Phish-Net: Anti-Phishing Typosquatting & Dataset Analyzer"
    )
    parser.add_argument(
        "--check",
        type=str,
        help="Evaluate an unknown URL against whitelisted brands",
    )
    parser.add_argument(
        "--demo", action="store_true", help="Run a quick typosquatting detector demo"
    )
    parser.add_argument(
        "--stats", action="store_true", help="Show full dataset statistics"
    )

    args = parser.parse_args()

    # Load legitimate domains and regex rules
    whitelist = load_whitelist(WHITELIST_PATH)
    rules = load_regex_rules(WHITELIST_PATH)

    # Initialize and train ML classifier on-the-fly
    ml_classifier = PhishingMLClassifier()
    safe_print("--------------------------------------------------")
    safe_print("Training Phishing ML Classifier on dataset_phishing.csv...")
    try:
        ml_classifier.train(ML_DATASET_PATH)
        safe_print("ML Model trained successfully using 25 core features!")
    except Exception as e:
        safe_print(f"Warning: Could not train ML model: {e}")
    safe_print("--------------------------------------------------\n")

    if args.check:
        perform_domain_check(args.check, whitelist, rules, ml_classifier)
    elif args.demo:
        run_demo(whitelist, rules, ml_classifier)
    elif args.stats:
        safe_print("Initializing Phishing Dataset Analyzer...")
        try:
            df = load_dataset(CSV_PATH)
            analyze_dataset(df)
        except Exception as e:
            safe_print(f"An error occurred: {e}")
    else:
        # Default behavior: run stats and a demo
        safe_print("No arguments provided. Running default overview and demo...\n")
        try:
            df = load_dataset(CSV_PATH)
            analyze_dataset(df)
        except Exception:
            pass
        run_demo(whitelist, rules, ml_classifier)


if __name__ == "__main__":
    main()
