import sys

from detector import PhishingMLClassifier, rate_domain_legitimacy
from main import load_regex_rules, load_whitelist

WHITELIST_PATH = "phishing_whitelist_database.xlsx"
ML_DATASET_PATH = "dataset_phishing.csv"

urls = [
    "w0lt-promotions.com",
    "payboxapp.com",
    "israelpost.delivery-update.cc",
    "huji.ac.il",
    "jerusalem.muni.il",
    "gov-il-claims.xyz",
    "bit-pay-il.com",
    "maccabi4u.co.il",
    "bankhapoalim-security.net",
    "wolt.com",
    "huji.ac.il.login-portal.info",
    "bankhapoalim.co.il",
    "1eumi.co.il",
    "bitpay.co.il",
    "gov.il",
    "paybox.verify-account.top",
    "clalit-health.net",
    "gettaxi.co.il",
    "jerusalem-muni.support",
    "btl.gov.il",
]


def main() -> None:
    whitelist = load_whitelist(WHITELIST_PATH)
    rules = load_regex_rules(WHITELIST_PATH)

    ml = PhishingMLClassifier()
    try:
        ml.train(ML_DATASET_PATH)
    except Exception as e:
        print(f"Error training ML model: {e}", file=sys.stderr)
        sys.exit(1)

    # Print table header to standard output stream
    headers = [
        "URL",
        "Base Domain",
        "Detection Method",
        "Closest Brand",
        "Edit Dist",
        "Sim Ratio",
        "Risk Score",
        "Risk Level",
    ]
    sys.stdout.buffer.write(
        (
            "| "
            + " | ".join(headers)
            + " |\n| "
            + " | ".join([":---"] * len(headers))
            + " |\n"
        ).encode("utf-8")
    )

    for url in urls:
        res = rate_domain_legitimacy(url, whitelist, rules, ml)
        closest_match = res["closest_match"]
        if closest_match == "N/A":
            closest_match = "-"

        # Safely compile the row and output as raw bytes to circumvent
        # console codepage issues
        row = (
            f"| {res['unknown_url']} "
            f"| {res['unknown_base']} "
            f"| {res['detection_method']} "
            f"| {closest_match} "
            f"| {res['edit_distance']} "
            f"| {res['similarity_ratio'] * 100:.1f}% "
            f"| {res['risk_score']}/100 "
            f"| {res['risk_level']} |\n"
        )
        sys.stdout.buffer.write(row.encode("utf-8"))


if __name__ == "__main__":
    main()
