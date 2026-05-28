import codecs
import re
import ssl
import urllib.parse
import urllib.request
from typing import TypedDict

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Selected 25 highly-predictive lexical features
FEATURES: list[str] = [
    "length_url",
    "length_hostname",
    "ip",
    "nb_dots",
    "nb_hyphens",
    "nb_at",
    "nb_qm",
    "nb_and",
    "nb_eq",
    "nb_underscore",
    "nb_slash",
    "nb_colon",
    "nb_space",
    "nb_www",
    "nb_com",
    "nb_dslash",
    "ratio_digits_url",
    "ratio_digits_host",
    "punycode",
    "port",
    "nb_subdomains",
    "prefix_suffix",
    "shortening_service",
    "phish_hints",
    "suspecious_tld",
]


class LegitimacyRating(TypedDict):
    unknown_url: str
    unknown_base: str
    closest_match: str
    closest_base: str
    edit_distance: int
    similarity_ratio: float
    risk_score: int
    risk_level: str
    is_whitelisted: bool
    is_tld_spoof: bool
    detection_method: str


def levenshtein_distance(s1: str, s2: str) -> int:
    """Computes the Levenshtein distance between two strings."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)

    if len(s2) == 0:
        return len(s1)

    previous_row: list[int] = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current_row: list[int] = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def extract_base_domain(url_or_domain: str) -> str:
    """Extracts the registered base domain from a URL or domain string."""
    s: str = url_or_domain.strip().lower()
    if "://" in s:
        s = s.split("://", 1)[1]

    # Strip paths, queries, fragments, ports
    s = s.split("/", 1)[0]
    s = s.split("?", 1)[0]
    s = s.split("#", 1)[0]
    s = s.split(":", 1)[0]

    parts: list[str] = s.split(".")
    if len(parts) <= 1:
        return s

    # Multi-part TLD heuristic (e.g. co.il, co.uk, gov.il, com.ua)
    if len(parts) >= 3:
        last: str = parts[-1]
        second_last: str = parts[-2]
        # Pattern: short extensions and country codes
        if (
            len(last) <= 3
            and len(second_last) <= 3
            and last not in {"com", "net", "org"}
        ):
            return parts[-3]

    return parts[-2]


def extract_registered_domain(url_or_domain: str) -> str:
    """Extracts the registered domain (e.g., brand.com or brand.co.il)."""
    s: str = url_or_domain.strip().lower()
    if "://" in s:
        s = s.split("://", 1)[1]

    # Strip paths, queries, fragments, ports
    s = s.split("/", 1)[0]
    s = s.split("?", 1)[0]
    s = s.split("#", 1)[0]
    s = s.split(":", 1)[0]

    parts: list[str] = s.split(".")
    if len(parts) <= 1:
        return s

    # Multi-part TLD heuristic
    if len(parts) >= 3:
        last: str = parts[-1]
        second_last: str = parts[-2]
        if (
            len(last) <= 3
            and len(second_last) <= 3
            and last not in {"com", "net", "org"}
        ):
            return f"{parts[-3]}.{parts[-2]}.{parts[-1]}"

    return f"{parts[-2]}.{parts[-1]}"


def extract_url_features(url: str) -> dict[str, float]:
    """Extracts lexical features from a raw URL for the ML classifier."""
    features: dict[str, float] = {}
    url_lower = url.strip().lower()

    # URL length
    features["length_url"] = float(len(url))

    # Hostname and Clean Domain parsing
    try:
        parsed = urllib.parse.urlparse(url)
        hostname = parsed.netloc or ""
        if not hostname and "://" not in url:
            # Re-parse if no protocol is given
            parsed = urllib.parse.urlparse("http://" + url)
            hostname = parsed.netloc or ""
    except Exception:
        hostname = ""

    host_clean = hostname.split(":")[0]
    features["length_hostname"] = float(len(host_clean))

    # IP check
    is_ip = (
        1.0 if re.match(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$", host_clean) else 0.0
    )
    features["ip"] = is_ip

    # Counts
    features["nb_dots"] = float(url.count("."))
    features["nb_hyphens"] = float(url.count("-"))
    features["nb_at"] = float(url.count("@"))
    features["nb_qm"] = float(url.count("?"))
    features["nb_and"] = float(url.count("&"))
    features["nb_eq"] = float(url.count("="))
    features["nb_underscore"] = float(url.count("_"))
    features["nb_slash"] = float(url.count("/"))
    features["nb_colon"] = float(url.count(":"))

    space_count = url.count(" ") + url.count("%20")
    features["nb_space"] = float(space_count)
    features["nb_www"] = float(url_lower.count("www"))
    features["nb_com"] = float(url_lower.count("com"))

    dslash_count = url.count("//")
    if "://" in url:
        dslash_count -= 1
    features["nb_dslash"] = float(max(0, dslash_count))

    # Digit ratios
    digits_url = sum(c.isdigit() for c in url)
    features["ratio_digits_url"] = float(digits_url / len(url)) if len(url) > 0 else 0.0

    digits_host = sum(c.isdigit() for c in host_clean)
    features["ratio_digits_host"] = (
        float(digits_host / len(host_clean)) if len(host_clean) > 0 else 0.0
    )

    features["punycode"] = 1.0 if "xn--" in host_clean else 0.0

    # Port
    port_present = 0.0
    try:
        if parsed.port is not None:
            port_present = 1.0
    except Exception:
        pass
    features["port"] = port_present

    # Subdomains
    sub_parts = host_clean.split(".")
    nb_subs = max(0, len(sub_parts) - 2)
    features["nb_subdomains"] = float(nb_subs)

    features["prefix_suffix"] = 1.0 if "-" in host_clean else 0.0

    # Shorteners
    shorteners = {
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "rebrand.ly",
        "wee.ai",
        "is.gd",
        "buff.ly",
        "bit.do",
    }
    features["shortening_service"] = (
        1.0
        if host_clean in shorteners or extract_registered_domain(url) in shorteners
        else 0.0
    )

    # Phish hints
    hints = [
        "login",
        "signin",
        "secure",
        "update",
        "banking",
        "pay",
        "verify",
        "account",
        "bill",
        "admin",
        "webscr",
        "confirm",
    ]
    phish_hints_count = sum(1 for hint in hints if hint in url_lower)
    features["phish_hints"] = float(phish_hints_count)

    # Suspicious TLD
    suspicious_tlds = {
        ".xyz",
        ".cc",
        ".info",
        ".top",
        ".tk",
        ".ml",
        ".ga",
        ".cf",
        ".gq",
        ".club",
        ".work",
        ".click",
        ".support",
        ".vip",
        ".fit",
    }
    is_suspicious = 0.0
    for tld in suspicious_tlds:
        if host_clean.endswith(tld):
            is_suspicious = 1.0
            break
    features["suspecious_tld"] = is_suspicious

    return features


def evaluate_regex_rules(url: str, rules: list[tuple[str, str]]) -> str | None:
    """Evaluates the URL against Regex rules and returns the override level."""
    # Isolate domain for match checks
    s: str = url.strip().lower()
    if "://" in s:
        s = s.split("://", 1)[1]
    domain = s.split("/", 1)[0].split("?", 1)[0].split(":", 1)[0]

    for pattern, risk in rules:
        try:
            # If the pattern is checking for shortening services, avoid partial matches in domain
            # e.g., "t.co" matching "ynet.co.il"
            if "t\\.co" in pattern:
                # Require boundary for t.co
                boundary_pattern = pattern.replace("t\\.co", r"(?:^|\.)t\.co\b")
                if re.search(boundary_pattern, domain):
                    return risk
                continue

            # Standard regex rule matching - only run on domain to prevent trailing slash / path false positives
            if re.search(pattern, domain):
                return risk
        except Exception:
            continue
    return None



class PhishingMLClassifier:
    """Machine learning model classifier using RandomForest."""

    def __init__(self) -> None:
        self.model = RandomForestClassifier(
            n_estimators=30, max_depth=10, random_state=42
        )
        self.is_trained = False

    def train(self, dataset_path: str) -> None:
        """Trains the Random Forest model on 25 selected features."""
        df = pd.read_csv(dataset_path)
        # Convert target
        df["target"] = df["status"].map({"legitimate": 0, "phishing": 1})

        x = df[FEATURES]
        y = df["target"]

        self.model.fit(x, y)
        self.is_trained = True

    def predict_probability(self, url: str) -> float:
        """Predicts the phishing probability of a given URL (0.0 to 1.0)."""
        if not self.is_trained:
            return 0.0

        features = extract_url_features(url)
        x_test = pd.DataFrame([features])[FEATURES]
        prob = self.model.predict_proba(x_test)[0][1]
        return float(prob)


def rate_domain_legitimacy(
    unknown_url: str,
    whitelist: list[str],
    rules: list[tuple[str, str]] | None = None,
    ml_classifier: PhishingMLClassifier | None = None,
) -> LegitimacyRating:
    """Rates the legitimacy of an unknown URL using a hybrid approach."""
    # Decode any Punycode parts to Unicode and check for Mixed-Script Homograph Attacks
    decoded_url = decode_punycode_url(unknown_url)

    # Check if the hostname contains mixed scripts (characteristic of Homograph Attacks)
    try:
        parsed_url = urllib.parse.urlparse(decoded_url)
        hostname = parsed_url.netloc or ""
        if not hostname and "://" not in decoded_url:
            parsed_url = urllib.parse.urlparse("http://" + decoded_url)
            hostname = parsed_url.netloc or ""
        host_clean = hostname.split(":")[0]

        # Check all parts of the hostname
        for part in host_clean.split("."):
            if is_mixed_script(part):
                # Flag immediate HIGH RISK for mixed-script homograph attacks
                return LegitimacyRating(
                    unknown_url=unknown_url,
                    unknown_base=extract_base_domain(
                        extract_registered_domain(decoded_url)
                    ),
                    closest_match="N/A",
                    closest_base="N/A",
                    edit_distance=999,
                    similarity_ratio=0.0,
                    risk_score=96,
                    risk_level="HIGH",
                    is_whitelisted=False,
                    is_tld_spoof=False,
                    detection_method=(
                        "Tirith Heuristics: Mixed-Script Homograph IDN Attack"
                    ),
                )
    except Exception:
        pass

    # Use the decoded URL for the registered/base domain extraction
    # so Levenshtein catches homographs
    unknown_reg_domain: str = extract_registered_domain(decoded_url)
    unknown_base: str = extract_base_domain(unknown_reg_domain)

    # Clean and extend the whitelist with famous/secondary brand domains
    extended_whitelist = list(whitelist)
    additional_brands = [
        "hapoalim.co.il",
        "bankdiscount.co.il",
        "ynet.co.il",
        "calcalist.co.il",
        "shufersal.co.il",
        "rami-levy.co.il",
        "zara.com",
        "bug.co.il",
        "ivory.co.il",
        "ksp.co.il",
        "walla.co.il",
        "paybox.co.il",
        "payboxapp.com",
        "nevo.co.il",
        "madlan.co.il",
        "yad2.co.il",
        "telebank.co.il",
        "bitpay.co.il",
        "boi.gov.il",
        "boi.org.il",
        "hot.co.il",
        "hotmobile.co.il",
    ]
    for b in additional_brands:
        if b not in extended_whitelist:
            extended_whitelist.append(b)

    cleaned_whitelist: list[str] = []
    for item in extended_whitelist:
        cleaned_whitelist.append(extract_registered_domain(item))

    # 1. Exact match checking (whitelisted) - CHECKED FIRST!
    if unknown_reg_domain in cleaned_whitelist:
        whitelist_idx = cleaned_whitelist.index(unknown_reg_domain)
        w_orig = extended_whitelist[whitelist_idx]
        w_base = extract_base_domain(w_orig)
        return LegitimacyRating(
            unknown_url=unknown_url,
            unknown_base=unknown_base,
            closest_match=w_orig,
            closest_base=w_base,
            edit_distance=0,
            similarity_ratio=1.0,
            risk_score=0,
            risk_level="SAFE",
            is_whitelisted=True,
            is_tld_spoof=False,
            detection_method="Legitimate Whitelist Exact Match",
        )

    # 2. Regex overrides - CHECKED SECOND!
    if rules:
        override = evaluate_regex_rules(unknown_url, rules)
        if override:
            risk_level = "LOW"
            score = 15
            method = f"Regex Rule Match: {override}"

            if "בטוח" in override or "safe" in override.lower():
                risk_level = "SAFE"
                score = 0
                return LegitimacyRating(
                    unknown_url=unknown_url,
                    unknown_base=unknown_base,
                    closest_match="N/A",
                    closest_base="N/A",
                    edit_distance=999,
                    similarity_ratio=0.0,
                    risk_score=score,
                    risk_level=risk_level,
                    is_whitelisted=True,
                    is_tld_spoof=False,
                    detection_method=method,
                )
            if "חשד גבוה" in override or "high" in override.lower():
                risk_level = "HIGH"
                score = 98
                return LegitimacyRating(
                    unknown_url=unknown_url,
                    unknown_base=unknown_base,
                    closest_match="N/A",
                    closest_base="N/A",
                    edit_distance=999,
                    similarity_ratio=0.0,
                    risk_score=score,
                    risk_level=risk_level,
                    is_whitelisted=False,
                    is_tld_spoof=False,
                    detection_method=method,
                )
            if "חשוד" in override or "suspect" in override.lower():
                risk_level = "MEDIUM"
                score = 65
                return LegitimacyRating(
                    unknown_url=unknown_url,
                    unknown_base=unknown_base,
                    closest_match="N/A",
                    closest_base="N/A",
                    edit_distance=999,
                    similarity_ratio=0.0,
                    risk_score=score,
                    risk_level=risk_level,
                    is_whitelisted=False,
                    is_tld_spoof=False,
                    detection_method=method,
                )

    # 3. Find the closest match from the whitelist by base domain using visual lookalike normalization
    def normalize_lookalikes(text: str) -> str:
        return text.lower().replace("0", "o").replace("1", "l").replace("rn", "m")

    norm_unknown_base = normalize_lookalikes(unknown_base)

    best_dist: int = 999
    best_ratio: float = 0.0
    best_match_orig: str = ""
    best_match_base: str = ""

    for w_orig in extended_whitelist:
        w_base = extract_base_domain(w_orig)
        norm_w_base = normalize_lookalikes(w_base)
        dist = levenshtein_distance(norm_unknown_base, norm_w_base)

        max_len = max(len(norm_unknown_base), len(norm_w_base))
        ratio = 1.0 - (dist / max_len) if max_len > 0 else 0.0

        if ratio > best_ratio or (ratio == best_ratio and dist < best_dist):
            best_dist = dist
            best_ratio = ratio
            best_match_orig = w_orig
            best_match_base = w_base

    # Evaluate TLD Spoofing
    is_tld_spoof = False
    if best_dist == 0:
        is_tld_spoof = True

    # Check for combo-squatting or brand inclusions
    # only for brand bases of length >= 3 to avoid short false positives
    is_combo_squot = False
    combo_brand = ""
    for w_orig in extended_whitelist:
        w_base = extract_base_domain(w_orig)
        norm_w_base = normalize_lookalikes(w_base)
        if len(norm_w_base) >= 3:
            # Check if brand base is in the unknown base (e.g. cellcom-login, yad2-deals)
            if norm_w_base in norm_unknown_base and norm_w_base != norm_unknown_base:
                # Ensure it's separated by hyphen, dot, or has a small length difference
                if (
                    f"{norm_w_base}-" in norm_unknown_base or 
                    f"-{norm_w_base}" in norm_unknown_base or
                    (len(norm_unknown_base) - len(norm_w_base) <= 3)
                ):
                    is_combo_squot = True
                    combo_brand = w_orig
                    break

    trigger_typosquatting = (
        is_tld_spoof or 
        best_ratio >= 0.70 or 
        is_combo_squot or
        (best_dist <= 2 and len(norm_unknown_base) >= 4)
    )

    # 4. Integrate Brand Similarity (Typosquatting Check)
    if trigger_typosquatting:
        risk_score = 95
        risk_level = "HIGH"
        method = "Edit Distance / Typosquatting Match"
        
        if is_combo_squot:
            method = f"Combo-squatting Match (Impersonating brand: {combo_brand})"
        elif is_tld_spoof:
            method = f"TLD Spoofing Match (Impersonating brand: {best_match_orig})"
        elif best_dist <= 2:
            risk_score = 95
            risk_level = "HIGH"
            method = f"Typosquatting Match (Similarity: {best_ratio*100:.1f}%)"
        else:
            risk_score = int(best_ratio * 100)
            risk_level = "HIGH" if best_dist <= 2 else "MEDIUM"
            method = f"Typosquatting Match (Similarity: {best_ratio*100:.1f}%)"

        return LegitimacyRating(
            unknown_url=unknown_url,
            unknown_base=unknown_base,
            closest_match=best_match_orig if not is_combo_squot else combo_brand,
            closest_base=best_match_base if not is_combo_squot else extract_base_domain(combo_brand),
            edit_distance=best_dist if not is_combo_squot else 999,
            similarity_ratio=best_ratio if not is_combo_squot else 0.0,
            risk_score=risk_score,
            risk_level=risk_level,
            is_whitelisted=False,
            is_tld_spoof=is_tld_spoof,
            detection_method=method,
        )

    # 5. Fallback to Machine Learning Classifier
    if ml_classifier and ml_classifier.is_trained:
        ml_prob = ml_classifier.predict_probability(unknown_url)
        ml_score = int(ml_prob * 100)

        risk_level = "LOW"
        if ml_prob >= 0.70:
            risk_level = "HIGH"
        elif ml_prob >= 0.40:
            risk_level = "MEDIUM"

        method = f"Machine Learning (phishing prob: {ml_prob * 100:.1f}%)"
        return LegitimacyRating(
            unknown_url=unknown_url,
            unknown_base=unknown_base,
            closest_match=best_match_orig,
            closest_base=best_match_base,
            edit_distance=best_dist,
            similarity_ratio=best_ratio,
            risk_score=ml_score,
            risk_level=risk_level,
            is_whitelisted=False,
            is_tld_spoof=False,
            detection_method=method,
        )

    # Fallback default if no ML
    score = int(best_ratio * 30)
    return LegitimacyRating(
        unknown_url=unknown_url,
        unknown_base=unknown_base,
        closest_match=best_match_orig,
        closest_base=best_match_base,
        edit_distance=best_dist,
        similarity_ratio=best_ratio,
        risk_score=score,
        risk_level="LOW",
        is_whitelisted=False,
        is_tld_spoof=False,
        detection_method="Default Heuristics (Low Brand Similarity)",
    )


def is_shortening_service(url: str) -> bool:
    """Checks if the URL is hosted on a known URL shortening service."""
    try:
        parsed = urllib.parse.urlparse(url)
        hostname = parsed.netloc or ""
        if not hostname and "://" not in url:
            parsed = urllib.parse.urlparse("http://" + url)
            hostname = parsed.netloc or ""
    except Exception:
        hostname = ""

    host_clean = hostname.split(":")[0].lower()

    shorteners = {
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "rebrand.ly",
        "wee.ai",
        "is.gd",
        "buff.ly",
        "bit.do",
    }
    return host_clean in shorteners or extract_registered_domain(url) in shorteners


def resolve_redirect(url: str) -> str:
    """Follows HTTP redirects and parses warning pages (e.g. Bit.ly warning page)

    to find the true landing page URL.
    """
    target_url = url.strip()
    if not target_url.startswith(("http://", "https://")):
        target_url = "http://" + target_url

    # Create unverified SSL context to bypass potential verification
    # errors on some systems
    context = ssl._create_unverified_context()

    # User-agent to prevent blocks by shortening services
    req = urllib.request.Request(
        target_url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        },
    )

    try:
        # We set a 5-second timeout to avoid locking up on dead links
        with urllib.request.urlopen(req, timeout=5, context=context) as response:
            final_url = str(response.geturl())

            # Specific check for Bit.ly spam/warning page
            if "bit.ly" in target_url or "bitly.com" in final_url:
                try:
                    html = response.read().decode("utf-8", errors="ignore")
                    match = re.search(r'id="clickthrough"[^>]*href="([^"]+)"', html)
                    if not match:
                        match = re.search(r'href="([^"]+)"[^>]*id="clickthrough"', html)
                    if match:
                        return str(match.group(1))
                except Exception:
                    pass

            return final_url
    except Exception:
        return url


def is_mixed_script(label: str) -> bool:
    """Checks if a DNS label contains a combination of Latin and non-Latin characters.

    This is a hallmark of Homograph IDN attacks.
    """
    has_latin = False
    has_non_latin = False

    for char in label:
        if char.isdigit() or char in "-_":
            continue

        codepoint = ord(char)
        # Latin range (Basic Latin, Latin-1 Supplement, Latin Extended)
        if (
            (65 <= codepoint <= 90)
            or (97 <= codepoint <= 122)
            or (192 <= codepoint <= 591)
        ):
            has_latin = True
        else:
            has_non_latin = True

        if has_latin and has_non_latin:
            return True

    return False


def decode_punycode_url(url: str) -> str:
    """Decodes any Punycode parts (xn--) in the URL's hostname to Unicode."""
    try:
        parsed = urllib.parse.urlparse(url)
        hostname = parsed.netloc or ""
        if not hostname and "://" not in url:
            parsed = urllib.parse.urlparse("http://" + url)
            hostname = parsed.netloc or ""

        host_clean = hostname.split(":")[0]
        if "xn--" in host_clean:
            # Decode each part of the hostname
            parts = host_clean.split(".")
            decoded_parts = []
            for part in parts:
                if part.startswith("xn--"):
                    try:
                        decoded_part = codecs.decode(part.encode("ascii"), "idna")
                        decoded_parts.append(decoded_part)
                    except Exception:
                        decoded_parts.append(part)
                else:
                    decoded_parts.append(part)

            decoded_host = ".".join(decoded_parts)
            # Reconstruct the URL with the decoded hostname
            if parsed.netloc:
                # Keep port if present
                port_suffix = (
                    ":" + hostname.split(":", 1)[1] if ":" in hostname else ""
                )
                new_netloc = decoded_host + port_suffix
                new_parsed = parsed._replace(netloc=new_netloc)
                return urllib.parse.urlunparse(new_parsed)

            return decoded_host
    except Exception:
        pass
    return url
