import sys
from pathlib import Path
import openpyxl

from detector import (
    PhishingMLClassifier,
    is_shortening_service,
    rate_domain_legitimacy,
    resolve_redirect,
)
from main import load_regex_rules, load_whitelist, safe_print

WHITELIST_PATH = "phishing_whitelist_database.xlsx"
ML_DATASET_PATH = "dataset_phishing.csv"
TEST_DATASET_PATH = "phishing_test_dataset_2141.xlsx"
TEST_LEGEND_PATH = "phishing_test_legend_2141.xlsx"
OUTPUT_PATH = "phishing_test_results_2141.xlsx"

def main():
    safe_print("=========================================")
    safe_print("     EVALUATING TEST DATASET 2141        ")
    safe_print("=========================================")

    # 1. Load Whitelists and Regex Rules
    safe_print("Loading whitelist and regex rules...")
    whitelist = load_whitelist(WHITELIST_PATH)
    rules = load_regex_rules(WHITELIST_PATH)
    safe_print(f"Loaded {len(whitelist)} brand domains and {len(rules)} regex rules.")

    # 2. Train ML Classifier
    safe_print("\nTraining Phishing ML Classifier on dataset_phishing.csv...")
    ml_classifier = PhishingMLClassifier()
    try:
        ml_classifier.train(ML_DATASET_PATH)
        safe_print("ML Model trained successfully!")
    except Exception as e:
        safe_print(f"Error training ML model: {e}")
        sys.exit(1)

    # 3. Load Test Dataset
    safe_print(f"\nLoading test dataset: {TEST_DATASET_PATH}")
    wb_test = openpyxl.load_workbook(TEST_DATASET_PATH, data_only=True)
    ws_test = wb_test["Phishing Test Dataset"]
    
    # Store predictions
    predictions = {}
    
    for r in range(2, ws_test.max_row + 1):
        uid = ws_test.cell(row=r, column=1).value
        url = ws_test.cell(row=r, column=2).value
        if not url:
            continue
        url_str = str(url).strip()
        
        # Run threat evaluation
        res = rate_domain_legitimacy(url_str, whitelist, rules, ml_classifier)
        
        # Live resolution if short URL
        final_level = res["risk_level"]
        final_score = res["risk_score"]
        is_short = False
        resolved_url = ""
        
        if is_shortening_service(url_str):
            is_short = True
            resolved_dest = resolve_redirect(url_str)
            if resolved_dest != url_str:
                resolved_url = resolved_dest
                res_dest = rate_domain_legitimacy(resolved_url, whitelist, rules, ml_classifier)
                if res_dest["risk_score"] > final_score:
                    final_level = res_dest["risk_level"]
                    final_score = res_dest["risk_score"]
        
        # Map our risk rating to binary classification
        # SAFE/LOW -> לגיטימי
        # MEDIUM/HIGH -> פישינג
        if final_level in ("SAFE", "LOW"):
            our_class = "לגיטימי"
        else:
            our_class = "פישינג"
            
        predictions[url_str] = {
            "id": uid,
            "url": url_str,
            "level": final_level,
            "score": final_score,
            "method": res["detection_method"],
            "our_class": our_class,
            "is_short": is_short,
            "resolved_url": resolved_url
        }
        
        if (r - 1) % 20 == 0 or r == ws_test.max_row:
            safe_print(f" Progress: {r - 1} / {ws_test.max_row - 1} URLs evaluated...")

    # Save to Excel
    wb_out = openpyxl.Workbook()
    ws_out = wb_out.active
    ws_out.title = "Evaluation Results"
    ws_out.append(["ID", "URL", "Prediction Class", "Risk Rating", "Risk Score", "Detection Method"])
    for p in predictions.values():
        ws_out.append([p["id"], p["url"], p["our_class"], p["level"], f"{p['score']}/100", p["method"]])
    wb_out.save(OUTPUT_PATH)
    safe_print(f"Saved predictions to: {OUTPUT_PATH}")

    # 4. Compare with Legend
    safe_print(f"\nLoading legend: {TEST_LEGEND_PATH}")
    wb_legend = openpyxl.load_workbook(TEST_LEGEND_PATH, data_only=True)
    ws_legend = wb_legend["Phishing Dataset Legend"]
    
    tp = [] # True Positives
    tn = [] # True Negatives
    fp = [] # False Positives
    fn = [] # False Negatives
    
    out = sys.stdout.buffer
    
    for r in range(2, ws_legend.max_row + 1):
        uid = ws_legend.cell(row=r, column=1).value
        url = ws_legend.cell(row=r, column=2).value
        truth = ws_legend.cell(row=r, column=3).value # לגיטימי or פישינג
        technique = ws_legend.cell(row=r, column=4).value
        
        if not url:
            continue
        url_str = str(url).strip()
        
        pred = predictions.get(url_str)
        if not pred:
            # Match variations
            for k, v in predictions.items():
                if url_str in k or k in url_str:
                    pred = v
                    break
        
        if not pred:
            continue
            
        pred_class = pred["our_class"]
        
        item_info = {
            "id": uid,
            "url": url_str,
            "truth": truth,
            "pred_class": pred_class,
            "level": pred["level"],
            "score": pred["score"],
            "method": pred["method"],
            "technique": technique
        }
        
        if truth == "פישינג":
            if pred_class == "פישינג":
                tp.append(item_info)
            else:
                fn.append(item_info)
        elif truth == "לגיטימי":
            if pred_class == "לגיטימי":
                tn.append(item_info)
            else:
                fp.append(item_info)
                
    total = len(tp) + len(tn) + len(fp) + len(fn)
    correct = len(tp) + len(tn)
    accuracy = correct / total * 100 if total > 0 else 0
    precision = len(tp) / (len(tp) + len(fp)) * 100 if (len(tp) + len(fp)) > 0 else 0
    recall = len(tp) / (len(tp) + len(fn)) * 100 if (len(tp) + len(fn)) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    out.write(f"\n=========================================\n".encode("utf-8"))
    out.write(f"          EVALUATION COMPARISON REPORT\n".encode("utf-8"))
    out.write(f"=========================================\n".encode("utf-8"))
    out.write(f"Total Evaluated       : {total}\n".encode("utf-8"))
    out.write(f"True Positives (TP)   : {len(tp)} (Phishing correctly caught)\n".encode("utf-8"))
    out.write(f"True Negatives (TN)   : {len(tn)} (Legitimate correctly cleared)\n".encode("utf-8"))
    out.write(f"False Positives (FP)  : {len(fp)} (Legitimate wrongly flagged)\n".encode("utf-8"))
    out.write(f"False Negatives (FN)  : {len(fn)} (Phishing missed)\n".encode("utf-8"))
    out.write(f"-----------------------------------------\n".encode("utf-8"))
    out.write(f"ACCURACY              : {accuracy:.2f}%\n".encode("utf-8"))
    out.write(f"PRECISION             : {precision:.2f}%\n".encode("utf-8"))
    out.write(f"RECALL                : {recall:.2f}%\n".encode("utf-8"))
    out.write(f"F1 SCORE              : {f1:.2f}%\n".encode("utf-8"))
    out.write(f"=========================================\n\n".encode("utf-8"))
    
    # Print mistakes
    if fp:
        out.write(f"=== FALSE POSITIVES (Wrongly Flagged as Phishing) ===\n".encode("utf-8"))
        out.write("| ID | URL | Truth | Our Class | Score | Method | Explanation |\n".encode("utf-8"))
        out.write("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n".encode("utf-8"))
        for item in fp:
            line = f"| {item['id']} | {item['url']} | {item['truth']} | {item['pred_class']} | {item['score']}/100 | {item['method']} | {item['technique']} |\n"
            out.write(line.encode("utf-8"))
        out.write(f"\n".encode("utf-8"))
        
    if fn:
        out.write(f"=== FALSE NEGATIVES (Missed Phishing) ===\n".encode("utf-8"))
        out.write("| ID | URL | Truth | Our Class | Score | Method | Explanation |\n".encode("utf-8"))
        out.write("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n".encode("utf-8"))
        for item in fn:
            line = f"| {item['id']} | {item['url']} | {item['truth']} | {item['pred_class']} | {item['score']}/100 | {item['method']} | {item['technique']} |\n"
            out.write(line.encode("utf-8"))
        out.write(f"\n".encode("utf-8"))

if __name__ == "__main__":
    main()
