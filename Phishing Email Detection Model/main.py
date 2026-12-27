"""Interactive CLI for training, evaluating, and testing the Phishing Email Detection Model."""

from __future__ import annotations

from model import predict_email, train_and_evaluate


def print_confusion_matrix(cm) -> None:
    """Print a labeled 2x2 confusion matrix to the console."""
    tn, fp, fn, tp = cm.ravel()
    print("\n--- Confusion Matrix ---")
    print("                  Predicted Safe   Predicted Phishing")
    print(f"Actual Safe       {tn:<16} {fp}")
    print(f"Actual Phishing   {fn:<16} {tp}")


def display_prediction(result: dict) -> None:
    """Pretty-print classification result and extracted email features."""
    feats = result["features"]
    print("\n--- Prediction Result ---")
    print(f"Classification:       {result['label']}")
    print(f"Confidence:           {result['confidence'] * 100:.2f}%")
    print(f"Phishing Probability: {result['phishing_probability'] * 100:.2f}%")
    print(f"Safe Probability:     {result['safe_probability'] * 100:.2f}%")

    print("\n--- Extracted Email Features ---")
    print(f"URLs Detected ({feats['url_count']}):   {feats['urls'] or 'None'}")
    print(f"IP-Based URL:         {'Yes' if feats['has_ip_url'] else 'No'}")
    print(f"Suspicious TLD:       {'Yes' if feats['has_suspicious_tld'] else 'No'}")
    print(
        f"Urgent Keywords ({feats['urgent_keyword_count']}): "
        f"{', '.join(feats['matched_keywords']) if feats['matched_keywords'] else 'None'}"
    )
    print(f"Exclamation Marks:    {feats['exclamation_count']}")
    print(f"Uppercase Ratio:      {feats['uppercase_ratio'] * 100:.1f}%")


def main() -> None:
    """Train the model, display metrics, and launch interactive email classification."""
    print("=== Phishing Email Detection Model (Scikit-learn) ===")
    metrics = train_and_evaluate()

    print(
        f"\nDataset loaded: {metrics['dataset_size']} emails "
        f"(Train: {metrics['train_size']}, Test: {metrics['test_size']})"
    )
    print(f"Model Accuracy: {metrics['accuracy'] * 100:.2f}%")
    print_confusion_matrix(metrics["confusion_matrix"])
    print("\n--- Classification Report ---")
    print(metrics["classification_report"])

    pipeline = metrics["pipeline"]

    print("Enter an email message to classify (type 'exit' to quit).")
    while True:
        email_text = input("\nEmail text: ").strip()
        if not email_text:
            print("Please enter some email text or type 'exit'.")
            continue
        if email_text.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        result = predict_email(email_text, pipeline)
        display_prediction(result)


if __name__ == "__main__":
    main()
