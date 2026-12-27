"""Unit tests for the Phishing Email Detection Model."""

import unittest

from features import analyze_email_features
from model import predict_email, train_and_evaluate


class TestPhishingDetector(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.metrics = train_and_evaluate(save_path=None)
        cls.pipeline = cls.metrics["pipeline"]

    def test_feature_extraction(self) -> None:
        sample = (
            "URGENT: Verify your password immediately at "
            "192.0.2.10/login or www.verify-now.invalid/auth!"
        )
        feats = analyze_email_features(sample)
        self.assertEqual(feats["url_count"], 2)
        self.assertEqual(feats["has_ip_url"], 1)
        self.assertEqual(feats["has_suspicious_tld"], 1)
        self.assertGreaterEqual(feats["urgent_keyword_count"], 3)
        self.assertEqual(feats["exclamation_count"], 1)

    def test_model_accuracy_and_confusion_matrix(self) -> None:
        self.assertGreaterEqual(self.metrics["accuracy"], 0.80)
        cm = self.metrics["confusion_matrix"]
        self.assertEqual(cm.shape, (2, 2))
        self.assertEqual(int(cm.sum()), self.metrics["test_size"])

    def test_predict_phishing_email(self) -> None:
        phish = (
            "URGENT: Your account is suspended. Click here immediately to confirm "
            "your password at 203.0.113.10/verify"
        )
        result = predict_email(phish, self.pipeline)
        self.assertEqual(result["label"], "Phishing")
        self.assertGreater(result["phishing_probability"], 0.5)

    def test_predict_safe_email(self) -> None:
        safe = (
            "Hi team, please find the notes from today's sprint meeting attached. "
            "Let's catch up tomorrow at 10 AM."
        )
        result = predict_email(safe, self.pipeline)
        self.assertEqual(result["label"], "Safe")
        self.assertGreater(result["safe_probability"], 0.5)


if __name__ == "__main__":
    unittest.main()
