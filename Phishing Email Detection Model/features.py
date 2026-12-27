"""Email feature extraction (URLs, phishing keywords, and stylistic signals)."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

URL_PATTERN = re.compile(
    r"(?:https?://|www\.)[^\s<>\"']+|(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?/[^\s<>\"']*",
    re.IGNORECASE,
)
IP_URL_PATTERN = re.compile(
    r"(?:https?://)?(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?:/[^\s<>\"']*)?",
    re.IGNORECASE,
)
SUSPICIOUS_TLD_PATTERN = re.compile(
    r"(?:https?://|www\.)[^/\s]+\.(?:invalid|test|xyz|top|click|gq|tk|ml|cf)(?:/|\b)",
    re.IGNORECASE,
)

PHISHING_KEYWORDS: tuple[str, ...] = (
    "urgent",
    "immediately",
    "verify",
    "suspended",
    "suspension",
    "click here",
    "confirm",
    "password",
    "credentials",
    "account",
    "expire",
    "expires",
    "locked",
    "unauthorized",
    "winner",
    "congratulations",
    "claim",
    "prize",
    "free",
    "wire transfer",
    "action required",
    "final notice",
    "frozen",
    "overdue",
)


def analyze_email_features(text: str) -> dict[str, Any]:
    """Extract human-readable URL, keyword, and stylistic features from an email."""
    lowered = text.lower()
    urls = URL_PATTERN.findall(text)
    ip_urls = IP_URL_PATTERN.findall(text)
    suspicious_tld_urls = SUSPICIOUS_TLD_PATTERN.findall(text)
    matched_keywords = [kw for kw in PHISHING_KEYWORDS if kw in lowered]

    alpha_chars = [c for c in text if c.isalpha()]
    uppercase_ratio = (
        sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)
        if alpha_chars
        else 0.0
    )
    digit_ratio = sum(1 for c in text if c.isdigit()) / len(text) if text else 0.0

    return {
        "urls": urls,
        "url_count": len(urls),
        "has_ip_url": int(bool(ip_urls)),
        "has_suspicious_tld": int(bool(suspicious_tld_urls)),
        "matched_keywords": matched_keywords,
        "urgent_keyword_count": len(matched_keywords),
        "exclamation_count": text.count("!"),
        "uppercase_ratio": round(uppercase_ratio, 4),
        "digit_ratio": round(digit_ratio, 4),
    }


class EmailFeatureExtractor(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer producing non-negative numeric email features."""

    FEATURE_NAMES: tuple[str, ...] = (
        "url_count",
        "has_ip_url",
        "has_suspicious_tld",
        "urgent_keyword_count",
        "exclamation_count",
        "uppercase_ratio",
        "digit_ratio",
    )

    def fit(self, X: Any, y: Any = None) -> "EmailFeatureExtractor":
        return self

    def transform(self, X: Any) -> np.ndarray:
        rows: list[list[float]] = []
        for text in X:
            feats = analyze_email_features(str(text))
            rows.append(
                [
                    float(feats["url_count"]),
                    float(feats["has_ip_url"]),
                    float(feats["has_suspicious_tld"]),
                    float(feats["urgent_keyword_count"]),
                    float(feats["exclamation_count"]),
                    float(feats["uppercase_ratio"]),
                    float(feats["digit_ratio"]),
                ]
            )
        return np.asarray(rows, dtype=np.float64)
