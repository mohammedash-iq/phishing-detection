"""
train_model.py
─────────────────────────────────────────────────────
Trains a Naive Bayes classifier to detect phishing emails.

The model learns from a built-in dataset of phishing and safe
email examples, then saves itself to disk so the Flask app can
load it later without re-training every time.
"""

import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ─────────────────────────────────────────────────────
# SAMPLE DATASET
# Label 1 = Phishing   |   Label 0 = Safe
# ─────────────────────────────────────────────────────
EMAILS = [
    # ── Phishing emails ──────────────────────────────
    ("Urgent: Your bank account has been compromised. Click here to verify your details immediately.", 1),
    ("Congratulations! You have won a $1000 Amazon gift card. Claim your prize now by clicking this link.", 1),
    ("Your PayPal account has been limited. Please update your information to restore access.", 1),
    ("ALERT: Unusual sign-in activity detected. Verify your identity now or your account will be suspended.", 1),
    ("Dear customer, your Netflix subscription will expire. Update your payment details to continue.", 1),
    ("You have a pending package delivery. Confirm your address by clicking the link below.", 1),
    ("IRS Notice: You are owed a tax refund. Submit your banking details to receive your money.", 1),
    ("Your Apple ID has been locked for security reasons. Sign in to verify your account.", 1),
    ("WIN a FREE iPhone 15! You have been selected. Click here to claim within 24 hours.", 1),
    ("Password reset required: Someone tried to access your account. Click to reset your password now.", 1),
    ("Action Required: Your email storage is full. Click to upgrade and avoid losing emails.", 1),
    ("Your Social Security Number has been suspended. Call us immediately to reactivate it.", 1),
    ("Lottery Winner! Your email has been selected. Send us your bank details to claim your prize.", 1),
    ("Security alert: New login from unknown device. If this was not you, click here immediately.", 1),
    ("Update your bank information now or your account will be permanently closed within 48 hours.", 1),
    ("We noticed suspicious activity on your account. Provide your credentials to secure it.", 1),
    ("Your credit card has been charged $500. If you did not authorize this, click the link to dispute.", 1),
    ("Exclusive offer: Earn $5000 working from home. Apply now by entering your details.", 1),
    ("Your Dropbox account is about to be deactivated. Verify your email to keep access.", 1),
    ("FINAL WARNING: Your Microsoft account will be deleted. Confirm your information to prevent this.", 1),
    ("Dear user, confirm your identity to avoid account suspension. Click link to proceed.", 1),
    ("You are the lucky winner of our monthly draw. Provide details to claim $10,000 prize.", 1),
    ("Your Gmail has been hacked. Immediate action required. Login here to secure your account.", 1),
    ("Attention: Unauthorized transaction detected. Please verify your account to stop further charges.", 1),
    ("Free gift for you! Click the link and fill in your personal details to receive it.", 1),

    # ── Safe emails ───────────────────────────────────
    ("Hi John, just wanted to confirm our meeting tomorrow at 10 AM. Looking forward to seeing you.", 0),
    ("Dear Team, please find the attached quarterly report for your review. Let me know if you have questions.", 0),
    ("Your order #12345 has been shipped. Expected delivery: Thursday, March 20th.", 0),
    ("Reminder: Team standup meeting today at 3 PM in Conference Room B.", 0),
    ("Thank you for your purchase. Your receipt is attached. Contact support if you need help.", 0),
    ("Happy Birthday! Wishing you a wonderful day filled with joy and celebration.", 0),
    ("The project deadline has been extended to April 5th. Please update your task tracker accordingly.", 0),
    ("Newsletter: Read our latest blog post on Python tips and tricks for beginners.", 0),
    ("Your monthly bank statement is now available. Log in to your banking portal to view it.", 0),
    ("Hi Sarah, could you please review the document I sent yesterday and share your feedback?", 0),
    ("Invitation: You are invited to attend the annual company picnic on Saturday, May 10th.", 0),
    ("Course update: Your Python programming course lesson 5 is now available.", 0),
    ("Friendly reminder: Your library books are due next Monday. Please return or renew them.", 0),
    ("Thanks for contacting support. We will get back to you within 24 hours.", 0),
    ("Schedule update: The server maintenance will take place Sunday from 2 AM to 4 AM.", 0),
    ("Hi, I wanted to follow up on our conversation from last week. Have you had a chance to review?", 0),
    ("Your flight booking confirmation is attached. Check-in opens 24 hours before departure.", 0),
    ("Good morning! Here is the daily news digest for Wednesday. Have a great day!", 0),
    ("Reminder: Your annual health checkup is scheduled for next Friday at 9 AM.", 0),
    ("Welcome to our platform! Here are some tips to get you started.", 0),
    ("Project Alpha meeting notes from yesterday are now uploaded to the shared drive.", 0),
    ("Hi, your subscription renewal is coming up. No action needed, it will auto-renew on the 1st.", 0),
    ("Congratulations on completing the training program! Your certificate has been emailed.", 0),
    ("We have updated our privacy policy. Please review the changes on our website.", 0),
    ("Your homework submission has been received. Grades will be posted by Friday.", 0),
]


def train_and_save():
    """
    Train a Naive Bayes model on the email dataset and save it.
    Returns the accuracy percentage as a string.
    """
    texts  = [email for email, label in EMAILS]
    labels = [label  for email, label in EMAILS]

    # TF-IDF converts raw text into numerical features the model can read.
    # Think of it as counting important words and assigning weights.
    vectorizer = TfidfVectorizer(stop_words="english", max_features=3000)
    X = vectorizer.fit_transform(texts)

    # Split data: 80% for training, 20% for testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.2, random_state=42
    )

    # Naive Bayes is fast, simple, and works well for text classification
    model = MultinomialNB()
    model.fit(X_train, y_train)

    # Check how well the model does on emails it has never seen
    predictions = model.predict(X_test)
    accuracy    = round(accuracy_score(y_test, predictions) * 100, 2)

    # Save both the model and the vectorizer (we need both to make predictions)
    os.makedirs("model", exist_ok=True)
    with open("model/phishing_model.pkl", "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "model": model}, f)

    print(f"✅ Model trained! Accuracy: {accuracy}%")
    return accuracy


if __name__ == "__main__":
    # Allow running this file directly: python model/train_model.py
    train_and_save()