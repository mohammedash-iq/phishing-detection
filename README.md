# PhishGuard

AI-powered phishing email detection system built with Flask and scikit-learn.

## Setup

1. Create a virtual environment:
   ```bash
   python -m venv venv
   ```
2. Activate it:
   - Windows: `venv\\Scripts\\activate`
   - macOS/Linux: `source venv/bin/activate`
3. Install dependencies:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
4. Run the app:
   ```bash
   python app.py
   ```
5. Open your browser at `http://127.0.0.1:5000`

## Default accounts

- Admin: `admin` / `admin123`
- User: `user1` / `user123`

## Notes

- The database file `phishing_detector.db` is created automatically.
- Train the model from the admin dashboard before scanning emails.
- The trained model is saved to `model/phishing_model.pkl`.
