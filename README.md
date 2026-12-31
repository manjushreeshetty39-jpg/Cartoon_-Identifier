# Cartoon_-Identifier

A small Flask web application that identifies cartoons and animated shows from uploaded images using Pillow and Google Gemini (`gemini-3.5-flash-lite`).

## Features
- Upload JPG, JPEG, PNG, or WEBP images (up to 12 MB) with instant preview.
- Validates, auto-orients, resizes (max 1024 px), and strips hidden metadata in memory with Pillow.
- Returns structured JSON identification results (show, characters, style, appearance, clothing, colours, background, story description, confidence, and alternative matches).
- Does not permanently store uploaded photos.

## Setup & Run (Windows / VS Code)

1. Create a `.env` file in the project root with your Gemini API key:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```
2. Install dependencies and run the app:
   ```bash
   py -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   .venv\Scripts\python app.py
   ```
3. Open `http://127.0.0.1:5000` in your browser.
