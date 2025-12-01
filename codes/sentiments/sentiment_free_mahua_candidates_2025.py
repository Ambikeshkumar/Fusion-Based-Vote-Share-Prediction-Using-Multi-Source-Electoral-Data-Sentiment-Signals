# mahua_sentiment_daily_fixed_final_run_merge.py
# Full overnight run (5PM–6AM): Mahua 2025 Sentiment (1–9 Nov) + Auto-merge into master sheet

import os, json, time, random, re
import pandas as pd, numpy as np
from datetime import datetime, timedelta
from transformers import pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from GoogleNews import GoogleNews
from yt_dlp import YoutubeDL
from deep_translator import GoogleTranslator

# ---------- CONFIG ----------
OUT_DIR = r"F:\Ambikesh\My_projects\Mini project 2025\bihar2025_vote_analysis\data\raw\sentiment_raw_2025"
MASTER_FILE = os.path.join(OUT_DIR, "bihar_sentiment_master.xlsx")   # <-- master merge target
os.makedirs(OUT_DIR, exist_ok=True)
COOKIE_PATH = r"F:\Ambikesh\cookies\www.youtube.com_cookies.txt"
PROGRESS_FILE = os.path.join(OUT_DIR, "mahua_sentiment_progress.json")

CANDIDATES = [
    ("JJD", "Tej Pratap Yadav"),
    ("LJP(RV)", "Sanjay Kumar Singh"),
    ("RJD", "Mukesh Kumar Raushan"),
    ("NCP", "Akhilesh Thakur"),
    ("Independent", "Ashma Parveen"),
    ("JSP", "Indrajeet Pradhan"),
    ("BSP", "Rimjhim Devi"),
    ("AIMIM", "Amit Kumar"),
    ("SUCI(C)", "Lalit Kumar Ghosh")
]
WEIGHTS = {"youtube": 0.7, "news": 0.25, "reddit": 0.05}

# ---------- MODELS ----------
print("🔧 Loading sentiment models (CPU mode)...")
analyzer = SentimentIntensityAnalyzer()
try:
    model = pipeline("sentiment-analysis", model="l3cube-pune/hindi-english-sentiment", device=-1)
    print("✅ Model loaded: l3cube-pune/hindi-english-sentiment")
except Exception:
    model = pipeline("sentiment-analysis", model="cardiffnlp/twitter-xlm-roberta-base-sentiment", device=-1)
    print("⚠️ Fallback model loaded: cardiffnlp/twitter-xlm-roberta-base-sentiment")

# ---------- RESUME SYSTEM ----------
if os.path.exists(PROGRESS_FILE):
    try:
        progress = json.load(open(PROGRESS_FILE, encoding="utf-8"))
    except Exception:
        progress = {}
else:
    progress = {}

def mark_done(day_str):
    progress[day_str] = True
    json.dump(progress, open(PROGRESS_FILE, "w", encoding="utf-8"))

# ---------- HELPERS ----------
def translate_if_hindi(text):
    text = text.strip()
    if not text:
        return text
    try:
        if any('\u0900' <= ch <= '\u097F' for ch in text) or re.search(r"\b(hai|nahi|ka|ki|se|bihar|mahua)\b", text.lower()):
            return GoogleTranslator(source='auto', target='en').translate(text)
    except Exception:
        pass
    return text

def get_sentiment(text):
    t = text[:512]
    try:
        r = model(t)[0]
        lbl, s = r["label"].lower(), r["score"]
        if "pos" in lbl: score = s
        elif "neg" in lbl: score = -s
        else: score = 0
    except Exception:
        score = analyzer.polarity_scores(t)["compound"]
    v = analyzer.polarity_scores(t)["compound"]
    return round((score + v) / 2, 3)

def aggregate(scores):
    return np.mean(scores) if len(scores) else 0.0

def clean_titles(titles):
    ignore_words = ["breaking", "live", "update", "news", "report", "bihar news"]
    return [t for t in titles if not any(w in t.lower() for w in ignore_words) and len(t.split()) > 3]

# ---------- FETCHERS ----------
def fetch_youtube_titles(query, limit=20):
    opts = {"quiet": True, "extract_flat": True, "noplaylist": True,
            "ignoreerrors": True, "cookiefile": COOKIE_PATH}
    try:
        with YoutubeDL(opts) as ydl:
            res = ydl.extract_info(f"ytsearch{limit}:{query}", download=False)
        titles = [v.get("title", "") for v in res.get("entries", []) if v.get("title")]
        return clean_titles(titles)
    except Exception:
        return []

def fetch_news_titles(query):
    try:
        gn = GoogleNews(lang="en")
        gn.search(query)
        res = gn.result()
        titles = [(r.get("title", "") + " " + r.get("desc", "")).strip() for r in res]
        return clean_titles(titles)
    except Exception:
        return []

# ---------- MAIN DAILY FUNCTION ----------
def daily_sentiment(date_obj):
    date_str = date_obj.strftime("%Y-%m-%d")
    if date_str in progress:
        print("⏩ Skipping already processed:", date_str)
        return []
    rows = []
    print("\n📅 Analyzing " + date_str + " ...")

    random.shuffle(CANDIDATES)
    for party, cand in CANDIDATES:
        query = "{} {} Mahua Bihar election {}".format(cand, party, date_str)
        yt_titles = fetch_youtube_titles(query)
        nw_titles = fetch_news_titles(query)

        yt_scores, nw_scores = [], []
        for t in yt_titles:
            translated = translate_if_hindi(t)
            yt_scores.append(get_sentiment(translated))
        for t in nw_titles:
            translated = translate_if_hindi(t)
            nw_scores.append(get_sentiment(translated))

        yt_mean = aggregate(yt_scores)
        nw_mean = aggregate(nw_scores)
        rd_mean = 0.0

        final = yt_mean * WEIGHTS["youtube"] + nw_mean * WEIGHTS["news"] + rd_mean * WEIGHTS["reddit"]

        rows.append({
            "Date": date_str,
            "Constituency": "Mahua",
            "Candidate": cand,
            "Party": party,
            "YouTube_Sentiment": round(yt_mean, 3),
            "News_Sentiment": round(nw_mean, 3),
            "Reddit_Sentiment": round(rd_mean, 3),
            "Final_Sentiment_Score": round(final, 3),
            "YouTube_Count": len(yt_scores),
            "News_Count": len(nw_scores)
        })

        print("{} | {}: {:.3f}  (YT:{}  News:{})".format(date_str, cand, final, len(yt_scores), len(nw_scores)))
        time.sleep(random.uniform(25, 45))

    mark_done(date_str)
    print("✅ Finished {}, resting 60s...\n".format(date_str))
    time.sleep(random.uniform(60, 90))
    return rows

# ---------- RUN ----------
start = datetime(2025, 11, 1)
end = datetime(2025, 11, 9)
all_rows = []
d = start
while d <= end:
    all_rows.extend(daily_sentiment(d))
    d += timedelta(days=1)

# ---------- SAVE DAILY FILE ----------
df = pd.DataFrame(all_rows)
final_path = os.path.join(OUT_DIR, "mahua_sentiment_daily_1nov_9nov_final.xlsx")
df.to_excel(final_path, index=False)
print("\n✅ Saved Excel → {}".format(final_path))

# ---------- AUTO-MERGE INTO MASTER ----------
try:
    if os.path.exists(MASTER_FILE):
        print("🔄 Merging into master sentiment sheet...")
        master_df = pd.read_excel(MASTER_FILE)
        combined = pd.concat([master_df, df], ignore_index=True)
        combined.drop_duplicates(subset=["Date","Constituency","Candidate"], keep="last", inplace=True)
        combined.to_excel(MASTER_FILE, index=False)
        print("✅ Master file updated → {}".format(MASTER_FILE))
    else:
        df.to_excel(MASTER_FILE, index=False)
        print("🆕 Master file created → {}".format(MASTER_FILE))
except Exception as e:
    print("⚠️ Merge skipped due to error:", e)

print("Top 5 sample rows:")
print(df.head())
print("\n🌙 Overnight run completed successfully.")
