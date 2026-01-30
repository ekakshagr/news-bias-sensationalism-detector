import requests
import pandas as pd
import os
import re
from hybrid_labeler import hybrid_label


# ------------------------------------------
# YOUR API KEY (replace this)
# ------------------------------------------
API_KEY = "c3fc88ea41ecc2a6be7317c60ca68328"

# ------------------------------------------
# FUNCTION: Fetch headlines from API
# ------------------------------------------
def fetch_headlines(query="politics", max_results=50):
    url = f"https://gnews.io/api/v4/search?q={query}&max={max_results}&lang=en&token={API_KEY}"

    response = requests.get(url)
    data = response.json()

    headlines = []
    for article in data.get("articles", []):
        title = article.get("title", "")
        if title:
            headlines.append(title)

    return headlines


# ------------------------------------------
# AUTO LABEL FUNCTIONS
# ------------------------------------------
sensational_words = ["shocking", "explosive", "disaster", "panic", "fear", "furious",
                     "outrage", "horror", "slams", "massive", "chaos"]

bias_words = {
    "Political": ["government", "minister", "election", "bjp", "congress", "modi", "trump", "democrat"],
    "Economic": ["market", "economy", "inflation", "recession"],
    "Emotional": ["fear", "panic", "outrage", "furious", "hate"]
}


def detect_sensational(text):
    text = text.lower()
    return 1 if any(w in text for w in sensational_words) else 0


def detect_bias(text):
    text = text.lower()

    for bias_type, words in bias_words.items():
        if any(w in text for w in words):
            return (1, bias_type)

    return (0, "None")


# ------------------------------------------
# MAIN FUNCTION: Update dataset.csv
# ------------------------------------------
def update_dataset():
    # Load existing dataset
    if os.path.exists("dataset.csv"):
        df = pd.read_csv("dataset.csv")
    else:
        print("dataset.csv not found!")
        return

    print("Fetching new headlines from API...")
    new_headlines = fetch_headlines()

    if not new_headlines:
        print("No new headlines found!")
        return

    print(f"Fetched {len(new_headlines)} headlines!")

    rows = []
    start_id = df["id"].max() + 1

    for i, h in enumerate(new_headlines):
        sensational, bias_present, bias_type = hybrid_label(h)


        rows.append({
            "id": start_id + i,
            "headline": h,
            "sensational": sensational,
            "bias_present": bias_present,
            "bias_type": bias_type
        })

    new_df = pd.DataFrame(rows)

    # Remove duplicates based on headline text
    final_df = pd.concat([df, new_df], ignore_index=True)
    final_df = final_df.drop_duplicates(subset=["headline"], keep="first")

    # Save
    final_df.to_csv("dataset.csv", index=False)

    print(f"Dataset updated! Added {len(new_df)} new rows.")


if __name__ == "__main__":
    update_dataset()
