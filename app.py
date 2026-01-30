import streamlit as st
import torch
import joblib
from transformers import DistilBertTokenizerFast
from train_model import MultiTaskBERT
from preprocess import clean_text

# --------------------------------------------------
# Streamlit setup
# --------------------------------------------------
st.set_page_config(page_title="News Bias Detector", layout="centered")
st.title("📰 News Bias & Sensationalism Detector")
st.write("Analyze a news headline using a trained DistilBERT model.")

# --------------------------------------------------
# Force CPU
# --------------------------------------------------
device = torch.device("cpu")
torch.set_grad_enabled(False)

# --------------------------------------------------
# ✅ LOAD TOKENIZER FROM BASE MODEL ONLY
# --------------------------------------------------
tokenizer = DistilBertTokenizerFast.from_pretrained(
    "distilbert-base-uncased"
)

# --------------------------------------------------
# Load label encoder
# --------------------------------------------------
label_encoder = joblib.load("label_encoder.pkl")
num_bias_types = len(label_encoder.classes_)

# --------------------------------------------------
# Load trained model
# --------------------------------------------------
model = MultiTaskBERT(num_bias_types=num_bias_types)

state_dict = torch.load(
    "multi_task_bert.pth",
    map_location="cpu"
)
model.load_state_dict(state_dict)

model.to(device)
model.eval()

# --------------------------------------------------
# UI Input
# --------------------------------------------------
headline = st.text_area("Enter News Headline", height=100)

# --------------------------------------------------
# Prediction
# --------------------------------------------------
if st.button("Analyze"):
    if headline.strip() == "":
        st.warning("Please enter a headline.")
    else:
        cleaned = clean_text(headline)

        enc = tokenizer(
            cleaned,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=64
        )

        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        with torch.no_grad():
            sens_logits, bias_present_logits, bias_type_logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

        sensational = sens_logits.argmax(dim=1).item()
        bias_present = bias_present_logits.argmax(dim=1).item()
        bias_type_idx = bias_type_logits.argmax(dim=1).item()

        bias_type = (
            label_encoder.inverse_transform([bias_type_idx])[0]
            if bias_present == 1 else "None"
        )

        # --------------------------------------------------
        # Results
        # --------------------------------------------------
        st.subheader("🔍 Analysis Result")

        if sensational:
            st.error("🚨 Sensational Headline")
        else:
            st.success("✅ Not Sensational")

        if bias_present:
            st.warning(f"⚠️ Bias Detected: **{bias_type}**")
        else:
            st.success("✅ No Bias Detected")
