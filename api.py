import torch
import joblib
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import DistilBertTokenizerFast
from train_model import MultiTaskBERT

# -----------------------------
# Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Load tokenizer
# -----------------------------
tokenizer = DistilBertTokenizerFast.from_pretrained("saved_tokenizer")

# -----------------------------
# Load label encoder
# -----------------------------
label_encoder = joblib.load("label_encoder.pkl")
num_bias_types = len(label_encoder.classes_)

# -----------------------------
# Load model
# -----------------------------
model = MultiTaskBERT(num_bias_types=num_bias_types)
model.load_state_dict(torch.load("multi_task_bert.pth", map_location=device))
model.to(device)
model.eval()

# -----------------------------
# FastAPI app
# -----------------------------
app = FastAPI(title="News Bias Detection API")

class HeadlineInput(BaseModel):
    headline: str

@app.post("/predict")
def predict(data: HeadlineInput):
    enc = tokenizer(
        data.headline,
        return_tensors="pt",
        truncation=True,
        padding=True
    )
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        sens_logits, bias_logits, bias_type_logits = model(
            enc["input_ids"], enc["attention_mask"]
        )

    sensational = int(torch.argmax(sens_logits))
    bias_present = int(torch.argmax(bias_logits))
    bias_type_idx = int(torch.argmax(bias_type_logits))

    bias_type = (
        label_encoder.inverse_transform([bias_type_idx])[0]
        if bias_present == 1 else "None"
    )

    return {
        "headline": data.headline,
        "sensational": sensational,
        "bias_present": bias_present,
        "bias_type": bias_type
    }
