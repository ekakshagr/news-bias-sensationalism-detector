import torch
import joblib
from transformers import DistilBertTokenizerFast
from train_model import MultiTaskBERT

# -----------------------------
# Load device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Load tokenizer
# -----------------------------
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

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

bias_type_names = label_encoder.inverse_transform(range(num_bias_types))

# -----------------------------
# Predict Function
# -----------------------------
def predict_headline(text):
    enc = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        sens_logits, bias_present_logits, bias_type_logits = model(
            enc["input_ids"], enc["attention_mask"]
        )

    sensational = torch.argmax(sens_logits).item()
    bias_present = torch.argmax(bias_present_logits).item()
    bias_type_idx = torch.argmax(bias_type_logits).item()

    bias_type = label_encoder.inverse_transform([bias_type_idx])[0]

    if bias_present == 0:
        bias_type = "None"

    return {
        "headline": text,
        "sensational": sensational,
        "bias_present": bias_present,
        "bias_type": bias_type
    }

# -----------------------------
# CLI
# -----------------------------
if __name__ == "__main__":
    while True:
        text = input("Enter headline (or 'exit'): ")
        if text.lower() == "exit":
            break

        print(predict_headline(text))
