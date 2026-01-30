import torch
import joblib
from transformers import DistilBertTokenizerFast
from train_model import MultiTaskBERT  # import your model class

# ------------------------------------------------
# DEVICE SETUP
# ------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------------------------
# LOAD TOKENIZER
# ------------------------------------------------
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

# ------------------------------------------------
# LOAD LABEL ENCODER  (IMPORTANT!)
# ------------------------------------------------
label_encoder = joblib.load("label_encoder.pkl")

# ------------------------------------------------
# LOAD BERT MODEL (with correct number of bias types)
# ------------------------------------------------
model = MultiTaskBERT(num_bias_types=len(label_encoder.classes_))
model.load_state_dict(torch.load("multi_task_bert.pth", map_location=device))
model.to(device)
model.eval()

# ------------------------------------------------
# RULE-BASED KEYWORDS (expanded)
# ------------------------------------------------
sensational_keywords = [
    "shocking", "explosive", "disaster", "panic", "fear", "furious", "outrage", 
    "horror", "slams", "massive", "chaos", "crisis", "deadly", "catastrophic",
    "devastating", "apocalyptic", "killer", "meltdown"
]

political_words = [
    "government", "minister", "president", "modi", "bjp", "congress", "senate",
    "parliament", "election", "campaign", "policy", "political", "poll", "mp", "mla"
]

economic_words = [
    "market", "inflation", "recession", "economy", "gdp", "stock", "crash",
    "financial", "bank", "investor", "unemployment"
]

emotional_words = [
    "fear", "panic", "anger", "furious", "outrage", "terrifying", "horrific"
]

# ------------------------------------------------
# RULE ENGINE
# ------------------------------------------------
def rule_detect_sensational(text):
    return any(w in text.lower() for w in sensational_keywords)

def rule_detect_bias_type(text):
    t = text.lower()

    if any(w in t for w in political_words):
        return "Political"
    if any(w in t for w in economic_words):
        return "Economic"
    if any(w in t for w in emotional_words):
        return "Emotional"

    return "None"

# ------------------------------------------------
# BERT PREDICTION ENGINE
# ------------------------------------------------
def bert_predict(text):
    enc = tokenizer(text, return_tensors='pt', truncation=True, padding=True)
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        sens, bias_pres, bias_type = model(enc["input_ids"], enc["attention_mask"])

    sens = torch.argmax(sens, dim=1).item()
    bias_present = torch.argmax(bias_pres, dim=1).item()
    bias_type_idx = torch.argmax(bias_type, dim=1).item()

    bias_type_label = label_encoder.inverse_transform([bias_type_idx])[0]

    return sens, bias_present, bias_type_label

# ------------------------------------------------
# HYBRID PREDICTION
# ------------------------------------------------
def hybrid_label(text):
    # RULE OUTPUT
    rule_sens = rule_detect_sensational(text)
    rule_bias_type = rule_detect_bias_type(text)
    rule_bias_present = 1 if rule_bias_type != "None" else 0

    # BERT OUTPUT
    bert_sens, bert_bias_present, bert_bias_type = bert_predict(text)

    # HYBRID FINAL DECISION
    final_sens = 1 if (rule_sens or bert_sens == 1) else 0
    final_bias_present = 1 if (rule_bias_present or bert_bias_present == 1) else 0

    if rule_bias_type != "None" and bert_bias_type == "None":
        final_bias_type = rule_bias_type
    elif bert_bias_type != "None":
        final_bias_type = bert_bias_type
    else:
        final_bias_type = "None"

    return final_sens, final_bias_present, final_bias_type

# ------------------------------------------------
# TEST
# ------------------------------------------------
if __name__ == "__main__":
    print(hybrid_label("Government slams opposition over new policy crisis"))
