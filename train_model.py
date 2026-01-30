import torch
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizerFast, DistilBertModel
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import joblib
from preprocess import load_and_preprocess

# ============================================================
# MODEL CLASS (Safe to import — does NOT train automatically)
# ============================================================
class MultiTaskBERT(nn.Module):
    def __init__(self, num_bias_types):
        super(MultiTaskBERT, self).__init__()
        self.bert = DistilBertModel.from_pretrained('distilbert-base-uncased')
        self.dropout = nn.Dropout(0.3)

        self.sensational_head = nn.Linear(768, 2)   # binary
        self.bias_present_head = nn.Linear(768, 2)  # binary
        self.bias_type_head = nn.Linear(768, num_bias_types)  # multi-class

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]   # CLS token
        pooled = self.dropout(pooled)

        return (
            self.sensational_head(pooled),
            self.bias_present_head(pooled),
            self.bias_type_head(pooled)
        )


# ============================================================
# TRAINING LOGIC (Runs ONLY when executed directly)
# ============================================================
if __name__ == "__main__":
    print("📌 Loading & preprocessing dataset...")
    
    df, label_encoder = load_and_preprocess("dataset.csv")

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        df['headline'].tolist(),
        df[['sensational', 'bias_present', 'bias_type_encoded']].values,
        test_size=0.2,
        random_state=42
    )

    tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')

    # --------------------------------------------
    # Dataset Class
    # --------------------------------------------
    class HeadlineDataset(Dataset):
        def __init__(self, texts, labels):
            self.texts = texts
            self.labels = labels
        
        def __len__(self):
            return len(self.labels)
        
        def __getitem__(self, idx):
            enc = tokenizer(
                self.texts[idx],
                truncation=True,
                padding="max_length",
                max_length=64,
                return_tensors="pt"
            )
            return {
                "input_ids": enc["input_ids"].squeeze(),
                "attention_mask": enc["attention_mask"].squeeze(),
                "labels": torch.tensor(self.labels[idx], dtype=torch.long)
            }

    train_dataset = HeadlineDataset(train_texts, train_labels)
    val_dataset = HeadlineDataset(val_texts, val_labels)

    # --------------------------------------------
    # Initialize Model
    # --------------------------------------------
    num_bias_types = len(label_encoder.classes_)
    model = MultiTaskBERT(num_bias_types=num_bias_types)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"📌 Using device: {device}")
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    epochs = 3
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

    # --------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------
    print("\n🚀 Starting Training...\n")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for batch in train_loader:
            optimizer.zero_grad()

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            sens_logits, bias_present_logits, bias_type_logits = model(input_ids, attention_mask)

            loss1 = F.cross_entropy(sens_logits, labels[:, 0])
            loss2 = F.cross_entropy(bias_present_logits, labels[:, 1])
            loss3 = F.cross_entropy(bias_type_logits, labels[:, 2])

            loss = loss1 + loss2 + loss3
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs} → Loss: {total_loss:.4f}")

    print("\n🎉 Training completed!")

    # ============================================================
    # MODEL EVALUATION
    # ============================================================
    print("\n📊 Evaluating model on validation set...\n")

    model.eval()

    all_sens_preds = []
    all_sens_true = []

    all_bias_present_preds = []
    all_bias_present_true = []

    #all_bias_type_preds = []
    #all_bias_type_true = []

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            sens_logits, bias_present_logits, bias_type_logits = model(input_ids, attention_mask)

            # Predictions
            sens_pred = torch.argmax(sens_logits, dim=1)
            bias_present_pred = torch.argmax(bias_present_logits, dim=1)
            #bias_type_pred = torch.argmax(bias_type_logits, dim=1)

            # True labels
            all_sens_true.extend(labels[:, 0].cpu().numpy())
            all_bias_present_true.extend(labels[:, 1].cpu().numpy())
            #all_bias_type_true.extend(labels[:, 2].cpu().numpy())

            all_sens_preds.extend(sens_pred.cpu().numpy())
            all_bias_present_preds.extend(bias_present_pred.cpu().numpy())
            #all_bias_type_preds.extend(bias_type_pred.cpu().numpy())

    # --------------------------------------------
    # 1. Sensational Results
    # --------------------------------------------
    print("=== 🟨 Sensational Classification ===")
    sens_acc = accuracy_score(all_sens_true, all_sens_preds)
    sens_prec, sens_rec, sens_f1, _ = precision_recall_fscore_support(
        all_sens_true, all_sens_preds, average="binary"
    )

    print("Accuracy:", sens_acc)
    print("Precision:", sens_prec)
    print("Recall:", sens_rec)
    print("F1 Score:", sens_f1)
    print("Confusion Matrix:\n", confusion_matrix(all_sens_true, all_sens_preds))

    # --------------------------------------------
    # 2. Bias Present Results
    # --------------------------------------------
    print("\n=== 🟦 Bias Present Classification ===")
    bias_acc = accuracy_score(all_bias_present_true, all_bias_present_preds)
    bias_prec, bias_rec, bias_f1, _ = precision_recall_fscore_support(
        all_bias_present_true, all_bias_present_preds, average="binary"
    )

    print("Accuracy:", bias_acc)
    print("Precision:", bias_prec)
    print("Recall:", bias_rec)
    print("F1 Score:", bias_f1)
    print("Confusion Matrix:\n", confusion_matrix(all_bias_present_true, all_bias_present_preds))

    # --------------------------------------------
    # 3. Bias Type Multi-Class Results
    # --------------------------------------------
    #print("\n=== 🟥 Bias Type Classification ===")
    #bias_type_acc = accuracy_score(all_bias_type_true, all_bias_type_preds)
    #bias_type_prec, bias_type_rec, bias_type_f1, _ = precision_recall_fscore_support(
     #   all_bias_type_true, all_bias_type_preds, average="weighted"
    #)

    #print("Accuracy:", bias_type_acc)
    #print("Precision:", bias_type_prec)
    #print("Recall:", bias_type_rec)
    #print("F1 Score:", bias_type_f1)
    #print("Confusion Matrix:\n", confusion_matrix(all_bias_type_true, all_bias_type_preds))

    # ============================================================
    # SAVE MODEL
    # ============================================================
    torch.save(model.state_dict(), "multi_task_bert.pth")
    joblib.dump(label_encoder, "label_encoder.pkl")
    tokenizer.save_pretrained("./saved_tokenizer")

    print("\n💾 Model + Tokenizer + Label Encoder saved successfully!")
