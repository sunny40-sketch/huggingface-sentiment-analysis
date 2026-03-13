import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report
from torch.optim import AdamW

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

dataset = load_dataset("imdb")
print(dataset)

model_name = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)
model.to(device)

small_train_dataset = dataset['train'].shuffle(seed=42).select(range(2000))
small_test_dataset = dataset['test'].shuffle(seed=42).select(range(500))

print(f"Train dataset size: {len(small_train_dataset)}")
print(f"Test dataset size: {len(small_test_dataset)}")

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        padding = 'max_length',
        truncation = True,
        max_length = 128
    )

tokenized_train = small_train_dataset.map(tokenize_function, batched=True)
tokenized_test = small_test_dataset.map(tokenize_function, batched=True)
print(tokenized_train)

tokenized_train.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])
tokenized_test.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])

train_loader = torch.utils.data.DataLoader(
    tokenized_train,
    batch_size =16,
    shuffle = True
)
test_loader = torch.utils.data.DataLoader(
    tokenized_test,
    batch_size =16,
    shuffle = False
)
print(f"Train batches: {len(train_loader)}")
print(f"Test batches: {len(test_loader)}")

optimizer = AdamW(model.parameters(), lr=2e-5)

num_epoch = 3

for epoch in range(num_epoch):
    model.train()
    total_loss = 0 # Initialize total_loss for each epoch
    for batch in train_loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)

        optimizer.zero_grad()
        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)

        loss = outputs.loss
        total_loss += loss.item()

        loss.backward() # Corrected: should be loss.backward()
        optimizer.step()
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{num_epoch}] Loss: {avg_loss:.4f}") # Corrected: num_epochs to num_epoch


model.eval()
all_preds = []
all_labels = []
with torch.no_grad():
    for batch in test_loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device) # Corrected typo: lables -> labels
        outputs = model(input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
    accuracy = accuracy_score(all_labels, all_preds)
    print(f"Test Accuracy: {accuracy:.4f}")
    print(classification_report(all_labels, all_preds))