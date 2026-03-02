import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app")))

import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

tokenizer = DistilBertTokenizerFast.from_pretrained(
    "distilbert-base-uncased"
)

model = DistilBertForSequenceClassification.from_pretrained(
    "model"
)

model.eval()

def predict(text: str) -> str:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = model(**inputs)

    # DIRECT MODEL DECISION
    pred = torch.argmax(outputs.logits, dim=1).item()

    return "Real News" if pred == 0 else "Fake News"



if __name__ == "__main__":
    print(predict("The government announced a new education policy today"))
