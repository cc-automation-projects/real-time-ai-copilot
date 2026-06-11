import os
import csv
import logging
from datetime import datetime
from sentence_transformers import (
    SentenceTransformer,
    InputExample,
    losses,
    evaluation,
    LoggingHandler
)
from torch.utils.data import DataLoader

logging.basicConfig(format="%(asctime)s - %(message)s", level=logging.INFO, handlers=[LoggingHandler()])

def load_dataset(csv_path: str):
    examples = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        next(f)
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 3:
                query, doc, label = row[0], row[1], int(row[2])
                examples.append(InputExample(texts=[query, doc], label=float(label)))
    return examples

def main():
    dataset_path = "reranker_train_data.csv"
    if not os.path.exists(dataset_path):
        logging.error("Dataset not found. Run export_reranker_dataset.py first.")
        return

    logging.info("Loading base model...")
    model_name = "cross-encoder/multilingual-MiniLM-L12-v2"
    model = SentenceTransformer(model_name)

    logging.info("Preparing data...")
    examples = load_dataset(dataset_path)

    split_idx = int(len(examples) * 0.8)
    train_examples = examples[:split_idx]
    eval_examples = examples[split_idx:]

    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)

    train_loss = losses.CosineSimilarityLoss(model)

    evaluator = evaluation.EmbeddingSimilarityEvaluator.from_input_examples(eval_examples, name="eval")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"models/reranker_finetuned_v{timestamp}"

    logging.info(f"Starting training. Output will be saved to {output_dir}")

    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        evaluator=evaluator,
        epochs=3,
        warmup_steps=100,
        output_path=output_dir,
        save_best_model=True,
        show_progress_bar=True
    )

    logging.info(f"Training completed. Model saved to {output_dir}")

if __name__ == "__main__":
    main()
