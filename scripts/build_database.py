#!/usr/bin/env python
"""
构建向量数据库脚本
"""
import sys
sys.path.append(".")

from src.data_loader import load_product_dataset, preprocess_dataset
from src.data_augmentation import augment_dataset
from src.vector_store import build_image_db, build_text_db
from langchain_community.chat_models.tongyi import ChatTongyi
from config import SAMPLE_SIZE, AUGMENTED_DATABASE_DIR ,CHROMA_PERSIST_DIR
import json
import os

def main():
    print("Loading dataset...")
    raw_data = load_product_dataset(SAMPLE_SIZE)
    processed = preprocess_dataset(raw_data)
    print(f"Processed {len(processed)} items")

    print("Augmenting data with qwen-vl-plus...")
    llm = ChatTongyi(model_name="qwen-vl-plus")
    augmented = augment_dataset(processed, llm)
    database = [{"id": str(idx), **item} for idx, item in enumerate(augmented)]
    os.makedirs(AUGMENTED_DATABASE_DIR, exist_ok=True)
    with open(AUGMENTED_DATABASE_DIR + 'database.json', 'w') as f:
        json.dump([{k: v for k, v in item.items() if k not in ['image', 'resized_image']} for item in database], indent=4, fp=f)

    print("Building image vector database...")
    image_db = build_image_db(database)
    print("Building text vector database...")
    text_db = build_text_db(database)

    print("Done. Databases saved to", CHROMA_PERSIST_DIR)

if __name__ == "__main__":
    main()