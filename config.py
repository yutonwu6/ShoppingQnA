import os
from dotenv import load_dotenv

load_dotenv()

# Dataset
DATASET_NAME = "hahminlew/kream-product-blip-captions"
SAMPLE_SIZE = 200
CACHE_DIR = "./data/11-ShoppingQnA-cache"
AUGMENTED_DATABASE_DIR = "./data/augmented_database/"

# Embeddings
OPENCLIP_MODEL = "ViT-B-32"
OPENCLIP_CHECKPOINT = "metaclip_fullcc"

# Vector DB
CHROMA_PERSIST_DIR = "./data/chroma_db"
IMAGE_COLLECTION_NAME = "products_image"
TEXT_COLLECTION_NAME = "products_text"

# Retrieval
RETRIEVAL_K = 5