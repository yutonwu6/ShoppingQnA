import os
from datasets import load_dataset
from config import DATASET_NAME, SAMPLE_SIZE, CACHE_DIR

def load_product_dataset(sample_size: int = SAMPLE_SIZE) -> list:
    """加载数据集并随机采样"""
    os.makedirs(CACHE_DIR, exist_ok=True)
    dataset = load_dataset(
        DATASET_NAME,
        cache_dir=CACHE_DIR
    )
    sampled = dataset["train"].shuffle(seed=42).select(range(sample_size))
    return list(sampled)

def resize_image(image, scale_factor: float = 0.5):
    """缩放图像分辨率"""
    from PIL import Image
    original_width, original_height = image.size
    new_width = int(original_width * scale_factor)
    new_height = int(original_height * scale_factor)
    return image.resize((new_width, new_height), Image.Resampling.LANCZOS)

def preprocess_dataset(raw_data: list, scale_factor: float = 0.5) -> list:
    """预处理：缩放图像并解析文本字段"""
    processed = []
    for item in raw_data:
        resized = resize_image(item["image"], scale_factor)
        parts = item["text"].split(",")
        processed.append({
            "image": item["image"],
            "resized_image": resized,
            "type": parts[0].strip(),
            "name": parts[1].strip() if len(parts) > 1 else "",
            "summary": parts[2].strip() if len(parts) > 2 else ""
        })
    return processed