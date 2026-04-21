import torch
from langchain_experimental.open_clip import OpenCLIPEmbeddings
from pydantic import PrivateAttr
from src.utils import is_base64, base64_to_pil

class Base64OpenCLIPEmbeddings(OpenCLIPEmbeddings):
    """支持文本和base64图像嵌入的OpenCLIP封装"""
    _device: torch.device = PrivateAttr(None)

    def __init__(self, model_name: str, checkpoint: str, device=None):
        super().__init__(model_name=model_name, checkpoint=checkpoint)
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(device)
        self.model.eval()
        self._device = device

    def embed_documents(self, query_or_image_list: list[str]) -> list[list[float]]:
        return [
            self.embed_base64_image(img) if is_base64(img) else self.embed_text(img)
            for img in query_or_image_list
        ]

    def embed_text(self, text: str) -> list[float]:
        tokenized = self.tokenizer(text).to(self._device)
        embeddings = self.model.encode_text(tokenized)
        norm = embeddings.norm(p=2, dim=1, keepdim=True)
        normalized = embeddings.div(norm)
        return normalized.squeeze(0).tolist()

    def embed_base64_image(self, base64_str: str) -> list[float]:
        pil_img = base64_to_pil(base64_str)
        preprocessed = self.preprocess(pil_img).unsqueeze(0).to(self._device)
        embeddings = self.model.encode_image(preprocessed)
        norm = embeddings.norm(p=2, dim=1, keepdim=True)
        normalized = embeddings.div(norm)
        return normalized.squeeze(0).tolist()