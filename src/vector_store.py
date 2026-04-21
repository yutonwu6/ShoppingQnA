from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_community.embeddings import DashScopeEmbeddings
from src.embeddings import Base64OpenCLIPEmbeddings
from config import (
    OPENCLIP_MODEL, OPENCLIP_CHECKPOINT,
    CHROMA_PERSIST_DIR, IMAGE_COLLECTION_NAME, TEXT_COLLECTION_NAME
)

def build_image_db(database: list) -> Chroma:
    """构建图像向量数据库"""
    embeddings = Base64OpenCLIPEmbeddings(
        model_name=OPENCLIP_MODEL,
        checkpoint=OPENCLIP_CHECKPOINT
    )
    documents = [
        Document(page_content=item["base64_image"], metadata={"id": item["id"]})
        for item in database
    ]
    return Chroma.from_documents(
        embedding=embeddings,
        collection_name=IMAGE_COLLECTION_NAME,
        documents=documents,
        persist_directory=CHROMA_PERSIST_DIR
    )

def build_text_db(database: list) -> Chroma:
    """构建文本向量数据库（包含description, image_summary, summary）"""
    embeddings = DashScopeEmbeddings()
    documents = []
    for item in database:
        for field in ["description", "image_summary", "summary"]:
            documents.append(
                Document(page_content=item[field], metadata={"id": item["id"]})
            )
    return Chroma.from_documents(
        embedding=embeddings,
        collection_name=TEXT_COLLECTION_NAME,
        documents=documents,
        persist_directory=CHROMA_PERSIST_DIR
    )