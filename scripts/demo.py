#!/usr/bin/env python
"""
演示检索器功能
"""
import sys

sys.path.append(".")

from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from src.embeddings import Base64OpenCLIPEmbeddings
from src.retrievers import (
    create_multimodal_retriever,
    create_text_retriever,
    create_hybrid_retriever
)
from src.callbacks import LoggingCallbackHandler
from config import CHROMA_PERSIST_DIR, IMAGE_COLLECTION_NAME, TEXT_COLLECTION_NAME, OPENCLIP_MODEL, OPENCLIP_CHECKPOINT
from langchain_chroma import Chroma

def main():
    # 加载已存在的数据库（需要先运行 build_database.py）
    embeddings = Base64OpenCLIPEmbeddings(
        model_name=OPENCLIP_MODEL,
        checkpoint=OPENCLIP_CHECKPOINT
    )
    image_db = Chroma(
        embedding_function=embeddings,
        collection_name=IMAGE_COLLECTION_NAME,
        persist_directory=CHROMA_PERSIST_DIR
    )
    text_db = Chroma(
        embedding_function=DashScopeEmbeddings(),
        collection_name=TEXT_COLLECTION_NAME,
        persist_directory=CHROMA_PERSIST_DIR
    )
    # 需要加载数据库中的实际数据用于回调显示（简化，实际应持久化存储）
    # 此处假设数据库已经构建，回调需要访问原始数据，这里略过，仅做演示检索
    llm = ChatTongyi(model="qwen-plus")

    retrievers = [
        ("Multimodal Retriever", create_multimodal_retriever(image_db)),
        ("Text Embedding Retriever", create_text_retriever(text_db, llm)),
        ("Hybrid Retriever", create_hybrid_retriever(image_db, text_db)),
    ]

    for name, retriever in retrievers:
        print(f"[ {name} ]")
        retriever.invoke(
            "pink top with heart shape logo",
            {"callbacks": [LoggingCallbackHandler(show_metadata=True)]},
        )
        print("\n")
        print("\n")

if __name__ == "__main__":
    main()