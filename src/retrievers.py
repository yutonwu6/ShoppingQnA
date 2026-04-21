from langchain_core.runnables import RunnableLambda, RunnableBranch
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from src.utils import is_base64
from src.callbacks import fetch_product
from config import RETRIEVAL_K

def describe_image_prompt(base64_image: str) -> HumanMessage:
    return HumanMessage(content=[
        {"text": "Describe fashion items such as clothing and accessories"},
        {"image": f"data:image/jpeg;base64,{base64_image}"}
    ])

def create_multimodal_retriever(image_db, k: int = RETRIEVAL_K):
    multimodal_retriever = (
            image_db.as_retriever(
                search_kwargs={"k": k},
                tags=["multimodal"],
            )
            | fetch_product
    )
    return multimodal_retriever

def create_text_retriever(text_db, llm: ChatTongyi, k: int = RETRIEVAL_K):
    text_embedding_retriever = (
            RunnableBranch(
                (
                    lambda x: is_base64(x),
                    RunnableLambda(lambda x: [describe_image_prompt(x)])
                    | llm
                    | StrOutputParser(),
                ),
                lambda x: x,
            )
            | text_db.as_retriever(
        search_kwargs={"k": k},
        tags=["text"],
    )
            | fetch_product
    )
    return text_embedding_retriever

def create_hybrid_retriever(image_db, text_db, k: int = RETRIEVAL_K):
    hybrid_retriever = RunnableBranch(
        (
            lambda x: is_base64(x),
            image_db.as_retriever(
                search_kwargs={"k": k},
                tags=["hybrid"],
            )
            | fetch_product,
        ),
        text_db.as_retriever(
            search_kwargs={"k": k},
            tags=["hybrid"],
        )
        | fetch_product,
    )
    return hybrid_retriever