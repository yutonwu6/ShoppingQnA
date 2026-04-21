#!/usr/bin/env python
"""
演示检索器功能
"""
import sys

sys.path.append(".")

from langchain_core.chat_history import BaseChatMessageHistory
from typing import List

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import MessagesPlaceholder, ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage
from langchain_core.runnables import ConfigurableField, ConfigurableFieldSpec, RunnableWithMessageHistory, \
    RunnableBranch, RunnablePassthrough, RunnableLambda, RunnableParallel

from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from src.embeddings import Base64OpenCLIPEmbeddings
from src.retrievers import (
    create_multimodal_retriever,
    create_text_retriever,
    create_hybrid_retriever
)
from src.utils import encode_image_base64_from_file
from src.callbacks import LoggingCallbackHandler
from config import CHROMA_PERSIST_DIR, IMAGE_COLLECTION_NAME, TEXT_COLLECTION_NAME, OPENCLIP_MODEL, OPENCLIP_CHECKPOINT
from langchain_chroma import Chroma
# from langchain_core.globals import set_debug
# set_debug(True)

def create_chatbot():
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
    llm_multimodal = ChatTongyi(model="qwen-vl-plus")

    multimodal_retriever, text_embedding_retriever, hybrid_retriever = create_multimodal_retriever(image_db), create_text_retriever(text_db, llm_multimodal), create_hybrid_retriever(image_db, text_db)

    retriever = multimodal_retriever.configurable_alternatives(
        ConfigurableField(id="retriever"),
        default_key="multimodal",
        text=text_embedding_retriever,
        hybrid=hybrid_retriever,
    )

    class InMemoryHistory(BaseChatMessageHistory, BaseModel):
        """In memory implementation of chat message history."""

        messages: List[BaseMessage] = Field(default_factory=list)

        def add_messages(self, messages: List[BaseMessage]) -> None:
            """Add a list of messages to the store"""
            self.messages.extend(messages)

        def clear(self) -> None:
            self.messages = []

    store = {}

    def get_session_history(user_id: str, conversation_id: str) -> BaseChatMessageHistory:
        if (user_id, conversation_id) not in store:
            store[(user_id, conversation_id)] = InMemoryHistory()
        return store[(user_id, conversation_id)]

    one_shot_prompt = [
        (
            "system",
            "Human would like to find fashion products, and you recommend fashion products that users want through conversations and question using only information from the search results.\n"
            "If the search results do not contain information that can answer the question, please state that you could not find an exact answer to the question.\n"
            "\n"
            "Here are the instructions:\n"
            "1. Analyze the user's query to understand the context and required information.\n"
            "2. Generate a detailed and accurate response based on the provided sources.\n"
            "3. For each sentence in the response, explain why you recommend the product. Use the format\n"
            "[id]:productDisplayName\n"
            "4. Ensure the response is coherent and logically structured.\n"
            "\n"
            "Here is the search result:\n"
            "{context}"
            "\n"
            "DO NOT FORGET [id]:productDisplayName FORMAT ON RECOMMENDATION\n"
            "DO NOT FORGET [id]:productDisplayName FORMAT ON RESPONSE\n",
        ),
        ("user", "Can you recommend some jackets suitable for outdoor activities?"),
        (
            "assistant",
            "Here are three jackets based on the search results that are suitable for outdoor activities:\n"
            "\n"
            "[89]: Arc'teryx Kadin Hoody Black\n"
            "- This sleek black hooded jacket is crafted from weather-resistant material, ensuring you stay dry and comfortable during outdoor adventures.\n"
            "- Its subtle logo adds a touch of premium branding without being overly noticeable.\n"
            "- The weather-resistant material makes it ideal for outdoor activities in unpredictable weather.\n"
            "- The minimalist design ensures it pairs well with various outfits, making it versatile for different settings.\n"
            "\n"
            "[26]: Patagonia Torrentshell Jacket\n"
            "- This lightweight and waterproof jacket is perfect for hiking and outdoor exploration in rainy conditions.\n"
            "- Made from recycled materials, it is an eco-friendly choice that doesn't compromise on durability or performance.\n"
            "- Its lightweight design makes it easy to pack for hikes or trips.\n"
            "- The waterproof feature ensures you stay dry even in heavy rain, and the use of recycled materials supports sustainability.\n"
            "\n"
            "if you have any further questions or need more specific recommendations, feel free to ask! I'm here to help you find the perfect jacket for your needs.",
        ),
    ]

    main_prompt = [
        MessagesPlaceholder(variable_name="history"),
        ("user", "{question}"),
    ]

    prompt = ChatPromptTemplate(
        [
            *one_shot_prompt,
            *main_prompt,
            (
                "human",
                [{"image": "data:image/jpeg;base64,{image}"}],
            ),
        ]
    ).configurable_alternatives(
        ConfigurableField(id="prompt"),
        default_key="question_and_image",
        question=ChatPromptTemplate(
            [
                *one_shot_prompt,
                *main_prompt,
            ]
        ),
    )

    generation_chain = prompt | llm_multimodal

    generate_with_history = RunnableWithMessageHistory(
        generation_chain,
        get_session_history=get_session_history,
        input_messages_key="question",
        history_messages_key="history",
        history_factory_config=[
            ConfigurableFieldSpec(
                id="user_id",
                annotation=str,
                name="User ID",
                description="Unique identifier for the user.",
                default="",
                is_shared=True,
            ),
            ConfigurableFieldSpec(
                id="conversation_id",
                annotation=str,
                name="Conversation ID",
                description="Unique identifier for the conversation.",
                default="",
                is_shared=True,
            ),
        ],
    )

    chatbot = (
            RunnableBranch(
                # if the input is a string
                (
                    lambda x: isinstance(x, str),
                    {
                        "question": RunnablePassthrough(),
                        "context": retriever,
                    },
                ),
                # if the input is a dictionary
                {
                    "question": RunnableLambda(lambda x: x["question"]),
                    "image": RunnableLambda(lambda x: x["image"]),
                    "context": RunnableParallel(
                        {
                            "from_question": (lambda x: x["question"]) | retriever,
                            "from_image": (lambda x: x["image"]) | retriever,
                        }
                    ) | RunnableLambda(lambda x: [*x["from_question"], *x["from_image"]]),
                },
            )
            | generate_with_history
            | StrOutputParser().with_config({"tags": ["chatbot"]})
    )

    return chatbot


if __name__ == "__main__":
    chatbot = create_chatbot()

    response = chatbot.invoke(
        "Can you recommend a black jacket that is good for city walks?",
        # invocation of RunnableBindingBase can send a configs
        config={
            "configurable": {
                # For session history use user_id and conversation_id
                "user_id": "123",
                "conversation_id": "1",
                # Choose what retriever you want to use : "multimodal", "text", "hybrid"
                "retriever": "text",
                # Choose what prompt you want to use : "question", "question_and_image"
                "prompt": "question",
            },
            "callbacks": [LoggingCallbackHandler()],
        },
    )
    #
    # response = chatbot.invoke(
    #     "what did you recommend?",
    #     config={
    #         "configurable": {
    #             "user_id": "123",
    #             "conversation_id": "1",
    #             "retriever": "text",
    #             "prompt": "question",
    #         },
    #         "callbacks": [LoggingCallbackHandler()],
    #     },
    # )

    # response = chatbot.invoke(
    #     # if you want to use image, you can send image and question
    #     {
    #         "image": encode_image_base64_from_file("../assets/11-shopping-qna-04.jpg"),
    #         "question": "Can you recommend a few products similar to the jacket in this photo?",
    #     },
    #     config={
    #         "configurable": {
    #             "user_id": "123",
    #             "conversation_id": "1",
    #             "retriever": "hybrid",
    #         },
    #         "callbacks": [LoggingCallbackHandler()],
    #     },
    # )