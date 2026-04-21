from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
import pandas as pd
from IPython.display import HTML, display
from pydantic import BaseModel, Field
from typing import Any
from pprint import pprint
from PIL import Image
import json
from src.utils import numbers_from_brackets, is_base64, base64_to_pil
from config import AUGMENTED_DATABASE_DIR

with open(AUGMENTED_DATABASE_DIR + 'database.json', 'r', encoding='utf-8') as f:
    database = json.load(f)

class ItemWrapper(BaseModel):
    description: str
    image: Any = Field(default=None)
    image_summary: str
    name: str
    resized_image: Any = Field(default=None)
    summary: str
    tags: list[str]
    type: str
    base64_image: str
    base64_image_url: str
    id: str

    class Config:
        arbitrary_types_allowed = True  # Any type allowed

    def __str__(self):
        # When fetched data serialized to string, it will be used for display
        # Such as prompt template
        return (
            f"id: {self.id}\n"
            f"name: {self.name}\n"
            f"description: {self.description}\n"
            f"summary: {self.summary}\n"
            f"image_summary: {self.image_summary}\n"
            f"type: {self.type}\n"
            f"tags: {', '.join(self.tags)}\n"
        )

    def __repr__(self):
        return self.__str__()


def fetch_product(documents_or_ids: list[Document]) -> list[ItemWrapper]:
    if len(documents_or_ids) == 0:
        return []
    if isinstance(documents_or_ids[0], Document):
        documents = documents_or_ids
        return [ItemWrapper(**database[int(item.metadata["id"])]) for item in documents]
    else:
        product_ids = documents_or_ids
        return [ItemWrapper(**database[item]) for item in product_ids]


class LoggingCallbackHandler(BaseCallbackHandler):
    def __init__(self, show_metadata: bool = False):
        self.show_metadata = show_metadata

    def on_retriever_start(self, _, query, **kwargs) -> None:
        print(f"type : {kwargs['tags'][1]}")
        print(f"========== Retrieving Query ==========")
        if self.is_base64(query):
            display(self.base64_to_pil(query))
        else:
            print("\033[33m" + query + "\033[0m")
        if self.show_metadata:
            print("Metadata :")
            pprint(kwargs)

    def on_retriever_end(self, output: list[Document], **kwargs) -> None:
        print("========== Retrieving Result ==========")
        if self.show_metadata:
            print("Metadata :")
            pprint(kwargs)

        products = fetch_product(output)
        self.display_products_as_table(products)

    def on_chain_end(
        self,
        outputs: str,
        **kwargs: Any,
    ) -> Any:
        if "chatbot" not in kwargs["tags"]:
            return
        print("========== Chatbot Response ==========")
        print("\033[33m" + outputs + "\033[0m")

        if self.show_metadata:
            print("Metadata :")
            pprint(kwargs)

        print("\n")
        print("========== Recommend Products ==========")
        product_ids = numbers_from_brackets(outputs)
        products = fetch_product(product_ids)
        if len(products) > 0:
            self.display_products_as_table(products)
        else:
            print("No products to Recommend")
        print("\n")

    def display_products_as_table(self, products: list[ItemWrapper]):
        data = []
        for product in products:

            data.append(
                {
                    "id": product.id,
                    "thumbnail": product.base64_image_url,
                    "name": product.name,
                    "summary": product.summary,
                }
            )
        df = pd.DataFrame(data)
        df["thumbnail"] = df["thumbnail"].apply(
            lambda url: "<img src='" + url + "' width='150' height='150'>"
        )

        display(HTML(df.to_html(escape=False, index=False)))

    def is_base64(self, base64_str: str) -> bool:
        return is_base64(base64_str)

    def base64_to_pil(self, base64_str: str) -> Image.Image:
        return base64_to_pil(base64_str)