import base64
import json
import re
from io import BytesIO
from PIL import Image
from tqdm import tqdm
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import BaseOutputParser, StrOutputParser
from langchain_community.chat_models.tongyi import ChatTongyi

class JsonOutputParser(BaseOutputParser[dict]):
    def parse(self, text: str) -> dict:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise ValueError("No JSON object found in response")
        return json.loads(match.group(0))

def pil_to_base64(image: Image.Image) -> str:
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")

def create_json_prompt(item: dict) -> HumanMessage:
    """生成用于JSON增强的提示"""
    image_data = pil_to_base64(item["resized_image"])
    text_message = {"text": "Look at the image and properties of this product and describe it\n"
                "Format the response as a JSON object with four keys: 'summary', 'image_summary', 'tags'.\n"
                "- 'summary': Summary of product form based on appearance in a sentence\n"
                "- 'image_summary': Describe this image of product based on its type, color, material, pattern, and features.\n"
                "- 'tags': An array of strings representing key features or properties (color, pattern, material, type).\n"
            }
    image_message = {"image": f"data:image/jpeg;base64,{image_data}"}
    properties_message = {"text": f"The product is a type of {item['type']} and name is {item['name']}."}
    return HumanMessage(content=[text_message, image_message, properties_message])

def create_description_prompt(item: dict) -> HumanMessage:
    """生成用于产品描述增强的提示"""
    text_message = {"text": "Look at the image of the product and properties and write a detailed and narrative product description\n"
                "Keep a lively tone and use a hook to make users want to buy the product.\n"
                "Do not include tags or other descriptions.\n\n"
                f"Properties:\n{json.dumps({k: v for k, v in item.items() if k not in ['image', 'resized_image', 'base64_image_url', 'base64_image']}, indent=2)}\n"
            }
    image_message = {"image": item["base64_image_url"]}
    return HumanMessage(content=[text_message, image_message])

def augment_dataset(processed_data: list, llm: ChatTongyi) -> list:
    """对数据集进行JSON增强和描述增强"""
    augmented = []
    for item in tqdm(processed_data):
        # JSON增强
        json_prompt = create_json_prompt(item)
        json_result = (llm | JsonOutputParser()).invoke([json_prompt])
        # 合并基础数据和增强数据
        item.update(json_result)
        # 准备base64用于描述
        item["base64_image"] = pil_to_base64(item["resized_image"])
        item["base64_image_url"] = f"data:image/jpeg;base64,{item['base64_image']}"
        # 描述增强
        desc_prompt = create_description_prompt(item)
        description = (llm | StrOutputParser()).invoke([desc_prompt])
        item["description"] = description
        augmented.append(item)
    return augmented