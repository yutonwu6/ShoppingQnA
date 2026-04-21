import base64
import re
from io import BytesIO
from PIL import Image

def is_base64(s: str) -> bool:
    if not isinstance(s, str) or len(s) % 4 != 0:
        return False
    if not re.match(r"^[A-Za-z0-9+/]+={0,2}$", s):
        return False
    try:
        decoded = base64.b64decode(s, validate=True)
        return base64.b64encode(decoded).decode("utf-8") == s
    except Exception:
        return False

def encode_image_base64_from_file(file_path):
    try:
        with open(file_path, "rb") as img_file:
            image_data = img_file.read()

        image = Image.open(BytesIO(image_data))
        max_size = (2000, 2000)
        image.thumbnail(max_size, Image.Resampling.LANCZOS)

        buffer = BytesIO()
        image.convert("RGB").save(buffer, format="JPEG")
        resized_image_data = buffer.getvalue()

        encoded_image = base64.b64encode(resized_image_data)
        decoded_image = encoded_image.decode("utf8")
        return decoded_image
    except Exception as e:
        print(e)
    return None

def base64_to_pil(base64_str: str) -> Image.Image:
    image_data = base64.b64decode(base64_str)
    return Image.open(BytesIO(image_data))

def numbers_from_brackets(text: str) -> list[int]:
    """从形如 [123] 的字符串中提取数字"""
    return [int(x) for x in re.findall(r"\[(\d+)\]", text)]