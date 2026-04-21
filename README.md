# 多模态RAG购物问答系统

本项目实现了一个基于多模态检索增强生成（RAG）的购物问答机器人，能够处理文本和图像查询，推荐相关商品。

## 功能特点
- 数据增强：使用qwen-vl-plus对产品图像和描述进行结构化增强
- 多模态嵌入：图像使用OpenCLIP，文本使用DashScope embedding
- 向量存储：Chroma数据库
- 三种检索器：纯多模态、纯文本、混合检索
- 可扩展的聊天机器人框架

## 安装

1. 克隆仓库
2. 创建虚拟环境
3. 安装依赖：`pip install -r requirements.txt`
4. 配置`.env`文件，填入DashScope API Key等

## 使用步骤

### 1. 构建数据库
```bash
python scripts/build_database.py
```

### 2. 运行演示
```bash
python scripts/chatbot.py
```

## Reference
- [ShoppingQnA (LangChain-OpenTutorial)](https://github.com/LangChain-OpenTutorial/LangChain-OpenTutorial/blob/main/19-Cookbook/06-Multimodal/11-ShoppingQnA.ipynb)