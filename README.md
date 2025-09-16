# 基于YOLOv8的卡通动漫人物识别系统

## 简介


感谢https://github.com/luxiangju-PersonAI/iCartoonFace提供的数据集

模型可到release下载

## 使用

可以通过`uv sync`快速同步依赖，也可以通过查看pyproject.toml手动安装依赖

```bash
uvicorn api_server:app --reload
```
默认网址为：http://127.0.0.1:8000/static/index.html

## 模型

数据集处理和训练部分可看icartoonface文件夹