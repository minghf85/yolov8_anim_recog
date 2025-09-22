# 动漫人物识别系统

基于YOLOv8的动漫人物检测与识别系统，提供API服务和可视化界面。

![系统截图](assets/main.png)

## 功能特性

- 🎯 **动漫人物检测**：使用YOLOv8模型检测图片中的动漫角色
- 🔍 **角色识别**：识别检测到的具体动漫角色身份
- 🌐 **API服务**：提供RESTful接口供开发者调用
- 🖥️ **可视化界面**：直观的网页交互界面
- 📊 **详细统计**：提供处理时间和推理统计信息

## 项目结构

```
.
├── assets/                  # 静态资源
├── static/                  # 前端文件
│   ├── css/                 # 样式文件
│   ├── js/                  # 脚本文件
│   ├── api-docs.html        # API文档页面
│   └── index.html           # 主界面
├── api_server.py            # FastAPI后端服务
├── requirements.txt         # Python依赖
└── README.md                # 项目文档
```

## 快速开始

### 环境准备

1. 安装Python 3.8+
2. 安装依赖：
```bash
pip install -r requirements.txt
```

### 启动服务

```bash
uvicorn api_server:app --reload
```

服务将运行在 `http://localhost:8000`

## 使用指南

### 网页界面

1. 访问 `http://localhost:8000/static/index.html`
2. 上传图片文件
3. 选择处理模式（检测/识别/检测+识别）
4. 查看结果

### API文档
![api文档](assets/api.png)
访问 `http://localhost:8000/static/api-docs.html` 查看完整API文档

## API端点

| 端点 | 方法 | 描述 |
|------|------|------|
| `/detect` | POST | 仅检测动漫人物 |
| `/recognize` | POST | 仅识别动漫角色 |
| `/detect_recognize` | POST | 检测+识别组合 |
| `/characters` | GET | 获取支持的角色列表 |
| `/health` | GET | 服务健康检查 |

## 开发

### 依赖管理

```bash
# 安装开发依赖
pip install -r requirements.txt

# 生成依赖锁文件
pip freeze > requirements.txt
```

### 前端开发

前端文件位于 `static/` 目录下：
- `index.html` - 主界面
- `api-docs.html` - API文档
- `js/app.js` - 主逻辑
- `css/style.css` - 样式表

## 部署

### 生产环境部署

```bash
uvicorn api_server:app --host 0.0.0.0 --port 8000 --workers 4
```

### Docker部署

```bash
docker build -t anim-recog .
docker run -p 8000:8000 anim-recog
```

## 贡献

欢迎提交Issue和Pull Request

## 许可证

MIT License