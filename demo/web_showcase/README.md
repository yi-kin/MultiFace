# Stage1 + Stage3 Web Showcase

该目录提供一个独立的前后端展示系统，用于替代 `scripts/infer_stage1_stage3_pure.py` 的命令行演示流程。

- 不修改原始推理脚本
- 后端通过导入原脚本模块并注入参数来执行推理
- 前端展示人脸级预测、mask 结果、GT mask、图像级依据文本
- 前端可下拉选择服务器端已有权重与配置，并支持本地上传图片进行推理

## 目录结构

- `backend/app.py`: FastAPI 入口
- `backend/service.py`: 推理调度与可视化增强
- `backend/schemas.py`: 请求结构定义
- `frontend/index.html`: 页面结构
- `frontend/styles.css`: UI 样式
- `frontend/app.js`: 前端交互逻辑

## 安装依赖

在项目根目录执行：

```bash
pip install -r demo/web_showcase/backend/requirements.txt
```

如未安装推理依赖（例如 `facenet-pytorch`），请按原项目依赖补齐。

## 启动

在项目根目录执行：

```bash
uvicorn demo.web_showcase.backend.app:app --host 0.0.0.0 --port 8010
```

浏览器打开：

- `http://127.0.0.1:8010`

## 使用说明

1. 在左侧上传一张本地图片。
2. 从下拉框中选择服务器端已有配置与 Stage1/Stage3 权重。
3. 点击“开始推理”。
4. 右侧查看：
   - 人脸框与人脸级真假置信度（增强版可视化）
   - Stage3 预测 mask 与 GT mask
   - 图像级证据与 Stage3 文本原因
   - 人脸级结果表格

## 说明

- 每次推理结果保存在 `backend/runs/<run_id>/`。
- 推理串行执行（全局锁）以避免原脚本全局变量并发冲突。
- 结果图片区按单列展示，支持纵向滚动查看超长内容。
