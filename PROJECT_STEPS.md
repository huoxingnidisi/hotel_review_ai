# 项目运行与复现实验步骤

1. 创建虚拟环境并安装 `requirements.txt`。
2. 运行 `python download_data.py` 下载公开评论数据。
3. 运行 `python prepare_data.py` 清洗数据并生成训练、验证和测试集。
4. 运行 `python compare_models.py` 复现三种分类算法的对比实验，生成模型与结果报告。
5. 将 `.env.sample` 复制为 `.env` 并配置大语言模型 API。
6. 运行 `streamlit run app.py` 启动交互界面。
7. 分别切换两种生成模式，输入相同评论，观察情感标签是否作为辅助上下文传递给大语言模型。

注意：不要提交 `.env` 文件或真实 API Key。大模型输出受模型服务、提示词和随机采样参数影响，应由人工审核。
