# 酒店评论智能回复助手

本项目实现一个“轻量级情感分类模型 + 大语言模型”的酒店评论智能回复系统。系统先识别评论的正向/负向情感，再根据用户选择的回复风格和长度生成商家回复草稿。

## 主要功能

- **情感分类**：使用字符级 TF-IDF 将评论转换为稀疏文本特征，并使用逻辑回归进行二分类。
- **模型对比**：提供逻辑回归、朴素贝叶斯和线性支持向量机（LinearSVC）的统一对比实验。
- **回复生成**：通过 OpenAI 兼容 API 调用大语言模型，支持“仅使用大模型”和“小模型辅助 + 大模型”两种模式。
- **交互界面**：使用 Streamlit，支持输入评论、选择回复风格和回复长度，并展示情感判断及回复草稿。

## 项目目录

```text
hotel_review_ai/
├── app.py
├── download_data.py
├── prepare_data.py
├── train.py
├── compare_models.py
├── evaluate.py
├── predict.py
├── llm_client.py
├── data/                  # 数据 CSV 在本地生成，不提交
├── artifacts/             # 本地训练后生成的模型，不提交
└── results/               # 已运行实验结果
```

## 环境要求

建议使用 Python 3.10–3.13。实验报告中的分类对比结果使用 Python 3.13.5、scikit-learn 1.8.0、pandas 2.2.3 和 joblib 1.5.3 运行。为保证实验环境一致，请按 `requirements.txt` 安装依赖。仓库不预置二进制模型文件；完成数据准备后运行 `python compare_models.py` 即可生成系统使用的模型文件。

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.venv\Scripts\Activate.ps1
```

安装依赖：

```bash
pip install -r requirements.txt
```

## 数据准备

运行：

```bash
python download_data.py
python prepare_data.py
```

数据下载脚本使用 ChnSentiCorp 酒店评论数据集，来源：

https://github.com/SophonPlus/ChineseNlpCorpus/tree/master/datasets/ChnSentiCorp_htl_all

处理脚本保留 `label` 和 `review` 两列，标签约定为 `0=负向`、`1=正向`，去除缺失、无效标签、空评论和重复评论，然后按 8:1:1 比例进行分层划分。

## 训练与实验

训练系统使用的逻辑回归模型：

```bash
python train.py
python evaluate.py
```

也可以直接运行三种算法的对比实验（会重新生成 `artifacts/sentiment_model.joblib` 及 `results/` 下报告）：

```bash
python compare_models.py
```

注意：`artifacts/sentiment_model.joblib` 是本地训练生成的文件，不随仓库提交。首次使用小模型辅助功能前，必须先完成数据下载与处理，并运行 `python train.py` 或 `python compare_models.py`。

命令行预测：

```bash
python predict.py "房间很干净，服务态度很好，下次还会入住。"
```

## 配置大语言模型

将 `.env.sample` 复制为 `.env`，填写服务商提供的 API 配置：

```env
OPENAI_API_KEY=你的API密钥
OPENAI_BASE_URL=https://服务商提供的地址/v1
OPENAI_MODEL=服务商提供的模型名称
```

**不要将 `.env` 或真实 API Key 上传到 GitHub。**

## 启动系统

```bash
streamlit run app.py
```

浏览器打开 Streamlit 输出的本地地址。输入酒店评论后，可选择：

- 仅使用大模型：让大模型根据原评论判断情绪并生成回复；
- 小模型辅助 + 大模型：先由逻辑回归分类器判断情感，再将情感标签作为辅助上下文交给大模型。

两种模式均支持“正式诚恳、亲切自然、简洁专业”等风格选项，以及简短/标准长度选项。

## 当前实验结果

固定训练集/验证集/测试集下的测试集指标如下（正向标签为 1，负向标签为 0）：

| 算法 | Accuracy | Macro Precision | Macro Recall | Macro-F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 90.60% | 88.48% | 90.83% | 89.46% |
| Multinomial Naive Bayes | 78.25% | 84.76% | 66.17% | 67.70% |
| LinearSVC | 91.63% | 90.04% | 90.81% | 90.41% |

LinearSVC 在当前测试集上的 Macro-F1 略高；系统界面暂保留逻辑回归，原因是它可直接通过 `predict_proba` 输出类别概率，便于提供辅助置信度展示。该概率仅作为模型输出参考，并未进行额外校准。

## 使用边界

大语言模型生成的内容属于商家回复草稿。系统提示词要求模型不要编造酒店已采取的措施、赔偿或整改承诺，但提示词不能保证完全消除幻觉。正式使用前应由酒店工作人员核实事实并审核回复。API Key、网络和模型服务由使用者自行配置。
