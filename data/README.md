# 数据目录

原始评论数据由 `python download_data.py` 下载到 `raw/hotel_reviews.csv`；运行 `python prepare_data.py` 后，训练/验证/测试 CSV 分别保存在 `processed/`。

数据 CSV 不纳入 Git 版本管理。数据来源为 ChnSentiCorp 酒店评论语料：
https://github.com/SophonPlus/ChineseNlpCorpus/tree/master/datasets/ChnSentiCorp_htl_all
