# Loan Default Risk Analysis

个人信贷违约风险分析项目 — 风控分析师求职展示。

## 项目概述

基于 150,000 条消费金融客户数据，通过风险因子分析、SQL、Logistic Regression 和 Random Forest 模型，识别违约关键风险因素，构建违约预测模型并提出风控策略。

## 技术栈

Python · Pandas · NumPy · Matplotlib · Seaborn · SQLite · Scikit-Learn (Logistic Regression + Random Forest)

## 项目结构

```
loan-default-risk-analysis/
├── data/
│   └── cs-training.csv          # 信贷数据集
├── default_risk_analysis.py      # 完整分析脚本
├── output/                       # 生成的图表 (运行后)
├── requirements.txt
└── README.md
```

## 运行方式

```bash
pip install -r requirements.txt
python default_risk_analysis.py
```

## 分析内容

1. **数据清洗** — 缺失值、异常值处理 (DebtRatio Winsorize, Income补全)
2. **违约率分析** — 年龄/收入/负债率/逾期历史 多维度违约率
3. **风险因子分析** — 相关性排序、逾期历史梯度、额度利用率边际风险
4. **SQL 分析** — 12 个 SQL 案例：NTILE、ROW_NUMBER、LAG、RANK、PARTITION BY、多条件风险分层
5. **预测模型** — Logistic Regression + Random Forest 对比，ROC/AUC/混淆矩阵
6. **风控策略** — 4级贷后监控分层 + 6条授信策略建议

## 关键发现

- 逾期历史是最强单一风险信号：有30天逾期者违约率飙升
- 循环额度利用率 > 80% 是第二强风险因子
- 负债率 > 0.4 时违约率逐级攀升
- 21-30岁年轻客群违约率最高
- Random Forest AUC 优于 Logistic Regression
- 提出 4 级贷后监控分层体系 (正常→关注→预警→高危)

## 作者

张亚鹏 | [GitHub](https://github.com/hmbody)
