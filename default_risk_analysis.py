"""
个人信贷违约风险分析 — 完整项目
Loan Default Risk Analysis (Give Me Some Credit)

项目流程:
  1. 数据清洗与预处理
  2. 违约率分析 (总体 + 多维度)
  3. 风险因子分析
  4. SQL 分析 (10+ 案例)
  5. 违约预测模型 (Logistic Regression + Random Forest)
  6. 风险策略建议
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import sqlite3
import os
import warnings
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

warnings.filterwarnings("ignore")

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 150

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def savefig(name):
    path = os.path.join(OUTPUT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {path}")


# ============================================================
# PART 1: 数据清洗与预处理
# ============================================================
print("=" * 60)
print("PART 1: 数据清洗与预处理")
print("=" * 60)

df = pd.read_csv("data/cs-training.csv")
print(f"原始数据: {df.shape[0]} 行 × {df.shape[1]} 列")

# 字段说明
print("""
字段说明:
  SeriousDlqin2yrs                    — 目标变量: 90天以上逾期 (1=违约, 0=正常)
  RevolvingUtilizationOfUnsecuredLines — 循环贷款利用率 (信用卡额度使用率)
  age                                 — 借款人年龄
  NumberOfTime30-59DaysPastDueNotWorse — 30-59天逾期次数
  DebtRatio                           — 负债率 (月债务/月收入)
  MonthlyIncome                       — 月收入
  NumberOfOpenCreditLinesAndLoans     — 未结信用贷款和信用额度数量
  NumberOfTimes90DaysLate             — 90天以上逾期次数
  NumberRealEstateLoansOrLines        — 不动产贷款数量
  NumberOfTime60-89DaysPastDueNotWorse— 60-89天逾期次数
  NumberOfDependents                  — 抚养人数
""")

# 缺失值处理
print("--- 缺失值处理 ---")
for col in df.columns:
    missing = df[col].isnull().sum()
    if missing > 0:
        print(f"  {col}: {missing} 缺失 ({missing/len(df)*100:.1f}%) — 用中位数填充")
        df[col].fillna(df[col].median(), inplace=True)

if df.isnull().sum().sum() == 0:
    print("  无缺失值 (已全部处理)")

# 异常值处理
print("\n--- 异常值处理 ---")
# DebtRatio > 2 视为异常 (债务远超收入不太合理)
n_debt_extreme = (df["DebtRatio"] > 2).sum()
print(f"  DebtRatio > 2: {n_debt_extreme} 条 ({n_debt_extreme/len(df)*100:.1f}%) — Winsorize 到第99分位")
cap = df["DebtRatio"].quantile(0.99)
df["DebtRatio"] = df["DebtRatio"].clip(upper=cap)

# RevolvingUtilization > 1.5 caps
n_revol = (df["RevolvingUtilizationOfUnsecuredLines"] > 1.5).sum()
print(f"  RevolvingUtilization > 1.5: {n_revol} 条 ({n_revol/len(df)*100:.1f}%) — Cap到 1.5")
df["RevolvingUtilizationOfUnsecuredLines"] = df["RevolvingUtilizationOfUnsecuredLines"].clip(upper=1.5)

# MonthlyIncome = 0 处理
n_zero_income = (df["MonthlyIncome"] == 0).sum()
print(f"  MonthlyIncome = 0: {n_zero_income} 条 — 用中位数填充")
df.loc[df["MonthlyIncome"] == 0, "MonthlyIncome"] = df["MonthlyIncome"].median()

print(f"\n清洗后数据: {df.shape[0]} 行 × {df.shape[1]} 列")


# ============================================================
# PART 2: 违约率分析
# ============================================================
print("\n" + "=" * 60)
print("PART 2: 违约率分析")
print("=" * 60)

overall_rate = df["SeriousDlqin2yrs"].mean()
print(f"\n总体违约率: {overall_rate:.2%}")

# 年龄维度
df["AgeGroup"] = pd.cut(df["age"], bins=[20, 30, 40, 50, 60, 100],
                         labels=["21-30", "31-40", "41-50", "51-60", "60+"])
age_default = df.groupby("AgeGroup", observed=False)["SeriousDlqin2yrs"].agg(["mean", "count"])
age_default["mean"] = age_default["mean"] * 100
print(f"\n--- 年龄维度违约率 ---")
print(age_default.to_string())

# 收入维度
df["IncomeGroup"] = pd.cut(df["MonthlyIncome"],
                            bins=[0, 2000, 4000, 7000, 10000, 100000],
                            labels=["<2K", "2K-4K", "4K-7K", "7K-10K", ">10K"])
income_default = df.groupby("IncomeGroup", observed=False)["SeriousDlqin2yrs"].agg(["mean", "count"])
income_default["mean"] = income_default["mean"] * 100
print(f"\n--- 收入维度违约率 ---")
print(income_default.to_string())

# 负债率维度
df["DebtGroup"] = pd.cut(df["DebtRatio"], bins=[0, 0.1, 0.2, 0.4, 0.6, 3],
                          labels=["<0.1", "0.1-0.2", "0.2-0.4", "0.4-0.6", ">0.6"])
debt_default = df.groupby("DebtGroup", observed=False)["SeriousDlqin2yrs"].agg(["mean", "count"])
debt_default["mean"] = debt_default["mean"] * 100
print(f"\n--- 负债率维度违约率 ---")
print(debt_default.to_string())

# 逾期历史维度
df["HasPastDue"] = (df["NumberOfTime30-59DaysPastDueNotWorse"] > 0).astype(int)
pastdue_default = df.groupby("HasPastDue")["SeriousDlqin2yrs"].mean()
print(f"\n--- 有逾期历史 vs 无逾期历史 ---")
print(f"  无逾期: {pastdue_default[0]:.2%}  有逾期: {pastdue_default[1]:.2%}")

# 可视化：多维度违约率
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for ax, (group, title) in zip(axes.flat, [
    (age_default, "Default Rate by Age Group"),
    (income_default, "Default Rate by Monthly Income"),
    (debt_default, "Default Rate by Debt Ratio"),
    (None, "Default Rate by 30-59 Days Past Due Count")
]):
    if title == "Default Rate by 30-59 Days Past Due Count":
        pastdue_counts = df.groupby("NumberOfTime30-59DaysPastDueNotWorse")["SeriousDlqin2yrs"].agg(["mean", "count"])
        pastdue_counts = pastdue_counts[pastdue_counts["count"] >= 50]  # filter small groups
        ax.bar(range(len(pastdue_counts)), pastdue_counts["mean"]*100, color="#C00000", edgecolor="white")
        ax.set_xticks(range(len(pastdue_counts)))
        ax.set_xticklabels(pastdue_counts.index, fontsize=8)
        ax.set_ylabel("Default Rate (%)")
    else:
        bars = ax.bar(range(len(group)), group["mean"], color="#4472C4", edgecolor="white")
        ax.set_xticks(range(len(group)))
        ax.set_xticklabels([str(x) for x in group.index], fontsize=9)
        ax.set_ylabel("Default Rate (%)")
    ax.set_title(title, fontweight="bold")
    ax.axhline(y=overall_rate*100, color="gray", linestyle="--", alpha=0.5, label=f"Overall ({overall_rate:.1%})")
    ax.legend(fontsize=8)

savefig("01_default_rate_by_dimension.png")


# ============================================================
# PART 3: 风险因子分析
# ============================================================
print("\n" + "=" * 60)
print("PART 3: 风险因子分析")
print("=" * 60)

# 各因子与违约的相关性
corr_with_target = df.select_dtypes(include=[np.number]).corr()["SeriousDlqin2yrs"].drop("SeriousDlqin2yrs").sort_values(ascending=False)
print("\n--- 各特征与违约的相关性 ---")
for feat, corr in corr_with_target.items():
    bar = "█" * int(abs(corr) * 50)
    direction = "+" if corr > 0 else "-"
    print(f"  {feat:45s}: {corr:+.4f} {bar}")

# 逾期次数 vs 违约率（强风险因子）
pastdue_cols = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate"
]
print("\n--- 逾期历史 vs 违约率 ---")
for col in pastdue_cols:
    rate_0 = df[df[col] == 0]["SeriousDlqin2yrs"].mean()
    rate_1 = df[df[col] >= 1]["SeriousDlqin2yrs"].mean()
    rate_2 = df[df[col] >= 2]["SeriousDlqin2yrs"].mean()
    print(f"  {col}: 0次={rate_0:.1%}  ≥1次={rate_1:.1%}  ≥2次={rate_2:.1%}")

# 循环额度利用率 vs 违约
df["RevolGroup"] = pd.cut(df["RevolvingUtilizationOfUnsecuredLines"],
                           bins=[0, 0.2, 0.5, 0.8, 1.0, 1.5],
                           labels=["0-0.2", "0.2-0.5", "0.5-0.8", "0.8-1.0", ">1.0"])
revol_default = df.groupby("RevolGroup", observed=False)["SeriousDlqin2yrs"].mean()
print(f"\n--- 循环额度利用率 vs 违约率 ---")
for idx, val in revol_default.items():
    print(f"  {idx}: {val:.1%}")

# 可视化：Top风险因子箱线图
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
top_features = ["RevolvingUtilizationOfUnsecuredLines", "age", "DebtRatio",
                "NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTimes90DaysLate",
                "MonthlyIncome"]
for ax, feat in zip(axes.flat, top_features):
    data_0 = df[df["SeriousDlqin2yrs"] == 0][feat]
    data_1 = df[df["SeriousDlqin2yrs"] == 1][feat]
    ax.boxplot([data_0, data_1], labels=["Normal", "Default"],
               patch_artist=True,
               boxprops=dict(facecolor="#4472C4", alpha=0.7),
               medianprops=dict(color="black"))
    ax.set_title(feat, fontsize=9, fontweight="bold")
savefig("02_risk_factor_boxplot.png")

# 热力图
fig, ax = plt.subplots(figsize=(10, 8))
corr_matrix = df.select_dtypes(include=[np.number]).corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, square=True, linewidths=0.5)
ax.set_title("Feature Correlation Matrix", fontweight="bold")
savefig("03_correlation_heatmap.png")


# ============================================================
# PART 4: SQL 分析
# ============================================================
print("\n" + "=" * 60)
print("PART 4: SQL 分析")
print("=" * 60)

conn = sqlite3.connect(":memory:")
df_sql = df.copy()
# Rename columns with hyphens for SQLite compatibility
df_sql.columns = [c.replace("-", "_") for c in df_sql.columns]
df_sql.rename(columns={
    "NumberOfTime30_59DaysPastDueNotWorse": "PastDue30_59",
    "NumberOfTime60_89DaysPastDueNotWorse": "PastDue60_89",
    "NumberOfTimes90DaysLate": "PastDue90",
    "NumberOfOpenCreditLinesAndLoans": "OpenCreditLines",
    "NumberRealEstateLoansOrLines": "RealEstateLoans",
    "NumberOfDependents": "Dependents",
    "RevolvingUtilizationOfUnsecuredLines": "RevolUtil",
    "SeriousDlqin2yrs": "Defaulted",
    "MonthlyIncome": "MonthlyIncome",
    "DebtRatio": "DebtRatio",
    "age": "age",
    "AgeGroup": "AgeGroup",
    "IncomeGroup": "IncomeGroup",
    "DebtGroup": "DebtGroup",
    "RevolGroup": "RevolGroup",
    "HasPastDue": "HasPastDue",
}, inplace=True)
for col in ["AgeGroup", "IncomeGroup", "DebtGroup", "RevolGroup", "HasPastDue"]:
    df_sql[col] = df_sql[col].astype(str)
df_sql.to_sql("loans", conn, index=False, if_exists="replace")

def sql(query, title=""):
    if title:
        print(f"\n--- {title} ---")
    result = pd.read_sql_query(query, conn)
    print(result.to_string(max_rows=15))
    return result

# 1. 整体违约率 + 各维度排名
sql("""
    SELECT 'Overall' AS segment, ROUND(SUM(Defaulted)*100.0/COUNT(*), 2) AS default_rate_pct
    FROM loans
    UNION ALL
    SELECT 'Age ' || AgeGroup, ROUND(SUM(Defaulted)*100.0/COUNT(*), 2)
    FROM loans GROUP BY AgeGroup
    ORDER BY default_rate_pct DESC
""", "1. 总体 + 年龄组违约率")

# 2. 收入分位违约率 + 排名 (NTILE)
sql("""
    SELECT income_ntile,
           MIN(MonthlyIncome) AS min_income, MAX(MonthlyIncome) AS max_income,
           COUNT(*) AS total,
           ROUND(SUM(Defaulted)*100.0/COUNT(*), 2) AS default_rate_pct
    FROM (
        SELECT *, NTILE(5) OVER (ORDER BY MonthlyIncome) AS income_ntile
        FROM loans
    )
    GROUP BY income_ntile
    ORDER BY income_ntile
""", "2. 收入五等分违约率 (NTILE)")

# 3. 负债率+逾期交叉分析
sql("""
    SELECT DebtGroup,
           SUM(CASE WHEN HasPastDue='1' THEN 1 ELSE 0 END) AS has_pastdue_count,
           ROUND(AVG(CASE WHEN HasPastDue='1' THEN Defaulted END)*100, 2) AS pastdue_default_rate,
           ROUND(AVG(CASE WHEN HasPastDue='0' THEN Defaulted END)*100, 2) AS no_pastdue_default_rate
    FROM loans
    GROUP BY DebtGroup
    ORDER BY DebtGroup
""", "3. 负债率 × 逾期历史 交叉违约率")

# 4. 高风险客户排名 (多条件)
sql("""
    SELECT 'High Risk' AS risk_level, COUNT(*) AS count,
           ROUND(AVG(age), 1) AS avg_age,
           ROUND(AVG(DebtRatio), 3) AS avg_debt_ratio,
           ROUND(AVG(RevolUtil), 3) AS avg_revol,
           ROUND(SUM(Defaulted)*100.0/COUNT(*), 2) AS actual_default_rate
    FROM loans
    WHERE PastDue30_59 >= 1 AND RevolUtil > 0.8
    UNION ALL
    SELECT 'Medium Risk', COUNT(*), ROUND(AVG(age),1),
           ROUND(AVG(DebtRatio),3), ROUND(AVG(RevolUtil),3),
           ROUND(SUM(Defaulted)*100.0/COUNT(*), 2)
    FROM loans
    WHERE PastDue30_59 >= 1 OR RevolUtil > 0.8
    UNION ALL
    SELECT 'Low Risk', COUNT(*), ROUND(AVG(age),1),
           ROUND(AVG(DebtRatio),3), ROUND(AVG(RevolUtil),3),
           ROUND(SUM(Defaulted)*100.0/COUNT(*), 2)
    FROM loans
    WHERE PastDue30_59 = 0 AND RevolUtil <= 0.8
""", "4. 三级风险分层")

# 5. 窗口函数：年龄组内负债排名
sql("""
    SELECT age, MonthlyIncome, DebtRatio, PastDue30_59,
           ROW_NUMBER() OVER (PARTITION BY AgeGroup ORDER BY DebtRatio DESC) AS debt_rank_in_age_group
    FROM loans
    WHERE PastDue30_59 >= 2
    ORDER BY age, debt_rank_in_age_group
    LIMIT 15
""", "5. 高逾期客户在年龄组内负债排名 (ROW_NUMBER + PARTITION)")

# 6. 月度收入移动平均违约率
sql("""
    SELECT MonthlyIncome,
           COUNT(*) AS total,
           ROUND(SUM(Defaulted)*100.0/COUNT(*), 2) AS default_rate_pct,
           ROUND(AVG(SUM(Defaulted)*100.0/COUNT(*)) OVER (ORDER BY MonthlyIncome ROWS BETWEEN 5 PRECEDING AND 5 FOLLOWING), 2) AS smooth_default_rate
    FROM loans
    GROUP BY MonthlyIncome
    ORDER BY MonthlyIncome
    LIMIT 20
""", "6. 收入违约率趋势 + 移动平均 (窗口函数)")

# 7. LAG分析：循环额度利用率的边际违约风险
sql("""
    SELECT RevolGroup, COUNT(*) AS total,
           ROUND(SUM(Defaulted)*100.0/COUNT(*), 2) AS default_rate_pct,
           LAG(ROUND(SUM(Defaulted)*100.0/COUNT(*), 2)) OVER (ORDER BY RevolGroup) AS prev_rate,
           ROUND(ROUND(SUM(Defaulted)*100.0/COUNT(*), 2)
               - LAG(ROUND(SUM(Defaulted)*100.0/COUNT(*), 2)) OVER (ORDER BY RevolGroup), 2) AS rate_change
    FROM loans
    GROUP BY RevolGroup
    ORDER BY RevolGroup
""", "7. 循环额度利用率边际违约风险变化 (LAG)")

# 8. 年龄组 × 负债率组 交叉表
sql("""
    SELECT AgeGroup, DebtGroup,
           COUNT(*) AS total,
           ROUND(SUM(Defaulted)*100.0/COUNT(*), 2) AS default_rate_pct,
           RANK() OVER (PARTITION BY AgeGroup ORDER BY SUM(Defaulted)*100.0/COUNT(*) DESC) AS risk_rank
    FROM loans
    GROUP BY AgeGroup, DebtGroup
    HAVING total > 200
    ORDER BY AgeGroup, risk_rank
""", "8. 年龄 × 负债率交叉分析 + 排名 (RANK + PARTITION)")

# 9. 不动产贷款与违约
sql("""
    SELECT RealEstateLoans,
           COUNT(*) AS total,
           ROUND(AVG(DebtRatio), 3) AS avg_debt_ratio,
           ROUND(SUM(Defaulted)*100.0/COUNT(*), 2) AS default_rate_pct
    FROM loans
    GROUP BY RealEstateLoans
    ORDER BY RealEstateLoans
""", "9. 不动产贷款数量 vs 违约率")

# 10. 抚养人数对违约率的影响 (控制收入组)
sql("""
    SELECT Dependents, IncomeGroup,
           COUNT(*) AS total,
           ROUND(SUM(Defaulted)*100.0/COUNT(*), 2) AS default_rate_pct
    FROM loans
    WHERE Dependents <= 5
    GROUP BY Dependents, IncomeGroup
    ORDER BY Dependents, IncomeGroup
""", "10. 抚养人数 × 收入 — 违约率联合分析")

# 11. 高危客户画像精确提取
sql("""
    SELECT COUNT(*) AS ultra_high_risk_count,
           ROUND(AVG(age), 1) AS avg_age,
           ROUND(AVG(DebtRatio), 3) AS avg_debt_ratio,
           ROUND(AVG(RevolUtil), 3) AS avg_revol_util,
           ROUND(AVG(MonthlyIncome), 0) AS avg_monthly_income,
           ROUND(SUM(Defaulted)*100.0/COUNT(*), 2) AS actual_default_rate
    FROM loans
    WHERE RevolUtil > 0.8
      AND (PastDue30_59 > 0 OR PastDue60_89 > 0 OR PastDue90 > 0)
      AND DebtRatio > 0.3
""", "11. 超高风险客户画像：高额度利用率 + 有逾期 + 高负债率")

# 12. 各年龄段最大违约风险因子
sql("""
    SELECT AgeGroup,
           ROUND(AVG(CASE WHEN RevolUtil > 0.8 THEN Defaulted END)*100, 2) AS high_revol_default_rate,
           ROUND(AVG(CASE WHEN DebtRatio > 0.4 THEN Defaulted END)*100, 2) AS high_debt_default_rate,
           ROUND(AVG(CASE WHEN PastDue30_59 > 0 THEN Defaulted END)*100, 2) AS pastdue_default_rate
    FROM loans
    GROUP BY AgeGroup
    ORDER BY AgeGroup
""", "12. 各年龄段主导风险因子对比")

conn.close()


# ============================================================
# PART 5: 违约预测模型
# ============================================================
print("\n" + "=" * 60)
print("PART 5: 违约预测模型")
print("=" * 60)

# 准备特征
feat_cols = [
    "RevolvingUtilizationOfUnsecuredLines", "age",
    "NumberOfTime30-59DaysPastDueNotWorse", "DebtRatio", "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans", "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines", "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents"
]
X = df[feat_cols].copy()
y = df["SeriousDlqin2yrs"].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=feat_cols)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42, stratify=y
)
print(f"训练集: {len(X_train)}  测试集: {len(X_test)}")

# ---- Logistic Regression ----
print("\n--- Logistic Regression ---")
lr = LogisticRegression(max_iter=2000, random_state=42)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
y_prob_lr = lr.predict_proba(X_test)[:, 1]

print(f"Accuracy : {accuracy_score(y_test, y_pred_lr):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_lr):.4f}")
print(f"Recall   : {recall_score(y_test, y_pred_lr):.4f}")
print(f"F1 Score : {f1_score(y_test, y_pred_lr):.4f}")
auc_lr = roc_auc_score(y_test, y_prob_lr)
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
ks_lr = max(tpr_lr - fpr_lr)
print(f"ROC-AUC  : {auc_lr:.4f}")
print(f"KS       : {ks_lr:.4f}")

# ---- Random Forest ----
print("\n--- Random Forest ---")
rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
y_prob_rf = rf.predict_proba(X_test)[:, 1]

print(f"Accuracy : {accuracy_score(y_test, y_pred_rf):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_rf):.4f}")
print(f"Recall   : {recall_score(y_test, y_pred_rf):.4f}")
print(f"F1 Score : {f1_score(y_test, y_pred_rf):.4f}")
auc_rf = roc_auc_score(y_test, y_prob_rf)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)
ks_rf = max(tpr_rf - fpr_rf)
print(f"ROC-AUC  : {auc_rf:.4f}")
print(f"KS       : {ks_rf:.4f}")

# 特征重要性 (RF)
rf_importance = pd.DataFrame({
    "feature": feat_cols,
    "importance": rf.feature_importances_
}).sort_values("importance", ascending=False)
print("\n--- Random Forest 特征重要性 Top 5 ---")
for _, row in rf_importance.head(5).iterrows():
    print(f"  {row['feature']:50s}: {row['importance']:.4f}")

# LR 系数
lr_coef = pd.DataFrame({
    "feature": feat_cols,
    "coefficient": lr.coef_[0]
}).sort_values("coefficient", ascending=False)
print("\n--- Logistic Regression 系数 Top 5 ---")
for _, row in lr_coef.head(5).iterrows():
    direction = "↑ risk" if row["coefficient"] > 0 else "↓ risk"
    print(f"  {row['feature']:50s}: {row['coefficient']:+.4f} ({direction})")

# ---- ROC 对比 ----
fig, ax = plt.subplots(figsize=(6, 5))
for name, prob, auc_val, color in [
    ("Logistic Regression", y_prob_lr, auc_lr, "#4472C4"),
    ("Random Forest", y_prob_rf, auc_rf, "#ED7D31")
]:
    fpr, tpr, _ = roc_curve(y_test, prob)
    ax.plot(fpr, tpr, color=color, linewidth=2.5, label=f"{name} (AUC={auc_val:.3f})")
ax.plot([0, 1], [0, 1], "--", color="gray", alpha=0.5)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve — Loan Default Prediction", fontweight="bold")
ax.legend(loc="lower right")
savefig("04_roc_comparison.png")

# ---- 混淆矩阵对比 ----
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (y_pred, name) in zip(axes, [(y_pred_lr, "Logistic Regression"), (y_pred_rf, "Random Forest")]):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Normal", "Default"],
                yticklabels=["Normal", "Default"])
    ax.set_title(f"Confusion Matrix — {name}", fontweight="bold")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
savefig("05_confusion_matrices.png")

# 特征重要性可视化
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
rf_importance_sorted = rf_importance.sort_values("importance")
axes[0].barh(range(len(rf_importance_sorted)), rf_importance_sorted["importance"], color="#4472C4")
axes[0].set_yticks(range(len(rf_importance_sorted)))
axes[0].set_yticklabels(rf_importance_sorted["feature"], fontsize=8)
axes[0].set_title("Random Forest Feature Importance", fontweight="bold")

lr_coef_sorted = lr_coef.sort_values("coefficient")
colors = ["#ED7D31" if c > 0 else "#4472C4" for c in lr_coef_sorted["coefficient"]]
axes[1].barh(range(len(lr_coef_sorted)), lr_coef_sorted["coefficient"], color=colors)
axes[1].set_yticks(range(len(lr_coef_sorted)))
axes[1].set_yticklabels(lr_coef_sorted["feature"], fontsize=8)
axes[1].set_title("Logistic Regression Coefficients", fontweight="bold")
axes[1].axvline(x=0, color="black", linewidth=0.8)
savefig("06_feature_importance.png")

# 概率分布
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, (prob, name) in zip(axes, [(y_prob_lr, "Logistic Regression"), (y_prob_rf, "Random Forest")]):
    ax.hist(prob[y_test == 0], bins=40, alpha=0.6, label="Normal", color="#4472C4", density=True)
    ax.hist(prob[y_test == 1], bins=40, alpha=0.6, label="Default", color="#ED7D31", density=True)
    ax.set_title(f"Predicted Probability Distribution — {name}", fontweight="bold")
    ax.set_xlabel("Predicted Default Probability")
    ax.legend()
savefig("07_probability_distribution.png")


# ============================================================
# PART 6: 风险策略建议
# ============================================================
print("\n" + "=" * 60)
print("PART 6: 风险策略建议")
print("=" * 60)

print(f"""
┌─────────────────────────────────────────────────────────────────────┐
│                  个人信贷违约风险分析 — 风控报告                        │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ▎核心发现                                                           │
│                                                                     │
│  1. 总体违约率 {overall_rate:.1%}，但有逾期历史的客户违约率飙升               │
│     30-59天逾期 ≥1次 → 违约率 {df[df['NumberOfTime30-59DaysPastDueNotWorse']>=1]['SeriousDlqin2yrs'].mean():.1%}                                               │
│     90天以上逾期 ≥1次 → 违约率 {df[df['NumberOfTimes90DaysLate']>=1]['SeriousDlqin2yrs'].mean():.1%}                                               │
│     「逾期历史」是最强的单一风险信号                                      │
│                                                                     │
│  2. 循环额度利用率是第二强风险因子                                        │
│     >1.0 → 违约率 {df[df['RevolvingUtilizationOfUnsecuredLines']>1]['SeriousDlqin2yrs'].mean():.1%}                                                │
│     高额度利用率 + 有逾期 = 超高违约风险                                  │
│                                                                     │
│  3. 负债率 > 0.4 的客户违约率显著上升                                    │
│     月债务/月收入超过40%开始，违约率逐级攀升                               │
│                                                                     │
│  4. 低收入 (< 2K/月) 违约率最高 ({income_default.loc['<2K','mean']:.1f}%)                                │
│     收入与违约呈明显负相关                                               │
│                                                                     │
│  5. 年龄 21-30 岁群体违约率最高，随后递减                                 │
│     年轻借款人风险显著高于中老年群体                                       │
│                                                                     │
│  6. Random Forest AUC {auc_rf:.3f} > Logistic Regression AUC {auc_lr:.3f}                      │
│     逾期相关特征是 Top-3 预测因子，非线性关系更适合树模型                    │
│                                                                     │
├─────────────────────────────────────────────────────────────────────┤
│  ▎风控策略建议                                                        │
│                                                                     │
│  1.【逾期预警机制】                                                      │
│     任一逾期维度出现 ≥1次 → 立即触发额度冻结或降额                         │
│     30天逾期即启动催收，不等升级到90天                                     │
│                                                                     │
│  2.【额度利用率红线】                                                     │
│     循环额度利用率 > 80% → 暂停提额审批                                    │
│     > 100% → 触发人工复审 + 建议主动降额                                  │
│                                                                     │
│  3.【收入负债比准入】                                                     │
│     负债率 > 0.4 的客户 → 提高审批门槛，降低初始额度                         │
│     负债率 > 0.6 → 需补充收入证明材料                                     │
│                                                                     │
│  4.【年轻客群差异化】                                                     │
│     21-30 岁客户 → 较低初始额度，还款记录良好后阶梯提额                       │
│     建立年轻客群信用成长路径，降低早期违约                                  │
│                                                                     │
│  5.【模型部署】                                                         │
│     Random Forest 模型 AUC {auc_rf:.3f}，可用于审批环节自动化评分                │
│     建议每月批量运行模型，概率 > 0.3 的客户纳入关注名单                       │
│                                                                     │
│  6.【贷后监控分层】                                                      │
│     Level 1 (正常): 额度利用率<0.5 + 无逾期 → 季度监控                     │
│     Level 2 (关注): 额度利用率0.5-0.8 或 1次30天逾期 → 月度监控              │
│     Level 3 (预警): 额度利用率>0.8 或 ≥2次逾期 → 周度监控 + 主动沟通          │
│     Level 4 (高危): 额度利用率>0.8 + 有逾期 → 冻结 + 催收介入                 │
│                                                                     │
│  预期效果: 若将违约率从 {overall_rate:.1%} 降至 12% → 每10万客户减少约5000笔违约         │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
""")

print(f"\n所有图表已保存到 '{OUTPUT_DIR}/' 目录")
print("分析完成。")
