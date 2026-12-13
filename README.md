# Credit Card Customer Segmentation

Unsupervised learning project that segments **8,950 credit card holders** by spending, cash-advance and repayment behaviour, turns the clusters into **customer personas**, and recommends a marketing and risk strategy for each. Includes an interactive **Streamlit dashboard** that assigns any new customer to a segment.

**Live demo:** _add your Streamlit Cloud link here_

## Business problem
A card issuer treats all customers the same: the same offers, limits and monitoring. Behavioural segmentation lets it reward profitable customers, re-activate dormant ones and watch the risky ones closely.

## Dataset
[Credit Card Dataset for Clustering (Kaggle)](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata): 8,950 customers × 18 behavioural variables (balance, purchases, cash advances, payments, credit limit, frequencies, tenure).

## Approach
1. **Cleaning**: imputed missing credit limit and minimum payments; capped invalid frequencies
2. **EDA**: heavy right skew in all monetary variables; many redundant variables
3. **Feature engineering**: 10 credit-card KPIs, e.g. *limit usage* (balance ÷ limit), *payments ÷ minimum due*, *monthly cash advance*, *% months paid in full*, *one-off vs instalment share*
4. **Preprocessing**: log transform (skewness reduced from up to 8.0 to below 1) and standard scaling
5. **Choosing k**: elbow, silhouette, Davies-Bouldin and Calinski-Harabasz for k = 2–10, combined with business interpretability → **k = 4**
6. **Algorithm comparison**: K-Means vs Gaussian Mixture vs Hierarchical (Ward), with stability checked via Adjusted Rand Index
7. **Visualisation**: segment profile heatmap, PCA and t-SNE projections
8. **Explainability**: a depth-3 decision tree reproduces the segments with **88% accuracy**, giving plain-language rules
9. **Business recommendations** per segment

## Results

| Segment | Share | Profile | Strategy |
|---|---|---|---|
| 💳 **Transactors** | 15% | Buy often, pay in full 83% of months, ~3% limit usage | Rewards, premium upgrades |
| 🔄 **Revolvers** | 33% | Regular big-ticket buyers, ~66% limit usage, pay near the minimum | Balance-transfer and instalment offers; monitor utilisation |
| 🏧 **Cash-Advance Users** | 24% | No purchases, frequent cash advances, ~64% limit usage | Risk monitoring, limit review, personal-loan alternative |
| 💤 **Low-Activity** | 28% | Small occasional purchases, low balances | Activation campaigns |

| Algorithm (k = 4) | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ | ARI vs K-Means |
|---|---|---|---|---|
| **K-Means** | **0.211** | **1.64** | **2402** | 1.00 |
| Hierarchical (Ward) | 0.186 | 1.76 | 2131 | 0.64 |
| Gaussian Mixture | 0.180 | 2.04 | 1803 | 0.48 |

**Limitations:** silhouette scores are modest (~0.2) because customer behaviour is a continuum and segments overlap at the edges. The data has no default or profitability labels, so risk and value are inferred from behaviour.

## Dashboard
- **Segment overview**: sizes, PCA map, profile heatmap, strategy per segment
- **Classify a customer**: enter card behaviour to get the segment, the recommended action, the closest alternative segment and a radar chart against the segment's typical customer
- **Explore**: feature distributions by segment; download all customers with their segment labels

## Run it
```bash
pip install -r requirements.txt
jupyter notebook credit_card_segmentation.ipynb   # full analysis
streamlit run app.py                              # dashboard
```

## Project structure
```
├── credit_card_segmentation.ipynb   # analysis notebook
├── segmentation.py                  # reusable cleaning / features / model pipeline
├── app.py                           # Streamlit dashboard
├── data/CC_GENERAL.csv
└── requirements.txt
```

## Tech stack
Python · pandas · scikit-learn (K-Means, GMM, Agglomerative, PCA, t-SNE, Decision Tree) · Streamlit · Plotly · matplotlib · seaborn
