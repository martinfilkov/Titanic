# 🚢 Titanic Survival Prediction

## 📌 Overview  
This project uses the [Kaggle Titanic dataset](https://www.kaggle.com/c/titanic/data) to build machine learning models that predict passenger survival.  
The focus is on practicing a **full ML workflow**: data cleaning, exploratory analysis, feature engineering, model building, and evaluation.  

---

## 🔧 Workflow  

### 1. Data Preparation  
- Dropped `Cabin` (70% missing).  
- Filled missing values:  
  - `Age` → median  
  - `Embarked` → mode  
- Encoded categorical features:  
  - `Sex` → binary (0/1)  
  - `Embarked`, `Title` → one-hot  

### 2. Exploratory Data Analysis  
- Survival rates strongly depend on:  
  - **Sex** → females ≈ 70% survival, males ≈ 20%  
  - **Pclass** → 1st class had much higher survival than 3rd  
- **Age distributions** showed children had higher odds of survival.  
- **Feature engineering**:  
  - `FamilySize = SibSp + Parch + 1`  
  - `Title` extracted from `Name` → rare titles grouped into `"Other"`  

### 3. Modeling  
- **Logistic Regression** (baseline): ~80% accuracy  
- **Decision Tree**: ~83% accuracy at `max_depth=4` (visualized splits)  
- **Random Forest** (tuned with GridSearchCV): ~83.6% accuracy with:  
  - `n_estimators=200`  
  - `max_depth=5`  
  - `max_features=log2`  

### 4. Evaluation  
- Plotted **train vs test accuracy vs depth** → revealed underfitting (shallow trees), sweet spot (depth 3–5), and overfitting (deep trees).  
- Feature importance & coefficients showed:  
  - `Sex` and `Title` were the strongest predictors  
  - `Pclass` and `Fare` also contributed  
  - `FamilySize` had a non-linear impact  

---

## 📊 Results  

| Model                  | Features                        | Best Params                        | Test Accuracy |
|------------------------|---------------------------------|-------------------------------------|---------------|
| Logistic Regression    | Sex, Age, Pclass, Fare          | —                                   | ~0.80         |
| Decision Tree          | + FamilySize, Title dummies     | max_depth=4                         | ~0.832        |
| Random Forest (tuned)  | same features                   | 200 trees, depth=5, log2 features   | ~0.836        |

---

## 💡 Key Learnings  
- Feature engineering (FamilySize, Title) unlocks new predictive power.  
- Trees capture **non-linear patterns** better than linear models.  
- Random Forests reduce overfitting and improve generalization.  
- Hyperparameter tuning with cross-validation is crucial to maximize performance.  

---

## 🚀 Next Steps  
- Try **Gradient Boosting** (XGBoost, LightGBM, CatBoost).  
- Explore more advanced feature engineering (ticket numbers, cabin prefixes).  
- Evaluate precision/recall trade-offs with a confusion matrix.  
- Package workflow into a reproducible **ML pipeline**.  
