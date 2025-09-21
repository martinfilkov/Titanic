Titanic Survival Prediction
Overview

This project uses the Kaggle Titanic dataset
 to build machine learning models that predict passenger survival. The focus is on practicing a full ML workflow: data cleaning, exploratory analysis, feature engineering, model building, and evaluation.

Workflow
1. Data Preparation

Dropped Cabin (70% missing).

Filled Age with median, Embarked with mode.

Encoded:

Sex → binary (0/1).

Embarked, Title → one-hot.

2. Exploratory Data Analysis

Survival rates strongly depend on:

Sex (female survival ≈ 70%, male ≈ 20%).

Pclass (1st class much higher survival).

Age distributions: children had higher odds of survival.

Feature engineering:

FamilySize = SibSp + Parch + 1.

Title extracted from Name, rare titles grouped into "Other".

3. Modeling

Logistic Regression (baseline): ~80% accuracy.

Decision Tree: ~83% accuracy at depth 4; visualized survival rules.

Random Forest (tuned with GridSearchCV): ~83.6% accuracy with

n_estimators=200

max_depth=5

max_features=log2

4. Evaluation

Compared train vs. test accuracy across tree depths → showed underfitting, sweet spot, and overfitting.

Inspected feature importance and coefficients:

Sex and Title were the strongest predictors.

Pclass and Fare also contributed significantly.

FamilySize had a non-linear impact (better captured by trees than logistic regression).

Results
Model	Features	Best Params	Test Accuracy
Logistic Regression	Sex, Age, Pclass, Fare	—	~0.80
Decision Tree	+ FamilySize, Title dummies	max_depth=4	~0.832
Random Forest (GridSearch)	same features	200 trees, depth=5, log2 features	~0.836
Key Learnings

Feature engineering (FamilySize, Title) can unlock new predictive power.

Trees capture non-linear patterns better than linear models.

Random Forests reduce overfitting and improve generalization.

Hyperparameter tuning with cross-validation is crucial for squeezing out extra performance.

Next Steps

Try Gradient Boosting (XGBoost, LightGBM, CatBoost).

Explore more advanced feature engineering (e.g., ticket numbers, cabin prefixes).

Add precision/recall analysis to balance false positives vs. false negatives.

Package this into a reproducible ML pipeline.