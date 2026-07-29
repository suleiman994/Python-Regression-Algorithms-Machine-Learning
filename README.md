<div align="center">

# Regression Algorithms for Machine Learning

### Simple and Multiple Linear Regression · Polynomial Regression · Ridge · Lasso · Elastic Net · Huber Robust Regression · Gradient Descent · Residual Diagnostics · Cross-Validation · Feature Importance

**Machine Learning and Artificial Intelligence Methods — Phase 2**

</div>

---

## Project Objective

Regression predicts a continuous target:

```text
features
→
continuous numerical value
```

Robotics examples:

- Energy consumption.
- Battery remaining time.
- Position error.
- Motor temperature.
- Payload mass.
- Travel time.
- Required torque.
- Sensor bias.

This repository compares the main classical regression methods through a synthetic robot-energy dataset.

The project includes:

- Simple linear regression.
- Multiple linear regression.
- Polynomial regression.
- Ordinary least squares.
- Gradient descent.
- Ridge regression.
- Lasso regression.
- Elastic Net.
- Huber robust regression.
- Numeric and categorical features.
- Missing-value imputation.
- Standard scaling.
- One-hot encoding.
- Train, validation, and test separation.
- Five-fold cross-validation.
- Bias–variance analysis.
- Regularization paths.
- Coefficient shrinkage.
- Outlier robustness.
- Residual diagnostics.
- Permutation feature importance.
- RMSE, MAE, median absolute error, MAPE, R², and adjusted R².
- Figures, animation, CSV logs, JSON summary, tests, and 60 questions with answers.

---

# 1. Regression

Regression estimates a continuous output.

```text
y_hat
=
f(x)
```

Where:

```text
x
=
input features
```

```text
y_hat
=
predicted numerical target
```

---

# 2. Simple Linear Regression

Simple linear regression uses one feature:

```text
y_hat
=
b0+b1*x
```

Where:

```text
b0
=
intercept
```

```text
b1
=
slope
```

---

# 3. Intercept

The intercept is the predicted target when:

```text
x=0
```

Its physical meaning depends on whether zero lies inside the meaningful input range.

---

# 4. Slope

The slope represents the target change per unit feature change.

```text
b1
=
change in predicted y
/
change in x
```

---

# 5. Multiple Linear Regression

With several features:

```text
y_hat
=
b0
+
b1*x1
+
b2*x2
+
...
+
bp*xp
```

---

# 6. Linear in Parameters

Linear regression is linear in learned coefficients.

The input relation may contain transformed features such as:

```text
x
x^2
x1*x2
```

and still be linear in coefficients.

---

# 7. Prediction Error

For sample i:

```text
error_i
=
y_i-y_hat_i
```

---

# 8. Residual

A residual is the observed training or evaluation error:

```text
residual_i
=
observed target
-
predicted target
```

---

# 9. Ordinary Least Squares

Ordinary least squares minimizes:

```text
sum(
residual_i^2
)
```

Large residuals receive stronger penalty because of squaring.

---

# 10. Matrix Form

```text
y_hat
=
X*beta
```

Where:

- X is the design matrix.
- beta is the coefficient vector.

---

# 11. Closed-Form Solution

When the required inverse exists:

```text
beta_hat
=
(
X_transpose*X
)^(-1)
*
X_transpose*y
```

In practice, numerical solvers avoid directly forming the inverse.

---

# 12. Gradient Descent

Gradient descent iteratively updates coefficients:

```text
beta_new
=
beta_old
-
learning_rate
*
gradient
```

---

# 13. Learning Rate

A learning rate that is too small:

- Converges slowly.

A learning rate that is too large:

- Oscillates.
- Diverges.
- Misses the minimum.

---

# 14. Mean-Squared Error

```text
MSE
=
mean(
(y-y_hat)^2
)
```

It is commonly used as a regression training loss.

---

# 15. Feature Scaling for Gradient Descent

Scaling helps different coefficients update at similar rates.

Without scaling, one high-magnitude feature can dominate optimization.

---

# 16. Polynomial Regression

Polynomial regression expands one feature:

```text
x
→
x
x^2
x^3
...
```

Then a linear model fits the expanded features.

---

# 17. Degree One

```text
degree=1
```

produces an ordinary straight line.

---

# 18. Degree Two

```text
degree=2
```

can represent one quadratic curve.

---

# 19. High Polynomial Degree

High degree can fit complicated shapes.

It can also:

- Oscillate.
- Become numerically unstable.
- Fit noise.
- Generalize poorly.

---

# 20. Underfitting

Underfitting occurs when a model is too simple.

Symptoms:

- High training error.
- High validation error.
- Similar training and validation errors.

---

# 21. Overfitting

Overfitting occurs when a model learns noise and sample-specific patterns.

Symptoms:

- Very low training error.
- Higher validation or test error.
- Large generalization gap.

---

# 22. Bias–Variance Tradeoff

Simple models often have:

- Higher bias.
- Lower variance.

Complex models often have:

- Lower bias.
- Higher variance.

The goal is strong unseen-data performance.

---

# 23. Multicollinearity

Multicollinearity means input features are strongly correlated.

Consequences:

- Unstable coefficients.
- Large coefficient changes.
- Difficult interpretation.
- Similar predictions despite different coefficients.

---

# 24. Regularization

Regularization adds a coefficient penalty to the training objective.

It discourages excessively large coefficients.

---

# 25. Ridge Regression

Ridge adds an L2 penalty:

```text
loss
=
sum(residual^2)
+
alpha*sum(beta_j^2)
```

---

# 26. Ridge Effect

Ridge:

- Shrinks coefficients.
- Reduces variance.
- Helps multicollinearity.
- Usually does not make coefficients exactly zero.

---

# 27. Lasso Regression

Lasso adds an L1 penalty:

```text
loss
=
sum(residual^2)
+
alpha*sum(absolute_value(beta_j))
```

---

# 28. Lasso Effect

Lasso can set coefficients exactly to zero.

Therefore it may perform embedded feature selection.

---

# 29. Elastic Net

Elastic Net combines L1 and L2 penalties.

```text
Elastic Net
=
Lasso component
+
Ridge component
```

---

# 30. L1 Ratio

The Elastic Net L1 ratio controls the mixture.

```text
l1_ratio=1
```

approaches Lasso.

```text
l1_ratio=0
```

approaches Ridge.

---

# 31. Regularization Strength

Large alpha:

- Strong shrinkage.
- Simpler model.
- Possible underfitting.

Small alpha:

- Weak shrinkage.
- More flexible model.
- Possible overfitting.

---

# 32. Standardization before Regularization

Regularization depends on coefficient magnitude.

Features must generally be scaled so the penalty treats them fairly.

---

# 33. Huber Regression

Huber regression uses:

- Squared loss for small residuals.
- Approximately linear loss for large residuals.

It reduces the influence of extreme outliers.

---

# 34. Huber Epsilon

Epsilon controls when residuals transition from quadratic to robust treatment.

A smaller epsilon treats more samples as outliers.

---

# 35. Outliers

Outliers may be:

- Sensor faults.
- Communication corruption.
- Rare but valid operating points.
- Label errors.
- Unexpected environmental events.

They must be investigated, not automatically deleted.

---

# 36. Missing Values

This project uses median imputation for numeric inputs.

The imputer is fitted only on training data through a pipeline.

---

# 37. Categorical Features

Robot surface and drive mode are categorical.

They are transformed through one-hot encoding.

---

# 38. Preprocessing Pipeline

```text
imputation
→
scaling
→
one-hot encoding
→
regression model
```

The pipeline prevents preprocessing leakage.

---

# 39. Train Set

The train set fits model parameters.

---

# 40. Validation Set

The validation set compares algorithms and hyperparameters.

---

# 41. Test Set

The test set evaluates the selected final model once.

It must not guide selection.

---

# 42. Cross-Validation

K-fold cross-validation repeats training and validation over K partitions.

It estimates performance variability.

---

# 43. RMSE

```text
RMSE
=
sqrt(
mean(
error^2
)
)
```

RMSE strongly penalizes large errors.

It has the same unit as the target.

---

# 44. MAE

```text
MAE
=
mean(
absolute_value(error)
)
```

MAE is less dominated by large errors than RMSE.

---

# 45. Median Absolute Error

```text
median(
absolute_value(error)
)
```

It is highly robust to a few extreme residuals.

---

# 46. MAPE

```text
MAPE
=
mean(
absolute_value(error/true)
)
*
100%
```

MAPE becomes unstable when true values are near zero.

---

# 47. R²

```text
R_squared
=
1
-
sum(residual^2)
/
sum(
(y-mean(y))^2
)
```

---

# 48. R² Interpretation

```text
R²=1
```

means perfect predictions.

```text
R²=0
```

matches predicting the target mean.

Negative R² means worse than the mean baseline.

---

# 49. Adjusted R²

Adjusted R² penalizes unnecessary features.

It is useful when comparing linear models with different feature counts.

---

# 50. Predicted-versus-True Plot

A good model places points near:

```text
predicted=true
```

Systematic curvature indicates model misspecification.

---

# 51. Residual-versus-Prediction Plot

A good residual plot should be approximately centered around zero without a strong pattern.

---

# 52. Heteroscedasticity

Heteroscedasticity means residual variance changes with prediction level.

A funnel-shaped residual plot is a common symptom.

---

# 53. Residual Distribution

A residual histogram reveals:

- Skewness.
- Heavy tails.
- Outliers.
- Multiple error modes.

---

# 54. Feature Importance

Permutation importance measures performance degradation after shuffling one feature.

A strong degradation indicates that the model depends on that feature.

---

# 55. Feature Importance Limitation

Correlated features can share predictive information.

Shuffling one may underestimate its importance because another correlated feature remains.

---

# 56. Extrapolation

Linear models can extrapolate beyond observed inputs.

Extrapolation can still be physically wrong.

Predictions outside the training range require caution.

---

# 57. Interpolation

Interpolation predicts inside the observed feature range.

It is usually safer than extrapolation.

---

# 58. Model Selection

The lowest training error is not the selection criterion.

Use validation performance, stability, interpretability, latency, and deployment constraints.

---

# 59. Deployment Monitoring

Monitor:

- Input range.
- Missing values.
- Residual distribution.
- RMSE and MAE.
- Drift.
- Outlier rate.
- Sensor changes.
- Prediction latency.

---

# 60. Main Lesson

```text
Regression quality requires:
correct data
+
correct split
+
appropriate complexity
+
regularization
+
residual analysis
+
independent testing
```

---

# Generated Results

## Regression Problem

<p align="center">
<img src="./results/figures/01_regression_problem.png" width="950">
</p>

## Polynomial Complexity

<p align="center">
<img src="./results/figures/02_polynomial_complexity.png" width="960">
</p>

## Algorithm Comparison

<p align="center">
<img src="./results/figures/03_algorithm_comparison.png" width="950">
</p>

## Regularization Paths

<p align="center">
<img src="./results/figures/04_regularization_paths.png" width="950">
</p>

## Cross-Validation

<p align="center">
<img src="./results/figures/05_cross_validation.png" width="950">
</p>

## Residual Diagnostics

<p align="center">
<img src="./results/figures/06_residual_diagnostics.png" width="950">
</p>

## Feature Importance

<p align="center">
<img src="./results/figures/07_feature_importance.png" width="900">
</p>

## Outlier Robustness

<p align="center">
<img src="./results/figures/08_outlier_robustness.png" width="900">
</p>

## Gradient-Descent Loss

<p align="center">
<img src="./results/figures/09_gradient_descent_loss.png" width="900">
</p>

## Gradient-Descent Animation

<p align="center">
<img src="./results/animations/gradient_descent_regression.gif" width="900">
</p>

---

# Result Files

```text
results/figures/01_regression_problem.png
results/figures/02_polynomial_complexity.png
results/figures/03_algorithm_comparison.png
results/figures/04_regularization_paths.png
results/figures/05_cross_validation.png
results/figures/06_residual_diagnostics.png
results/figures/07_feature_importance.png
results/figures/08_outlier_robustness.png
results/figures/09_gradient_descent_loss.png
results/animations/gradient_descent_regression.gif
results/metrics/polynomial_complexity_study.csv
results/metrics/regression_algorithm_comparison.csv
results/metrics/selected_model_test_metrics.csv
results/metrics/selected_model_predictions.csv
results/metrics/regularization_path_study.csv
results/metrics/cross_validation_metrics.csv
results/metrics/permutation_feature_importance.csv
results/metrics/outlier_robustness_study.csv
results/metrics/gradient_descent_history.csv
results/metrics/experiment_summary.json
```

---

# Project Structure

```text
python-regression-algorithms-machine-learning/
├── README.md
├── requirements.txt
├── run.py
├── src/
│   ├── data/
│   │   └── robot_energy_dataset.py
│   ├── models/
│   │   ├── regressors.py
│   │   └── gradient_descent.py
│   └── analysis/
│       └── regression_metrics.py
├── experiments/
│   └── regression_algorithms.py
├── tests/
│   └── test_regression_algorithms.py
├── results/
│   ├── figures/
│   ├── animations/
│   └── metrics/
└── docs/
    └── exam_notes_ar.md
```

---

# Installation and Run

```bash
git clone https://github.com/suleiman994/Python-Regression-Algorithms-Machine-Learning.git
cd Python-Regression-Algorithms-Machine-Learning
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 run.py
pytest -q
```

---

# Questions and Answers

## 1. What does regression predict?

**Answer:** A continuous numerical target.

## 2. What is simple linear regression?

**Answer:** A straight-line model using one feature.

## 3. What is its equation?

**Answer:**

```text
y_hat=b0+b1*x
```

## 4. What is b0?

**Answer:** The intercept.

## 5. What is b1?

**Answer:** The slope.

## 6. What is multiple linear regression?

**Answer:** Linear regression using several features.

## 7. Is polynomial regression linear?

**Answer:** It is nonlinear in the original input but linear in learned coefficients.

## 8. What is a residual?

**Answer:** Observed target minus predicted target.

## 9. What does ordinary least squares minimize?

**Answer:** Sum of squared residuals.

## 10. Why square residuals?

**Answer:** To make errors positive and penalize large errors strongly.

## 11. What is gradient descent?

**Answer:** Iterative coefficient optimization using the loss gradient.

## 12. What does learning rate control?

**Answer:** The update step size.

## 13. What happens with a very large learning rate?

**Answer:** Optimization can oscillate or diverge.

## 14. Why scale features for gradient descent?

**Answer:** To improve optimization conditioning and convergence.

## 15. What is polynomial degree?

**Answer:** Highest input power included in polynomial features.

## 16. What can a degree-two model represent?

**Answer:** A quadratic curve.

## 17. What is underfitting?

**Answer:** A model too simple to represent the signal.

## 18. What is overfitting?

**Answer:** A model fitting noise and training-specific details.

## 19. What is the generalization gap?

**Answer:** Difference between training and unseen-data performance.

## 20. What is multicollinearity?

**Answer:** Strong correlation among input features.

## 21. Why is multicollinearity problematic?

**Answer:** It makes coefficients unstable and difficult to interpret.

## 22. What is regularization?

**Answer:** A penalty discouraging excessively large coefficients.

## 23. What penalty does Ridge use?

**Answer:** L2 squared-coefficient penalty.

## 24. What does Ridge usually do to coefficients?

**Answer:** Shrinks them toward zero.

## 25. Does Ridge usually set coefficients exactly to zero?

**Answer:** No.

## 26. What penalty does Lasso use?

**Answer:** L1 absolute-coefficient penalty.

## 27. What special effect can Lasso produce?

**Answer:** Exact zero coefficients and feature selection.

## 28. What is Elastic Net?

**Answer:** A mixture of L1 and L2 regularization.

## 29. What does alpha control?

**Answer:** Overall regularization strength.

## 30. What does Elastic Net l1_ratio control?

**Answer:** The balance between Lasso and Ridge penalties.

## 31. Why scale before regularization?

**Answer:** So coefficient penalties are comparable across features.

## 32. What is Huber regression?

**Answer:** Robust regression reducing the influence of large residuals.

## 33. Why can ordinary least squares be sensitive to outliers?

**Answer:** Squared error gives extreme residuals very large weight.

## 34. Should all outliers be deleted?

**Answer:** No; some are valid rare events.

## 35. How are missing numeric values handled here?

**Answer:** Median imputation.

## 36. How are categorical features handled?

**Answer:** One-hot encoding.

## 37. Why use a pipeline?

**Answer:** To connect leakage-safe preprocessing and modeling.

## 38. What fits model coefficients?

**Answer:** Training data.

## 39. What selects algorithms and hyperparameters?

**Answer:** Validation data.

## 40. What evaluates the selected final model?

**Answer:** Independent test data.

## 41. What is cross-validation?

**Answer:** Repeated training and validation over several data folds.

## 42. What is RMSE?

**Answer:** Square root of mean squared error.

## 43. What is the RMSE unit?

**Answer:** The same unit as the target.

## 44. What is MAE?

**Answer:** Mean absolute error.

## 45. Which is more sensitive to large errors, RMSE or MAE?

**Answer:** RMSE.

## 46. What is median absolute error?

**Answer:** Median of absolute residuals.

## 47. What is R²?

**Answer:** Performance relative to predicting the target mean.

## 48. Can R² be negative?

**Answer:** Yes.

## 49. What is adjusted R²?

**Answer:** R² corrected for the number of model features.

## 50. What should predicted-versus-true points follow?

**Answer:** The identity line.

## 51. What should a residual plot look like?

**Answer:** Randomly distributed around zero without a systematic pattern.

## 52. What is heteroscedasticity?

**Answer:** Residual variance changing with the prediction level.

## 53. What does a funnel residual pattern suggest?

**Answer:** Heteroscedasticity.

## 54. What is permutation importance?

**Answer:** Performance loss after randomly shuffling one feature.

## 55. Can correlated features distort permutation importance?

**Answer:** Yes.

## 56. What is interpolation?

**Answer:** Prediction inside the observed feature range.

## 57. What is extrapolation?

**Answer:** Prediction beyond the observed feature range.

## 58. Which is generally safer?

**Answer:** Interpolation.

## 59. Is the lowest training RMSE always the best model?

**Answer:** No.

## 60. What is the next topic?

**Answer:** Support Vector Machines.

---

# Series Roadmap

- [x] Phase 1: Machine-learning methodology foundations
- [x] Phase 2: Regression algorithms
- [ ] Phase 3: Support Vector Machines
- [ ] Phase 4: Decision trees and ensemble methods
- [ ] Phase 5: Principal Component Analysis
- [ ] Phase 6: Naive Bayes classification
- [ ] Phase 7: Classical machine-learning comparison project
- [ ] Phase 8: Reinforcement-learning foundations
- [ ] Phase 9: Reinforcement learning for robotic planning
- [ ] Phase 10: Integrated AI planning project for a highly automated robotic system
