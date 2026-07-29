# ملخص عربي — Regression Algorithms

## Simple Linear Regression

```text
y_hat
=
b0+b1*x
```

## Multiple Linear Regression

```text
y_hat
=
b0
+
b1*x1
+
...
+
bp*xp
```

## Least Squares

```text
minimize
sum(
y-y_hat
)^2
```

## Ridge

```text
Squared error
+
alpha*sum(beta^2)
```

## Lasso

```text
Squared error
+
alpha*sum(|beta|)
```

## Elastic Net

```text
L1 penalty
+
L2 penalty
```

## Main Metrics

```text
RMSE
MAE
Median Absolute Error
R²
Adjusted R²
```

## أهم نقطتين

```text
Lowest training error
does not mean
best model
```

```text
Always inspect
residual plots
```

الشرح الكامل و60 سؤال مع الإجابات موجودة داخل README.
