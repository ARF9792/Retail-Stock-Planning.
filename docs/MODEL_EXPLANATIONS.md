# Simple model explanations for the viva

## Decision Tree

A decision tree repeatedly splits the feature space into smaller groups. Each final leaf predicts the average sales of similar training rows. It is easy to explain but can overfit, so depth and minimum leaf size are restricted.

## Random Forest

A random forest trains many decision trees on varied samples and feature subsets, then averages their predictions. Averaging normally improves stability and reduces the overfitting of one tree.

## AdaBoost

AdaBoost builds weak trees sequentially. Each new learner pays more attention to observations that the current ensemble predicts poorly. The final prediction is a weighted combination of all weak learners.

## Gradient Boosting

Gradient boosting also builds trees sequentially, but each new tree learns the residual errors of the current model. The learning rate controls how much each new tree changes the ensemble.

## XGBoost

XGBoost is an optimized form of gradient boosting. It adds regularization, efficient histogram-based tree construction, row and feature sampling, and strong computational optimizations.

## PCA

Principal Component Analysis transforms correlated inputs into new, uncorrelated components. Components are ordered by the amount of variance explained. Here PCA retains 95% of input variance and is combined with Random Forest to show its effect on accuracy and efficiency.

## Differences between the boosting methods

- AdaBoost reweights difficult observations.
- Gradient Boosting fits new trees to residual errors.
- XGBoost follows gradient boosting but adds regularization, sampling, and computational improvements.

## Why a global model?

One model is trained across all store-product-family series. Static identifiers and lagged demand allow it to learn both general retail patterns and differences among series. This is simpler to maintain than fitting 1,579 separate models.
