## ----setup, include=FALSE-----------------------------------------------------
knitr::opts_chunk$set(
  collapse = TRUE,
  comment = "#>",
  cache = FALSE,
  fig.width = 9,
  fig.height = 6,
  fig.align = "center",
  fig.retina = 2,
  out.width = "100%",
  error = FALSE,
  warning = FALSE,
  message = FALSE
)

options(
  rmarkdown.html_vignette.check_title = FALSE,
  knitr.kable.NA = ""
)

library(GradBoostR)
library(ggplot2)
set.seed(758)

## ----regression-data----------------------------------------------------------
set.seed(864)

n_reg <- 120L
X_reg <- cbind(
  X1 = rnorm(n_reg),
  X2 = rnorm(n_reg),
  X3 = rnorm(n_reg)
)

y_reg <- (
  2.0 * X_reg[, "X1"] -
  0.5 * X_reg[, "X2"] +
  rnorm(n_reg, sd = 0.7)
)

regression_data <- data.frame(
  X1 = X_reg[, "X1"],
  X2 = X_reg[, "X2"],
  X3 = X_reg[, "X3"],
  Response = y_reg
)

head(regression_data, 8)

## ----regression-data-plot-----------------------------------------------------
ggplot(regression_data, aes(X1, Response)) +
  geom_point(alpha = 0.7, colour = "steelblue") +
  geom_smooth(
    method = "lm",
    formula = y ~ x,
    se = FALSE,
    colour = "firebrick",
    linewidth = 0.8
  ) +
  theme_minimal(base_size = 12) +
  labs(
    title = "Synthetic Regression Data",
    subtitle = "The response contains a strong contribution from X1",
    x = "X1",
    y = "Response"
  )

## ----regression-helpers-------------------------------------------------------
rmse <- function(actual, predicted) {
  sqrt(mean((actual - predicted)^2))
}

scale_train_validation <- function(training_data, validation_data) {
  training_center <- colMeans(training_data)
  training_scale <- apply(training_data, 2, sd)
  training_scale[!is.finite(training_scale) | training_scale == 0] <- 1

  scaled_training <- sweep(training_data, 2, training_center, FUN = "-")
  scaled_training <- sweep(scaled_training, 2, training_scale, FUN = "/")
  scaled_validation <- sweep(validation_data, 2, training_center, FUN = "-")
  scaled_validation <- sweep(scaled_validation, 2, training_scale, FUN = "/")

  list(train = scaled_training, validation = scaled_validation)
}

## ----random-forest-regression-------------------------------------------------
rf_reg_model <- gradboostr_fit(
  X_reg,
  y_reg,
  method = "rf"
)

rf_reg_prediction <- as.vector(
  gradboostr_predict(
    rf_reg_model,
    X_reg,
    type = "response"
  )
)

stopifnot(
  is.numeric(rf_reg_prediction),
  length(rf_reg_prediction) == nrow(X_reg),
  all(is.finite(rf_reg_prediction))
)

rf_reg_rmse <- rmse(y_reg, rf_reg_prediction)
rf_reg_rmse

## ----gradient-boosting-regression---------------------------------------------
gbm_model <- gradboostr_fit(
  X_reg,
  y_reg,
  method = "gbm",
  learning_rate = 0.1,
  n_trees = 50
)

## ----neural-network-regression------------------------------------------------
X_reg_scaled <- scale(X_reg)
set.seed(273)

nn_model <- gradboostr_fit(
  X_reg_scaled,
  y_reg,
  method = "nn",
  hidden = 10,
  epochs = 40,
  learning_rate = 0.01
)

nn_prediction <- gradboostr_predict(
  nn_model,
  X_reg_scaled,
  type = "response"
)

stopifnot(
  inherits(nn_model, "gradboostr_model"),
  identical(nn_model$method, "nn"),
  is.numeric(nn_prediction),
  is.null(dim(nn_prediction)),
  length(nn_prediction) == nrow(X_reg_scaled),
  all(is.finite(nn_prediction))
)

nn_rmse <- rmse(y_reg, nn_prediction)
nn_rmse

## ----gradient-boosting-prediction-validation----------------------------------
gbm_prediction <- as.vector(
  gradboostr_predict(
    gbm_model,
    X_reg,
    type = "response"
  )
)

stopifnot(
  inherits(gbm_model, "gradboostr_model"),
  identical(gbm_model$method, "gbm"),
  is.numeric(gbm_prediction),
  is.null(dim(gbm_prediction)),
  length(gbm_prediction) == nrow(X_reg),
  all(is.finite(gbm_prediction))
)

gbm_prediction_error <- y_reg - gbm_prediction
gbm_absolute_error <- abs(gbm_prediction_error)
gbm_squared_error <- gbm_prediction_error^2

gbm_rmse <- sqrt(mean(gbm_squared_error))
gbm_mae <- mean(gbm_absolute_error)
gbm_mean_error <- mean(gbm_prediction_error)
gbm_median_error <- median(gbm_prediction_error)

gbm_error_summary <- data.frame(
  Metric = c(
    "Mean error",
    "Median error",
    "Mean absolute error",
    "Root mean squared error",
    "Error standard deviation",
    "Minimum error",
    "Maximum error"
  ),
  Value = c(
    gbm_mean_error,
    gbm_median_error,
    gbm_mae,
    gbm_rmse,
    sd(gbm_prediction_error),
    min(gbm_prediction_error),
    max(gbm_prediction_error)
  )
)

knitr::kable(
  gbm_error_summary,
  digits = 4,
  caption = "Gradient boosting training-error diagnostics"
)

## ----gradient-boosting-observed-predicted-diagnostic--------------------------
gbm_diagnostic_data <- data.frame(
  Observed = y_reg,
  Predicted = gbm_prediction,
  Error = gbm_prediction_error
)

ggplot(gbm_diagnostic_data, aes(Observed, Predicted)) +
  geom_point(alpha = 0.7, colour = "darkorange") +
  geom_abline(
    intercept = 0,
    slope = 1,
    colour = "firebrick",
    linetype = "dashed",
    linewidth = 0.8
  ) +
  coord_equal() +
  theme_minimal(base_size = 12) +
  labs(
    title = "Gradient Boosting Observed versus Predicted Values",
    subtitle = paste(
      "Training RMSE =", round(gbm_rmse, 4),
      "| MAE =", round(gbm_mae, 4)
    ),
    x = "Observed",
    y = "Predicted"
  )

## ----gradient-boosting-residual-diagnostic------------------------------------
ggplot(gbm_diagnostic_data, aes(Predicted, Error)) +
  geom_hline(
    yintercept = 0,
    colour = "firebrick",
    linetype = "dashed",
    linewidth = 0.8
  ) +
  geom_point(alpha = 0.7, colour = "darkorange") +
  geom_smooth(
    method = "loess",
    formula = y ~ x,
    se = FALSE,
    colour = "black",
    linewidth = 0.8
  ) +
  theme_minimal(base_size = 12) +
  labs(
    title = "Gradient Boosting Residual Diagnostic",
    subtitle = "The black curve highlights systematic error patterns",
    x = "Predicted",
    y = "Prediction error (observed - predicted)"
  )

## ----gradient-boosting-error-histogram----------------------------------------
ggplot(gbm_diagnostic_data, aes(Error)) +
  geom_histogram(
    bins = 20,
    fill = "darkorange",
    colour = "white",
    alpha = 0.85
  ) +
  geom_vline(
    xintercept = 0,
    colour = "black",
    linetype = "dashed",
    linewidth = 0.9
  ) +
  geom_vline(
    xintercept = gbm_mean_error,
    colour = "firebrick",
    linewidth = 0.9
  ) +
  theme_minimal(base_size = 12) +
  labs(
    title = "Gradient Boosting Prediction-Error Distribution",
    subtitle = paste(
      "Mean error =", round(gbm_mean_error, 4),
      "| Median error =", round(gbm_median_error, 4)
    ),
    x = "Prediction error (observed - predicted)",
    y = "Count"
  )

## ----gradient-boosting-residual-qq--------------------------------------------
ggplot(gbm_diagnostic_data, aes(sample = Error)) +
  stat_qq(alpha = 0.7, colour = "darkorange", size = 1.8) +
  stat_qq_line(
    colour = "firebrick",
    linetype = "dashed",
    linewidth = 0.8
  ) +
  theme_minimal(base_size = 12) +
  labs(
    title = "Gradient Boosting Residual Q-Q Plot",
    subtitle = paste("Residual SD =", round(sd(gbm_prediction_error), 4)),
    x = "Theoretical normal quantiles",
    y = "Observed residual quantiles"
  )

## ----neural-network-observed-predicted----------------------------------------
nn_diagnostic_data <- data.frame(
  Observed = y_reg,
  Predicted = nn_prediction,
  Error = y_reg - nn_prediction
)

ggplot(nn_diagnostic_data, aes(Observed, Predicted)) +
  geom_point(alpha = 0.7, colour = "dodgerblue3") +
  geom_abline(
    intercept = 0,
    slope = 1,
    colour = "firebrick",
    linetype = "dashed",
    linewidth = 0.8
  ) +
  coord_equal() +
  theme_minimal(base_size = 12) +
  labs(
    title = "Neural Network Observed versus Predicted Values",
    subtitle = paste("Training RMSE =", round(nn_rmse, 4)),
    x = "Observed",
    y = "Predicted"
  )

## ----neural-network-residuals-------------------------------------------------
ggplot(nn_diagnostic_data, aes(Predicted, Error)) +
  geom_hline(
    yintercept = 0,
    colour = "firebrick",
    linetype = "dashed",
    linewidth = 0.8
  ) +
  geom_point(alpha = 0.7, colour = "purple4") +
  theme_minimal(base_size = 12) +
  labs(
    title = "Neural Network Residuals",
    x = "Predicted",
    y = "Prediction error (observed - predicted)"
  )

## ----neural-network-prediction-error-histogram--------------------------------
nn_mean_error <- mean(nn_diagnostic_data$Error)
nn_median_error <- median(nn_diagnostic_data$Error)

ggplot(nn_diagnostic_data, aes(Error)) +
  geom_histogram(
    bins = 20,
    fill = "dodgerblue3",
    colour = "white",
    alpha = 0.85
  ) +
  geom_vline(
    xintercept = 0,
    colour = "black",
    linetype = "dashed",
    linewidth = 0.9
  ) +
  geom_vline(
    xintercept = nn_mean_error,
    colour = "firebrick",
    linewidth = 0.9
  ) +
  theme_minimal(base_size = 12) +
  labs(
    title = "Neural Network Prediction-Error Distribution",
    subtitle = paste(
      "Mean error =", round(nn_mean_error, 4),
      "| Median error =", round(nn_median_error, 4)
    ),
    x = "Prediction error (observed - predicted)",
    y = "Count"
  )

## ----neural-network-residual-qq-----------------------------------------------
ggplot(nn_diagnostic_data, aes(sample = Error)) +
  stat_qq(alpha = 0.7, colour = "dodgerblue3", size = 1.8) +
  stat_qq_line(
    colour = "firebrick",
    linetype = "dashed",
    linewidth = 0.8
  ) +
  theme_minimal(base_size = 12) +
  labs(
    title = "Neural Network Residual Q-Q Plot",
    subtitle = paste(
      "Residual mean =", round(mean(nn_diagnostic_data$Error), 4),
      "| Residual SD =", round(sd(nn_diagnostic_data$Error), 4)
    ),
    x = "Theoretical normal quantiles",
    y = "Observed residual quantiles"
  )

## ----regression-error-comparison-data-----------------------------------------
regression_error_comparison <- rbind(
  data.frame(
    Model = "Random forest",
    Observed = y_reg,
    Predicted = rf_reg_prediction
  ),
  data.frame(
    Model = "Gradient boosting",
    Observed = y_reg,
    Predicted = gbm_prediction
  ),
  data.frame(
    Model = "Neural network",
    Observed = y_reg,
    Predicted = nn_prediction
  )
)

regression_error_comparison$Error <- with(
  regression_error_comparison,
  Observed - Predicted
)
regression_error_comparison$AbsoluteError <- abs(regression_error_comparison$Error)
regression_error_comparison$SquaredError <- regression_error_comparison$Error^2

## ----regression-error-comparison-summary--------------------------------------
regression_error_summary <- do.call(
  rbind,
  lapply(
    split(regression_error_comparison, regression_error_comparison$Model),
    function(model_data) {
      data.frame(
        Model = model_data$Model[1],
        MeanError = mean(model_data$Error),
        MedianError = median(model_data$Error),
        MAE = mean(model_data$AbsoluteError),
        RMSE = sqrt(mean(model_data$SquaredError)),
        ErrorSD = sd(model_data$Error)
      )
    }
  )
)

regression_error_summary <- regression_error_summary[
  order(regression_error_summary$RMSE),
  ,
  drop = FALSE
]
row.names(regression_error_summary) <- NULL

knitr::kable(
  regression_error_summary,
  digits = 4,
  caption = "Training-set regression error comparison"
)

## ----regression-error-comparison-histograms-----------------------------------
model_mean_errors <- aggregate(
  Error ~ Model,
  data = regression_error_comparison,
  FUN = mean
)

ggplot(regression_error_comparison, aes(Error)) +
  geom_histogram(
    bins = 20,
    fill = "steelblue",
    colour = "white",
    alpha = 0.85
  ) +
  geom_vline(
    xintercept = 0,
    colour = "black",
    linetype = "dashed",
    linewidth = 0.8
  ) +
  geom_vline(
    data = model_mean_errors,
    aes(xintercept = Error),
    colour = "firebrick",
    linewidth = 0.8
  ) +
  facet_wrap(~ Model, ncol = 1, scales = "fixed") +
  theme_minimal(base_size = 12) +
  labs(
    title = "Training-Set Prediction-Error Distributions",
    subtitle = "Dashed lines mark zero; red lines mark model-specific means",
    x = "Prediction error",
    y = "Count"
  )

## ----regression-absolute-error-boxplot----------------------------------------
ggplot(
  regression_error_comparison,
  aes(
    x = reorder(Model, AbsoluteError, FUN = median),
    y = AbsoluteError,
    fill = Model
  )
) +
  geom_boxplot(
    width = 0.65,
    alpha = 0.8,
    outlier.alpha = 0.65,
    show.legend = FALSE
  ) +
  coord_flip() +
  theme_minimal(base_size = 12) +
  labs(
    title = "Absolute Training Error by Regression Model",
    x = NULL,
    y = "Absolute prediction error"
  )

## ----cross-validation-setup---------------------------------------------------
set.seed(452)
n_folds <- 3L
fold_id <- sample(rep(seq_len(n_folds), length.out = nrow(X_reg)))

stopifnot(
  length(fold_id) == nrow(X_reg),
  length(y_reg) == nrow(X_reg)
)

table(fold_id)

## ----gbm-learning-rate-analysis-----------------------------------------------
gbm_learning_rate_values <- c(0.005, 0.01, 0.05, 0.10, 0.20)

gbm_learning_rate_results <- do.call(
  rbind,
  lapply(seq_along(gbm_learning_rate_values), function(rate_index) {
    current_rate <- gbm_learning_rate_values[rate_index]
    fold_rmse <- numeric(n_folds)

    for (fold in seq_len(n_folds)) {
      training_rows <- fold_id != fold
      validation_rows <- fold_id == fold
      set.seed(4000 + rate_index * 100 + fold)

      model <- gradboostr_fit(
        X_reg[training_rows, , drop = FALSE],
        y_reg[training_rows],
        method = "gbm",
        learning_rate = current_rate,
        n_trees = 50
      )

      prediction <- as.vector(
        gradboostr_predict(
          model,
          X_reg[validation_rows, , drop = FALSE],
          type = "response"
        )
      )

      fold_rmse[fold] <- rmse(y_reg[validation_rows], prediction)
    }

    data.frame(
      Model = "Gradient boosting",
      LearningRate = current_rate,
      MeanRMSE = mean(fold_rmse),
      SDRMSE = sd(fold_rmse)
    )
  })
)

gbm_learning_rate_results <- gbm_learning_rate_results[
  order(gbm_learning_rate_results$MeanRMSE),
]
row.names(gbm_learning_rate_results) <- NULL

knitr::kable(
  gbm_learning_rate_results,
  digits = 4,
  caption = "Gradient boosting learning-rate results"
)

## ----gbm-learning-rate-plot, fig.alt="Cross-validated gradient boosting RMSE across candidate learning rates, with error bars showing variability across folds."----
ggplot(gbm_learning_rate_results, aes(LearningRate, MeanRMSE)) +
  geom_errorbar(
    aes(
      ymin = pmax(MeanRMSE - SDRMSE, 0),
      ymax = MeanRMSE + SDRMSE
    ),
    width = 0.003,
    colour = "grey40"
  ) +
  geom_line(colour = "darkorange", linewidth = 0.8) +
  geom_point(colour = "darkorange", size = 3) +
  scale_x_log10(breaks = sort(gbm_learning_rate_values)) +
  theme_minimal(base_size = 12) +
  labs(
    title = "Gradient Boosting Learning-Rate Analysis",
    x = "Learning rate (log scale)",
    y = "Cross-validated RMSE"
  )

## ----nn-learning-rate-analysis------------------------------------------------
nn_learning_rate_values <- c(0.001, 0.005, 0.01, 0.05, 0.10)

nn_learning_rate_results <- do.call(
  rbind,
  lapply(seq_along(nn_learning_rate_values), function(rate_index) {
    current_rate <- nn_learning_rate_values[rate_index]
    fold_rmse <- numeric(n_folds)

    for (fold in seq_len(n_folds)) {
      training_rows <- fold_id != fold
      validation_rows <- fold_id == fold

      scaled_fold <- scale_train_validation(
        X_reg[training_rows, , drop = FALSE],
        X_reg[validation_rows, , drop = FALSE]
      )

      set.seed(5000 + rate_index * 100 + fold)

      model <- gradboostr_fit(
        scaled_fold$train,
        y_reg[training_rows],
        method = "nn",
        hidden = 10,
        epochs = 50,
        learning_rate = current_rate
      )

      prediction <- as.vector(
        gradboostr_predict(
          model,
          scaled_fold$validation,
          type = "response"
        )
      )

      fold_rmse[fold] <- rmse(y_reg[validation_rows], prediction)
    }

    data.frame(
      Model = "Neural network",
      LearningRate = current_rate,
      MeanRMSE = mean(fold_rmse),
      SDRMSE = sd(fold_rmse)
    )
  })
)

nn_learning_rate_results <- nn_learning_rate_results[
  order(nn_learning_rate_results$MeanRMSE),
]
row.names(nn_learning_rate_results) <- NULL

knitr::kable(
  nn_learning_rate_results,
  digits = 4,
  caption = "Neural-network learning-rate results"
)

## ----nn-learning-rate-plot, fig.alt="Cross-validated neural network RMSE across candidate learning rates, with error bars showing variability across folds."----
ggplot(nn_learning_rate_results, aes(LearningRate, MeanRMSE)) +
  geom_errorbar(
    aes(
      ymin = pmax(MeanRMSE - SDRMSE, 0),
      ymax = MeanRMSE + SDRMSE
    ),
    width = 0.002,
    colour = "grey40"
  ) +
  geom_line(colour = "dodgerblue3", linewidth = 0.8) +
  geom_point(colour = "dodgerblue3", size = 3) +
  scale_x_log10(breaks = sort(nn_learning_rate_values)) +
  theme_minimal(base_size = 12) +
  labs(
    title = "Neural Network Learning-Rate Analysis",
    x = "Learning rate (log scale)",
    y = "Cross-validated RMSE"
  )

## ----gradient-boosting-grid---------------------------------------------------
gbm_parameter_grid <- expand.grid(
  LearningRate = c(0.01, 0.05, 0.10),
  Trees = c(25, 50),
  KEEP.OUT.ATTRS = FALSE,
  stringsAsFactors = FALSE
)

gbm_cv_results <- do.call(
  rbind,
  lapply(seq_len(nrow(gbm_parameter_grid)), function(parameter_index) {
    parameters <- gbm_parameter_grid[parameter_index, , drop = FALSE]
    fold_rmse <- numeric(n_folds)

    for (fold in seq_len(n_folds)) {
      training_rows <- fold_id != fold
      validation_rows <- fold_id == fold
      set.seed(1000 + parameter_index * 100 + fold)

      model <- gradboostr_fit(
        X_reg[training_rows, , drop = FALSE],
        y_reg[training_rows],
        method = "gbm",
        learning_rate = as.numeric(parameters$LearningRate[[1]]),
        n_trees = as.integer(parameters$Trees[[1]])
      )

      prediction <- as.vector(
        gradboostr_predict(
          model,
          X_reg[validation_rows, , drop = FALSE],
          type = "response"
        )
      )

      fold_rmse[fold] <- rmse(y_reg[validation_rows], prediction)
    }

    data.frame(
      LearningRate = as.numeric(parameters$LearningRate[[1]]),
      Trees = as.integer(parameters$Trees[[1]]),
      MeanRMSE = mean(fold_rmse),
      SDRMSE = sd(fold_rmse)
    )
  })
)

gbm_cv_results <- gbm_cv_results[
  order(gbm_cv_results$MeanRMSE),
  ,
  drop = FALSE
]
row.names(gbm_cv_results) <- NULL
best_gbm_parameters <- gbm_cv_results[1, , drop = FALSE]

knitr::kable(
  gbm_cv_results,
  digits = 4,
  caption = "Gradient boosting grid-search results"
)

## ----neural-network-grid------------------------------------------------------
nn_parameter_grid <- expand.grid(
  HiddenUnits = c(5, 10),
  Epochs = c(25, 50),
  LearningRate = c(0.01, 0.05),
  KEEP.OUT.ATTRS = FALSE,
  stringsAsFactors = FALSE
)

nn_cv_results <- do.call(
  rbind,
  lapply(seq_len(nrow(nn_parameter_grid)), function(parameter_index) {
    parameters <- nn_parameter_grid[parameter_index, , drop = FALSE]
    fold_rmse <- numeric(n_folds)

    for (fold in seq_len(n_folds)) {
      training_rows <- fold_id != fold
      validation_rows <- fold_id == fold

      scaled_fold <- scale_train_validation(
        X_reg[training_rows, , drop = FALSE],
        X_reg[validation_rows, , drop = FALSE]
      )

      set.seed(3000 + parameter_index * 100 + fold)

      model <- gradboostr_fit(
        scaled_fold$train,
        y_reg[training_rows],
        method = "nn",
        hidden = as.integer(parameters$HiddenUnits[[1]]),
        epochs = as.integer(parameters$Epochs[[1]]),
        learning_rate = as.numeric(parameters$LearningRate[[1]])
      )

      prediction <- as.vector(
        gradboostr_predict(
          model,
          scaled_fold$validation,
          type = "response"
        )
      )

      fold_rmse[fold] <- rmse(y_reg[validation_rows], prediction)
    }

    data.frame(
      HiddenUnits = as.integer(parameters$HiddenUnits[[1]]),
      Epochs = as.integer(parameters$Epochs[[1]]),
      LearningRate = as.numeric(parameters$LearningRate[[1]]),
      MeanRMSE = mean(fold_rmse),
      SDRMSE = sd(fold_rmse)
    )
  })
)

nn_cv_results <- nn_cv_results[
  order(nn_cv_results$MeanRMSE),
  ,
  drop = FALSE
]
row.names(nn_cv_results) <- NULL
best_nn_parameters <- nn_cv_results[1, , drop = FALSE]

knitr::kable(
  nn_cv_results,
  digits = 4,
  caption = "Neural-network grid-search results"
)

## ----neural-network-grid-heatmap----------------------------------------------
nn_heatmap_data <- nn_cv_results
nn_heatmap_data$Epochs <- factor(nn_heatmap_data$Epochs)
rate_levels <- sort(unique(nn_heatmap_data$LearningRate))
nn_heatmap_data$RateLabel <- factor(
  nn_heatmap_data$LearningRate,
  levels = rate_levels,
  labels = paste("Learning rate =", rate_levels)
)

ggplot(nn_heatmap_data, aes(HiddenUnits, Epochs, fill = MeanRMSE)) +
  geom_tile(colour = "white", linewidth = 0.7) +
  geom_text(aes(label = sprintf("%.3f", MeanRMSE)), size = 3.5) +
  facet_wrap(~ RateLabel) +
  scale_fill_viridis_c(option = "C", direction = -1) +
  theme_minimal(base_size = 12) +
  theme(panel.grid = element_blank()) +
  labs(
    title = "Neural Network Cross-Validated Grid Search",
    x = "Hidden units",
    y = "Epochs",
    fill = "CV RMSE"
  )

## ----expanded-neural-network-grid---------------------------------------------
hidden_grid <- c(5, 10, 20)
epochs_grid <- c(40, 80)
learning_rate_grid <- c(0.10, 0.05, 0.01)

expanded_nn_grid <- expand.grid(
  HiddenUnits = hidden_grid,
  Epochs = epochs_grid,
  LearningRate = learning_rate_grid,
  KEEP.OUT.ATTRS = FALSE,
  stringsAsFactors = FALSE
)

## ----expanded-neural-network-grid-fit-----------------------------------------
expanded_nn_results <- lapply(seq_len(nrow(expanded_nn_grid)), function(i) {
  hidden_units <- expanded_nn_grid$HiddenUnits[i]
  epochs <- expanded_nn_grid$Epochs[i]
  learning_rate <- expanded_nn_grid$LearningRate[i]
  set.seed(6000 + i)

  model <- gradboostr_fit(
    X_reg_scaled,
    y_reg,
    method = "nn",
    hidden = hidden_units,
    epochs = epochs,
    learning_rate = learning_rate
  )

  prediction <- gradboostr_predict(
    model,
    X_reg_scaled,
    type = "response"
  )

  data.frame(
    HiddenUnits = hidden_units,
    Epochs = epochs,
    LearningRate = learning_rate,
    RMSE = rmse(y_reg, prediction)
  )
})

expanded_nn_results <- do.call(rbind, expanded_nn_results)
expanded_nn_results <- expanded_nn_results[
  order(expanded_nn_results$RMSE),
  ,
  drop = FALSE
]
row.names(expanded_nn_results) <- NULL

knitr::kable(
  expanded_nn_results,
  digits = 4,
  caption = "Expanded neural-network training grid"
)

## ----expanded-neural-network-grid-best----------------------------------------
lowest_training_rmse <- expanded_nn_results[1, , drop = FALSE]

knitr::kable(
  lowest_training_rmse,
  digits = 4,
  caption = "Configuration with the lowest expanded-grid training RMSE"
)

## ----expanded-neural-network-grid-heatmap-------------------------------------
expanded_nn_plot_data <- expanded_nn_results
expanded_nn_plot_data$Epochs <- factor(expanded_nn_plot_data$Epochs)
expanded_rate_levels <- sort(unique(expanded_nn_plot_data$LearningRate))
expanded_nn_plot_data$RateLabel <- factor(
  expanded_nn_plot_data$LearningRate,
  levels = expanded_rate_levels,
  labels = paste("Learning rate =", expanded_rate_levels)
)

ggplot(expanded_nn_plot_data, aes(HiddenUnits, Epochs, fill = RMSE)) +
  geom_tile(colour = "grey70", linewidth = 0.7) +
  geom_text(aes(label = sprintf("%.3f", RMSE)), size = 3.5) +
  facet_wrap(~ RateLabel) +
  scale_x_continuous(breaks = hidden_grid) +
  scale_fill_viridis_c(option = "C", direction = -1) +
  theme_minimal(base_size = 12) +
  theme(panel.grid = element_blank()) +
  labs(
    title = "Expanded Neural Network Grid",
    subtitle = "Training RMSE by hidden units, epochs, and learning rate",
    x = "Hidden units",
    y = "Epochs",
    fill = "RMSE"
  )

## ----selected-regression-models-----------------------------------------------
selection_summary <- data.frame(
  Model = c("Gradient boosting", "Neural network"),
  MeanRMSE = c(
    best_gbm_parameters$MeanRMSE,
    best_nn_parameters$MeanRMSE
  ),
  SDRMSE = c(
    best_gbm_parameters$SDRMSE,
    best_nn_parameters$SDRMSE
  )
)

knitr::kable(
  selection_summary,
  digits = 4,
  caption = "Selected cross-validated regression configurations"
)

## ----cross-validated-selected-values------------------------------------------
selected_gbm_learning_rate <- as.numeric(
  best_gbm_parameters$LearningRate[[1]]
)
selected_gbm_trees <- as.integer(
  best_gbm_parameters$Trees[[1]]
)
selected_nn_hidden <- as.integer(
  best_nn_parameters$HiddenUnits[[1]]
)
selected_nn_epochs <- as.integer(
  best_nn_parameters$Epochs[[1]]
)
selected_nn_learning_rate <- as.numeric(
  best_nn_parameters$LearningRate[[1]]
)

cv_prediction_results <- vector(
  mode = "list",
  length = n_folds * 2L
)
result_index <- 1L

## ----cross-validated-model-predictions----------------------------------------
for (fold in seq_len(n_folds)) {
  training_rows <- fold_id != fold
  validation_rows <- fold_id == fold

  X_training <- X_reg[training_rows, , drop = FALSE]
  y_training <- y_reg[training_rows]
  X_validation <- X_reg[validation_rows, , drop = FALSE]
  y_validation <- y_reg[validation_rows]

  set.seed(7000 + fold)
  cv_rf_model <- gradboostr_fit(
    X_training,
    y_training,
    method = "rf"
  )
  cv_rf_prediction <- as.vector(
    gradboostr_predict(
      cv_rf_model,
      X_validation,
      type = "response"
    )
  )
  cv_prediction_results[[result_index]] <- data.frame(
    Observation = which(validation_rows),
    Fold = fold,
    Model = "Random forest",
    Observed = y_validation,
    Predicted = cv_rf_prediction
  )
  result_index <- result_index + 1L

  set.seed(7100 + fold)
  cv_gbm_model <- gradboostr_fit(
    X_training,
    y_training,
    method = "gbm",
    learning_rate = selected_gbm_learning_rate,
    n_trees = selected_gbm_trees
  )
  cv_gbm_prediction <- as.vector(
    gradboostr_predict(
      cv_gbm_model,
      X_validation,
      type = "response"
    )
  )
  cv_prediction_results[[result_index]] <- data.frame(
    Observation = which(validation_rows),
    Fold = fold,
    Model = "Gradient boosting",
    Observed = y_validation,
    Predicted = cv_gbm_prediction
  )
  result_index <- result_index + 1L

  scaled_fold <- scale_train_validation(X_training, X_validation)
  set.seed(7200 + fold)
  cv_nn_model <- gradboostr_fit(
    scaled_fold$train,
    y_training,
    method = "nn",
    hidden = selected_nn_hidden,
    epochs = selected_nn_epochs,
    learning_rate = selected_nn_learning_rate
  )
  cv_nn_prediction <- as.vector(
    gradboostr_predict(
      cv_nn_model,
      scaled_fold$validation,
      type = "response"
    )
  )
  cv_prediction_results[[result_index]] <- data.frame(
    Observation = which(validation_rows),
    Fold = fold,
    Model = "Neural network",
    Observed = y_validation,
    Predicted = cv_nn_prediction
  )
  result_index <- result_index + 1L
}

cross_validated_predictions <- do.call(rbind, cv_prediction_results)
row.names(cross_validated_predictions) <- NULL
cross_validated_predictions$Error <- with(
  cross_validated_predictions,
  Observed - Predicted
)
cross_validated_predictions$AbsoluteError <- abs(
  cross_validated_predictions$Error
)
cross_validated_predictions$SquaredError <- (
  cross_validated_predictions$Error^2
)

stopifnot(
  nrow(cross_validated_predictions) == 3L * nrow(X_reg),
  all(table(cross_validated_predictions$Model) == nrow(X_reg)),
  all(is.finite(cross_validated_predictions$Error))
)

## ----cross-validated-error-summary--------------------------------------------
cross_validated_error_summary <- do.call(
  rbind,
  lapply(
    split(cross_validated_predictions, cross_validated_predictions$Model),
    function(model_data) {
      fold_rmse <- vapply(
        split(model_data, model_data$Fold),
        function(fold_data) sqrt(mean(fold_data$SquaredError)),
        numeric(1)
      )
      fold_mae <- vapply(
        split(model_data, model_data$Fold),
        function(fold_data) mean(fold_data$AbsoluteError),
        numeric(1)
      )

      data.frame(
        Model = model_data$Model[1],
        MeanError = mean(model_data$Error),
        MedianError = median(model_data$Error),
        MAE = mean(model_data$AbsoluteError),
        RMSE = sqrt(mean(model_data$SquaredError)),
        FoldMeanMAE = mean(fold_mae),
        FoldSDMAE = sd(fold_mae),
        FoldMeanRMSE = mean(fold_rmse),
        FoldSDRMSE = sd(fold_rmse)
      )
    }
  )
)

cross_validated_error_summary <- cross_validated_error_summary[
  order(cross_validated_error_summary$RMSE),
  ,
  drop = FALSE
]
row.names(cross_validated_error_summary) <- NULL

knitr::kable(
  cross_validated_error_summary,
  digits = 4,
  caption = paste(n_folds, "fold out-of-fold regression error comparison")
)

## ----cross-validated-error-metric-plot----------------------------------------
cross_validated_metrics_long <- rbind(
  data.frame(
    Model = cross_validated_error_summary$Model,
    Metric = "MAE",
    Value = cross_validated_error_summary$MAE
  ),
  data.frame(
    Model = cross_validated_error_summary$Model,
    Metric = "RMSE",
    Value = cross_validated_error_summary$RMSE
  )
)

ggplot(
  cross_validated_metrics_long,
  aes(x = reorder(Model, Value), y = Value, fill = Metric)
) +
  geom_col(position = "dodge", width = 0.7) +
  coord_flip() +
  theme_minimal(base_size = 12) +
  labs(
    title = "Out-of-Fold Regression Error Comparison",
    subtitle = paste("Metrics calculated from", n_folds, "fold predictions"),
    x = NULL,
    y = "Prediction error",
    fill = "Metric"
  )

## ----cross-validated-error-histograms-----------------------------------------
cv_model_mean_errors <- aggregate(
  Error ~ Model,
  data = cross_validated_predictions,
  FUN = mean
)

ggplot(cross_validated_predictions, aes(Error)) +
  geom_histogram(
    bins = 20,
    fill = "steelblue",
    colour = "white",
    alpha = 0.85
  ) +
  geom_vline(
    xintercept = 0,
    colour = "black",
    linetype = "dashed",
    linewidth = 0.8
  ) +
  geom_vline(
    data = cv_model_mean_errors,
    aes(xintercept = Error),
    colour = "firebrick",
    linewidth = 0.8
  ) +
  facet_wrap(~ Model, ncol = 1, scales = "fixed") +
  theme_minimal(base_size = 12) +
  labs(
    title = "Out-of-Fold Prediction-Error Distributions",
    subtitle = "Dashed lines mark zero; red lines mark model-specific means",
    x = "Out-of-fold prediction error",
    y = "Count"
  )

## ----cross-validated-absolute-error-boxplot-----------------------------------
ggplot(
  cross_validated_predictions,
  aes(
    x = reorder(Model, AbsoluteError, FUN = median),
    y = AbsoluteError,
    fill = Model
  )
) +
  geom_boxplot(
    width = 0.65,
    alpha = 0.8,
    outlier.alpha = 0.65,
    show.legend = FALSE
  ) +
  coord_flip() +
  theme_minimal(base_size = 12) +
  labs(
    title = "Absolute Out-of-Fold Prediction Error",
    x = NULL,
    y = "Absolute out-of-fold error"
  )

## ----cross-validated-observed-predicted-plot----------------------------------
ggplot(cross_validated_predictions, aes(Observed, Predicted)) +
  geom_point(alpha = 0.65, colour = "steelblue") +
  geom_abline(
    intercept = 0,
    slope = 1,
    colour = "firebrick",
    linetype = "dashed",
    linewidth = 0.8
  ) +
  facet_wrap(~ Model) +
  coord_equal() +
  theme_minimal(base_size = 12) +
  labs(
    title = "Out-of-Fold Predictions by Regression Model",
    subtitle = "The dashed line represents perfect agreement",
    x = "Observed",
    y = "Out-of-fold prediction"
  )

## ----decision-stump-----------------------------------------------------------
set.seed(623)
n_stump <- 200L
X_stump <- cbind(
  X1 = rnorm(n_stump),
  X2 = rnorm(n_stump),
  X3 = rnorm(n_stump)
)
y_stump <- ifelse(
  X_stump[, "X1"] > 0,
  3 + X_stump[, "X2"],
  -3 + X_stump[, "X2"]
) + rnorm(n_stump, sd = 0.4)

stump_model <- fit_stump(X_stump, y_stump)

predict_stump <- function(X, model) {
  feature <- model$feature + 1L
  ifelse(
    X[, feature] <= model$threshold,
    model$left_val,
    model$right_val
  )
}

stump_prediction <- predict_stump(X_stump, stump_model)
stump_rmse <- rmse(y_stump, stump_prediction)

stump_summary <- data.frame(
  FeatureIndex = stump_model$feature + 1L,
  Threshold = stump_model$threshold,
  LeftValue = stump_model$left_val,
  RightValue = stump_model$right_val,
  TrainingRMSE = stump_rmse
)

knitr::kable(
  stump_summary,
  digits = 4,
  caption = "Fitted decision-stump parameters"
)

## ----classification-helpers---------------------------------------------------
classification_metrics <- function(actual, predicted) {
  actual <- as.integer(actual)
  predicted <- as.integer(predicted)

  tp <- sum(actual == 1 & predicted == 1)
  tn <- sum(actual == 0 & predicted == 0)
  fp <- sum(actual == 0 & predicted == 1)
  fn <- sum(actual == 1 & predicted == 0)

  precision <- tp / max(1, tp + fp)
  recall <- tp / max(1, tp + fn)

  data.frame(
    Accuracy = (tp + tn) / length(actual),
    Precision = precision,
    Recall = recall,
    Specificity = tn / max(1, tn + fp),
    F1 = if (precision + recall == 0) {
      0
    } else {
      2 * precision * recall / (precision + recall)
    }
  )
}

roc_curve_data <- function(actual, probability) {
  thresholds <- sort(unique(c(Inf, probability, -Inf)), decreasing = TRUE)

  points <- lapply(thresholds, function(threshold) {
    predicted <- as.integer(probability >= threshold)
    tp <- sum(actual == 1 & predicted == 1)
    tn <- sum(actual == 0 & predicted == 0)
    fp <- sum(actual == 0 & predicted == 1)
    fn <- sum(actual == 1 & predicted == 0)

    data.frame(
      Threshold = threshold,
      TPR = tp / max(1, tp + fn),
      FPR = fp / max(1, fp + tn)
    )
  })

  result <- do.call(rbind, points)
  result[order(result$FPR, result$TPR), ]
}

auc_from_roc <- function(roc_data) {
  roc_data <- roc_data[order(roc_data$FPR, roc_data$TPR), ]
  sum(
    diff(roc_data$FPR) *
      (head(roc_data$TPR, -1) + tail(roc_data$TPR, -1)) / 2
  )
}

confusion_plot_data <- function(actual, predicted) {
  as.data.frame(
    table(
      Observed = factor(actual, levels = c(0, 1)),
      Predicted = factor(predicted, levels = c(0, 1))
    )
  )
}

## ----linear-classification-data-----------------------------------------------
set.seed(738)
n_linear <- 500L
X_linear <- cbind(
  X1 = rnorm(n_linear),
  X2 = rnorm(n_linear)
)
linear_score <- (
  1.25 * X_linear[, "X1"] -
  0.85 * X_linear[, "X2"] +
  rnorm(n_linear, sd = 0.45)
)
y_linear <- ifelse(linear_score > 0, 1, 0)
linear_train_rows <- sample(seq_len(n_linear), floor(0.70 * n_linear))
linear_test_rows <- setdiff(seq_len(n_linear), linear_train_rows)

## ----linear-classification-fit------------------------------------------------
linear_forest <- rf_class_fit_fast(
  X_linear[linear_train_rows, , drop = FALSE],
  y_linear[linear_train_rows],
  n_trees = 50,
  max_depth = 6
)
linear_probability <- as.vector(
  GradBoostR::rf_class_predict_prob_fast(
    X_linear[linear_test_rows, , drop = FALSE],
    linear_forest
  )
)
linear_prediction <- as.integer(linear_probability >= 0.5)
linear_metrics <- classification_metrics(
  y_linear[linear_test_rows],
  linear_prediction
)
linear_metrics

## ----linear-confusion-matrix-plot---------------------------------------------
linear_confusion <- confusion_plot_data(
  y_linear[linear_test_rows],
  linear_prediction
)

ggplot(linear_confusion, aes(Predicted, Observed, fill = Freq)) +
  geom_tile(colour = "white", linewidth = 0.8) +
  geom_text(aes(label = Freq), size = 5) +
  scale_fill_viridis_c(option = "C") +
  coord_equal() +
  theme_minimal(base_size = 12) +
  theme(panel.grid = element_blank()) +
  labs(
    title = "Linear Classification Confusion Matrix",
    x = "Predicted class",
    y = "Observed class",
    fill = "Count"
  )

## ----linear-roc-plot----------------------------------------------------------
linear_roc <- roc_curve_data(
  y_linear[linear_test_rows],
  linear_probability
)
linear_auc <- auc_from_roc(linear_roc)

ggplot(linear_roc, aes(FPR, TPR)) +
  geom_line(colour = "darkgreen", linewidth = 1) +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed",
    colour = "grey50"
  ) +
  coord_equal() +
  theme_minimal(base_size = 12) +
  labs(
    title = "Linear Classification ROC Curve",
    subtitle = paste("Held-out AUC =", round(linear_auc, 4)),
    x = "False positive rate",
    y = "True positive rate"
  )

## ----nonlinear-classification-data--------------------------------------------
set.seed(353)
n_class <- 250L
X_class <- cbind(
  X1 = rnorm(n_class),
  X2 = rnorm(n_class)
)
y_class <- ifelse(
  X_class[, "X1"]^2 + X_class[, "X2"]^2 > 1,
  1,
  0
)
nonlinear_train_rows <- sample(seq_len(n_class), floor(0.70 * n_class))
nonlinear_test_rows <- setdiff(seq_len(n_class), nonlinear_train_rows)
classification_data <- data.frame(
  X1 = X_class[, "X1"],
  X2 = X_class[, "X2"],
  Class = factor(
    y_class,
    levels = c(0, 1),
    labels = c("Inside", "Outside")
  ),
  Partition = ifelse(
    seq_len(n_class) %in% nonlinear_train_rows,
    "Training",
    "Test"
  )
)

## ----nonlinear-classification-data-plot---------------------------------------
ggplot(
  classification_data,
  aes(X1, X2, colour = Class, shape = Partition)
) +
  geom_point(alpha = 0.72) +
  scale_colour_manual(
    values = c("Inside" = "#2166AC", "Outside" = "#B2182B")
  ) +
  coord_equal() +
  theme_minimal(base_size = 12) +
  labs(
    title = "Nonlinear Binary Classification Data",
    subtitle = "The true class boundary is approximately circular"
  )

## ----nonlinear-classification-fit---------------------------------------------
nonlinear_forest <- rf_class_fit_fast(
  X_class[nonlinear_train_rows, , drop = FALSE],
  y_class[nonlinear_train_rows],
  n_trees = 50,
  max_depth = 6
)
nonlinear_probability <- as.vector(
  GradBoostR::rf_class_predict_prob_fast(
    X_class[nonlinear_test_rows, , drop = FALSE],
    nonlinear_forest
  )
)
nonlinear_prediction <- as.integer(nonlinear_probability >= 0.5)
nonlinear_metrics <- classification_metrics(
  y_class[nonlinear_test_rows],
  nonlinear_prediction
)
nonlinear_metrics

## ----nonlinear-confusion-matrix-plot------------------------------------------
nonlinear_confusion <- confusion_plot_data(
  y_class[nonlinear_test_rows],
  nonlinear_prediction
)

ggplot(nonlinear_confusion, aes(Predicted, Observed, fill = Freq)) +
  geom_tile(colour = "white", linewidth = 0.8) +
  geom_text(aes(label = Freq), size = 5) +
  scale_fill_viridis_c(option = "C") +
  coord_equal() +
  theme_minimal(base_size = 12) +
  theme(panel.grid = element_blank()) +
  labs(
    title = "Nonlinear Classification Confusion Matrix",
    x = "Predicted class",
    y = "Observed class",
    fill = "Count"
  )

## ----nonlinear-roc-plot-------------------------------------------------------
nonlinear_roc <- roc_curve_data(
  y_class[nonlinear_test_rows],
  nonlinear_probability
)
nonlinear_auc <- auc_from_roc(nonlinear_roc)

ggplot(nonlinear_roc, aes(FPR, TPR)) +
  geom_line(colour = "dodgerblue3", linewidth = 1) +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed",
    colour = "grey50"
  ) +
  coord_equal() +
  theme_minimal(base_size = 12) +
  labs(
    title = "Nonlinear Classification ROC Curve",
    subtitle = paste("Held-out AUC =", round(nonlinear_auc, 4)),
    x = "False positive rate",
    y = "True positive rate"
  )

## ----random-forest-decision-boundary-grid-------------------------------------
x1_sequence <- seq(
  min(X_class[, "X1"]),
  max(X_class[, "X1"]),
  length.out = 100
)
x2_sequence <- seq(
  min(X_class[, "X2"]),
  max(X_class[, "X2"]),
  length.out = 100
)
decision_boundary_grid <- expand.grid(
  X1 = x1_sequence,
  X2 = x2_sequence
)
decision_boundary_matrix <- as.matrix(
  decision_boundary_grid[, c("X1", "X2")]
)

decision_boundary_grid$PredictedClass <- as.vector(
  GradBoostR::rf_class_predict_fast(
    decision_boundary_matrix,
    nonlinear_forest
  )
)
decision_boundary_grid$Probability <- as.vector(
  GradBoostR::rf_class_predict_prob_fast(
    decision_boundary_matrix,
    nonlinear_forest
  )
)
decision_boundary_grid$PredictedClass <- factor(
  decision_boundary_grid$PredictedClass,
  levels = c(0, 1),
  labels = c("Inside", "Outside")
)

decision_boundary_points <- data.frame(
  X1 = X_class[, "X1"],
  X2 = X_class[, "X2"],
  TrueClass = factor(
    y_class,
    levels = c(0, 1),
    labels = c("Inside", "Outside")
  ),
  Partition = ifelse(
    seq_len(nrow(X_class)) %in% nonlinear_train_rows,
    "Training",
    "Test"
  )
)

## ----random-forest-decision-boundary-plot-------------------------------------
ggplot() +
  geom_raster(
    data = decision_boundary_grid,
    aes(X1, X2, fill = PredictedClass),
    alpha = 0.55,
    interpolate = FALSE
  ) +
  geom_contour(
    data = decision_boundary_grid,
    aes(X1, X2, z = Probability),
    breaks = 0.5,
    colour = "black",
    linewidth = 0.9
  ) +
  geom_point(
    data = decision_boundary_points,
    aes(X1, X2, colour = TrueClass, shape = Partition),
    inherit.aes = FALSE,
    alpha = 0.8,
    size = 1.5
  ) +
  scale_fill_manual(
    values = c("Inside" = "#92C5DE", "Outside" = "#F4A582")
  ) +
  scale_colour_manual(
    values = c("Inside" = "#2166AC", "Outside" = "#B2182B")
  ) +
  coord_equal() +
  theme_minimal(base_size = 12) +
  labs(
    title = "Random Forest Decision Regions",
    subtitle = "The black line shows P(Class = 1) = 0.5",
    fill = "Predicted class",
    colour = "True class",
    shape = "Partition"
  )

## ----classification-surface-model---------------------------------------------
classification_surface_forest <- rf_class_fit_fast(
  X_class,
  y_class,
  n_trees = 50,
  max_depth = 6
)
classification_grid <- expand.grid(
  X1 = seq(
    min(classification_data$X1),
    max(classification_data$X1),
    length.out = 150
  ),
  X2 = seq(
    min(classification_data$X2),
    max(classification_data$X2),
    length.out = 150
  )
)
classification_grid$Probability <- as.vector(
  GradBoostR::rf_class_predict_prob_fast(
    as.matrix(classification_grid[, c("X1", "X2")]),
    classification_surface_forest
  )
)

## ----classification-probability-surface---------------------------------------
ggplot() +
  geom_raster(
    data = classification_grid,
    aes(X1, X2, fill = Probability),
    interpolate = FALSE
  ) +
  geom_contour(
    data = classification_grid,
    aes(X1, X2, z = Probability),
    breaks = c(0.1, 0.3, 0.5, 0.7, 0.9),
    colour = "white",
    linewidth = 0.45
  ) +
  geom_contour(
    data = classification_grid,
    aes(X1, X2, z = Probability),
    breaks = 0.5,
    colour = "black",
    linewidth = 0.9
  ) +
  geom_point(
    data = classification_data,
    aes(X1, X2, colour = Class),
    alpha = 0.65,
    size = 1.3
  ) +
  scale_fill_viridis_c(limits = c(0, 1), name = "P(Class = 1)") +
  scale_colour_manual(
    values = c("Inside" = "#2166AC", "Outside" = "#B2182B")
  ) +
  coord_equal() +
  theme_minimal(base_size = 12) +
  labs(
    title = "GradBoostR Classification Probability Surface",
    subtitle = "The black contour is the P(Class = 1) = 0.5 boundary"
  )

## ----classification-comparison------------------------------------------------
classification_comparison <- rbind(
  data.frame(
    Example = "Linear boundary",
    linear_metrics,
    AUC = linear_auc
  ),
  data.frame(
    Example = "Circular boundary",
    nonlinear_metrics,
    AUC = nonlinear_auc
  )
)

knitr::kable(
  classification_comparison,
  digits = 4,
  caption = "Held-out classification performance"
)

