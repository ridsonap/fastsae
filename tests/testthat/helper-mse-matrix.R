# Dense MSE matrix of a fit (small n only): the operator of .mse_operator() applied to I
.mse_matrix <- function(object, n_draws = 500) {
  op <- fastsae:::.mse_operator(object, n_draws = n_draws)
  if (is.null(op)) {
    return(NULL)
  }
  M <- op$mult(diag(length(op$mse)))
  M <- (M + t(M)) / 2
  dimnames(M) <- NULL
  M
}
