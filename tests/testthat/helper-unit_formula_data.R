# Population of 15 domains x 40 units with a skewed covariate and a factor whose shares
# differ between domains; 8 units per domain are sampled, none in the last domain
unit_formula_data <- function(seed = 21) {
  set.seed(seed)
  D <- 15
  N <- 40
  dom <- rep(seq_len(D), each = N)
  pop <- data.frame(dom = dom, x = exp(rnorm(D * N, rnorm(D, 0, 0.4)[dom], 0.8)))
  pop$g <- factor(ifelse(runif(D * N) < runif(D, 0.1, 0.9)[dom], "b", "a"))
  pop$z <- (1 + dom %% 4)
  pop$lx <- log(pop$x)
  pop$gb <- as.numeric(pop$g == "b")
  pop$y <- 3 + 2 * pop$lx + 4 * pop$gb + rnorm(D, 0, 0.5)[dom] + rnorm(D * N, 0, 0.8)
  pop$N <- N
  smp <- pop[(seq_len(D * N) - 1) %% N < 8 & dom < D, ]
  means <- stats::aggregate(cbind(x, lx, gb, z, N) ~ dom, pop, mean)
  list(sample = smp, pop = pop, means = means, truth = as.numeric(tapply(pop$y, dom, mean)))
}
