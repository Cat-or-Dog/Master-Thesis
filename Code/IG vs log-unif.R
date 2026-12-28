library(ggplot2)

grid <- exp(seq(log(1e-4), log(10), length.out = 1000))
d_invg <- (1 / grid^2) * dgamma(1 / grid, shape = 1, scale = 1 / 0.005)
d_logu <- 1 / (grid * log(10 / 1e-4))

df <- rbind(
  data.frame(x = grid, density = d_invg, prior = "Inv-Gamma(1, 0.005)"),
  data.frame(x = grid, density = d_logu, prior = "LogUniform(1e-4, 10)")
)

p <- ggplot(df, aes(x = x, y = density, color = prior)) +
  geom_line(linewidth = 1) +
  scale_x_log10() +
  labs(x = expression(tau^2), y = "Density", color = NULL) +
  theme_minimal()

ggsave(
  filename = "priors_comparison.pdf",
  plot     = p,
  width    = 14,       # ~88% of your 160 mm text width
  height   = 9,
  units    = "cm"
)
