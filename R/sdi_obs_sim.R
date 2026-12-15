# SDI-6 from observed and simulated runoff at gauge 12415, 1949-1985 (R 4.3.3, SPEI 1.8.1).
# Input (not included): spreadsheet with date, month, observed and simulated monthly runoff.
# Usage: Rscript sdi_obs_sim.R input.xlsx output.csv
suppressMessages({library(SPEI); library(readxl)})
a <- commandArgs(TRUE); d <- read_excel(a[1]); names(d) <- c("date", "month", "obs", "sim")
qo <- ts(d$obs, start = c(1949, 1), frequency = 12); qs <- ts(d$sim, start = c(1949, 1), frequency = 12)
fo <- spi(qo, scale = 6, distribution = "Gamma", fit = "ub-pwm", verbose = FALSE)
fs <- spi(qs, scale = 6, distribution = "Gamma", fit = "ub-pwm", verbose = FALSE)
write.csv(data.frame(Date = format(as.Date(d$date), "%Y-%m"), SDI_obs = as.numeric(fo$fitted), SDI_sim = as.numeric(fs$fitted)),
          a[2], row.names = FALSE)
