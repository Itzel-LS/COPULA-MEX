# SPI-6 and SDI-6, 1970-2018 (R 4.3.3, SPEI 1.8.1).
# Input (not included): spreadsheet with date, monthly precipitation and monthly simulated runoff, January 1970 - December 2018.
# Usage: Rscript spi_sdi_1970_2018.R input.xlsx output.csv
suppressMessages({library(SPEI); library(readxl)})
a <- commandArgs(TRUE); d <- read_excel(a[1]); names(d) <- c("date", "precip", "runoff")
P <- ts(d$precip, start = c(1970, 1), frequency = 12); Q <- ts(d$runoff, start = c(1970, 1), frequency = 12)
s1 <- spi(P, scale = 6, distribution = "Gamma", fit = "ub-pwm", verbose = FALSE)
s2 <- spi(Q, scale = 6, distribution = "Gamma", fit = "ub-pwm", verbose = FALSE)   # SDI: spi() applied to runoff
write.csv(data.frame(Date = format(as.Date(d$date), "%Y-%m"), SPI6 = as.numeric(s1$fitted), SDI6 = as.numeric(s2$fitted)),
          a[2], row.names = FALSE)
