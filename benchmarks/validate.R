# Independent endpoint and MLE checks, outside all timing regions.
library(survival)
d <- read.csv("data/colon.csv")
km <- summary(survfit(Surv(time,event)~1, data=d), times=5*365.25)
fit <- survreg(Surv(time,event)~1, data=d, dist="weibull",
               control=survreg.control(rel.tolerance=1e-14))
cat(as.character(packageVersion("survival")),
    sprintf("%.17g", c(km$surv, km$std.err, km$n.risk, coef(fit),
                      -log(fit$scale), fit$loglik[2])))
