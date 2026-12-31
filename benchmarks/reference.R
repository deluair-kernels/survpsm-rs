# Vectorized base R. Time only refitting/transform and the discounted recurrence.
mode <- commandArgs(TRUE)[1]
n <- 100000L
patients <- read.csv("data/colon.csv")
m <- nrow(patients)
param <- readBin("target/param.bin", "double", 5L, endian="little")
z <- matrix(readBin("target/draws.bin", "double", 2*n, endian="little"), ncol=2, byrow=TRUE)
if (mode=="bootstrap") {
    index <- readBin("target/index.bin", "integer", n*m, size=2, signed=FALSE, endian="little")+1L
    stopifnot(length(index)==n*m)
}
totals <- function(column) colSums(matrix(column[index], nrow=m))
run <- function() {
    if (mode=="bootstrap") {
        x <- 365.25*totals(patients$dfs_event)/totals(patients$dfs_days)
        y <- 365.25*totals(patients$event)/totals(patients$time)
    } else {
        x <- exp(param[1]+param[3]*z[,1])
        y <- exp(param[2]+param[4]*z[,1]+param[5]*z[,2])
    }
    a <- exp(-(pmax(x,y)+log1p(.035))*(1/12))
    b <- exp(-(y+log1p(.035))*(1/12))
    p <- rep(.82-.54,n)
    o <- rep(.54,n)
    s <- rep(.41,n)
    for (j in 1:239) {
        p <- p*a
        o <- o*b
        s <- s+(p+o)
    }
    p <- p*a
    o <- o*b
    (s+.5*(p+o))*(1/12)
}
for (i in 1:10) {
    start <- as.numeric(Sys.time())
    values <- run()
    elapsed <- as.numeric(Sys.time())-start
    cat(sprintf("%.12f %.17g\n", elapsed,sum(values)))
}
writeBin(values,"target/r.bin",endian="little")
