# Run from the repository root with survival 3.8-12.
library(survival)
rec <- subset(colon, etype == 1)
os <- subset(colon, etype == 2)
stopifnot(!anyDuplicated(os$id), identical(rec$id, os$id),
          all(rec$time <= os$time), all(rec$status == 1 | rec$time == os$time))
# Death without recorded recurrence is also a composite endpoint event.
d <- data.frame(id=os$id, arm=os$rx, age=os$age, sex=os$sex,
                dfs_days=rec$time, dfs_event=as.integer(rec$status | os$status),
                time=os$time, event=os$status)
write.csv(d, "data/colon.csv", row.names=FALSE, quote=FALSE)
