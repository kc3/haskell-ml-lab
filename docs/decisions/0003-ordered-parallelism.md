# 3. Restore order after parallel work

**Date:** 2026-12-23

## Context

`stream-etl` should use several cores, but rolling features depend on the order of rows. Workers that finish at different times would produce features that change from run to run.

## Decision

Run only independent work in parallel, and restore the input order before anything that depends on it. One function, `mapOrdered`, does both. The command-line tool uses it twice: for parsing, and for turning features into text.

## Alternatives

- **Give each sensor to one worker.** Features could then be computed in parallel too. But a few busy sensors could leave most workers idle, and results would still need to be put back in order.
- **Use a library with ordered concurrency, such as `streamly`.** This would need less code, but it would hide the part this project is meant to show.

## Consequences

- Output is identical for any number of workers, which makes it easy to test.
- The steps that run on one thread limit the speed. Four workers are about twice as fast as one, and eight are slower than four.
- One slow chunk holds up the results behind it, up to the size of the queue.
