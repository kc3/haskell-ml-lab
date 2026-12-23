# stream-etl

Turns raw sensor data into rolling features, using several cores and a fixed amount of memory.

## The idea

```text
read bytes → split into lines → parse in parallel → restore order → rolling features
```

Rolling features depend on the order of rows, so parallel work must not change it. Here, only parsing runs in parallel, and results are put back in order before features are computed. The output is the same for any number of workers.

Malformed lines don't stop the pipeline or affect other rows. Each comes out in its place with its line number, its text and an explanation.

## Example

```haskell
{-# LANGUAGE OverloadedStrings #-}

import Data.Conduit
import Data.Conduit.List qualified as CL
import StreamETL

main :: IO ()
main =
  withPipeline defaultConfig{workers = 4} (csvReading 1) input $ \results ->
    runConduit (results .| CL.mapM_ (either report (print . rollingMean)))
  where
    input = CL.sourceList ["kitchen,0,1,20.5\n", "kitchen,60,1,21.5\n", "oops\n"]
    report problem = putStrLn (show (rejectedLine problem) <> ": " <> reason problem)

-- [20.5]
-- [21.0]
-- 3: column 5: unexpected end of input expecting ',' or text
```

There is also a command-line tool:

```sh
cabal build stream-etl
tool="$(cabal list-bin exe:stream-etl)"
"$tool" generate --rows 1000000 > rows.csv
"$tool" run rows.csv --output features.csv --rejected rejected.txt
"$tool" bench rows.csv
```

## Memory

Peak live heap with 4 workers, 100 sensors, 4 measurements and a window of 20:

| Rows | File size | Peak live heap |
|---|---|---|
| 100,000 | 8.7 MB | 3.3 MB |
| 1,000,000 | 88 MB | 3.7 MB |
| 10,000,000 | 883 MB | 3.9 MB |

Memory depends on the number of sensors, the window size, the number of workers and the chunk size. It doesn't depend on the number of rows, but it does grow with the number of different sensors. Lines are cut off at a length limit, so a file without line breaks can't use up memory either.

CI processes 1,000,000 rows with the heap limited to 64 MB, less than the size of the input.

## Speed

Computing features for 1,000,000 rows, without writing them:

| Workers | Rows per second |
|---|---|
| 1 | 219,000 |
| 2 | 351,000 |
| 4 | 436,000 |
| 8 | 311,000 |

Parsing is the only parallel step here. Splitting lines and computing features each run on one thread, which limits the gain, and with 8 workers the extra coordination makes it slower.

Writing features to a file is slower, at about 119,000 rows per second with 4 workers, because each row has 16 numbers to turn into text. The command-line tool runs that step in parallel as well.

Measured on an Intel Core Ultra 7 155H under WSL2 with GHC 9.6.7. Each figure is from a single run, and they varied by roughly 15% between runs.

## How it works

- **Order.** For every chunk of lines, the reader adds an empty slot to a queue, and a worker fills it. The consumer takes slots in order, waiting for each to be filled.
- **Backpressure.** The queue has a fixed size. When it is full, reading pauses until the consumer catches up.
- **Failures.** An exception in any thread stops all of them and reaches the caller. Threads also stop if the consumer finishes early.
- **Rolling windows.** Old values are dropped without being subtracted from a running total, so rounding errors don't build up. Adding a value takes constant time on average, whatever the window size.

## Limitations

- Rows are used in the order they arrive. Rows that arrive late aren't moved.
- Windows cover a number of readings, not a length of time.
- Quoted fields that contain commas or line breaks aren't supported by `csvReading`.

## Testing

- One worker and many workers give identical results, with input divided at random points.
- Malformed lines don't change the features of valid ones.
- Features match a direct calculation over each window.
- Exceptions in the source, a worker or the consumer reach the caller without a deadlock.

## Related work

- [`streamly`](https://hackage.haskell.org/package/streamly) has concurrency built in, and can be faster.
- [`cassava`](https://hackage.haskell.org/package/cassava) is a complete CSV library.
- [`conduit`](https://hackage.haskell.org/package/conduit) provides the streams used here.

## Would Python be better here?

For data that fits in memory, `pandas` or `polars` is faster to write, and `polars` is likely to be faster to run. Haskell helps with custom processing: software transactional memory makes the worker queue short and safe, and the types make every caller handle rejected rows.
