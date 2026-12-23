{-# LANGUAGE LambdaCase #-}
{-# LANGUAGE OverloadedStrings #-}

-- | Generate sensor data, compute rolling features from it, and measure
-- throughput.
module Main (main) where

import Control.Concurrent (setNumCapabilities)
import Control.Monad (forM_, when)
import Data.ByteString.Builder (Builder)
import Data.ByteString.Builder qualified as Builder
import Data.ByteString.Lazy qualified as Lazy
import Data.Conduit
import Data.Conduit.Combinators qualified as C
import Data.Conduit.List qualified as CL
import Data.Either (partitionEithers)
import Data.List (intersperse)
import Data.Vector.Storable qualified as S
import Data.Word (Word64)
import GHC.Clock (getMonotonicTime)
import GHC.Stats (getRTSStats, max_live_bytes)
import ML.Core.RNG (Gen, normal, runRand, seeded, uniform, uniformInt)
import Options.Applicative
import StreamETL hiding (Parser)
import System.IO
import Text.Printf (hPrintf, printf)

data Command
  = Generate Int Int Double Word64
  | Run FilePath (Maybe FilePath) (Maybe FilePath) Config
  | Bench FilePath [Int] Config

-- | The number of measurements in generated data.
valueCount :: Int
valueCount = 4

commands :: Parser Command
commands =
  hsubparser $
    command
      "generate"
      ( info
          ( Generate
              <$> number' "rows" 1000000 "How many lines to write"
              <*> number' "sensors" 100 "How many sensors to simulate"
              <*> number' "malformed" 0.001 "The fraction of lines to damage"
              <*> number' "seed" 1 "Seed for the random values"
          )
          (progDesc "Write simulated sensor data to standard output")
      )
      <> command
        "run"
        ( info
            ( Run
                <$> file
                <*> optional (output "output" "Write features to a CSV file")
                <*> optional (output "rejected" "Write rejected lines to a file")
                <*> (settings <*> number' "workers" 4 "Threads for parsing")
            )
            (progDesc "Compute rolling features")
        )
      <> command
        "bench"
        ( info
            (Bench <$> file <*> pure [1, 2, 4, 8] <*> (settings <*> pure 1))
            (progDesc "Compare throughput with different numbers of workers")
        )
  where
    file = strArgument (metavar "FILE" <> help "Data in the format written by 'generate'")
    output name text = strOption (long name <> metavar "FILE" <> help text)
    number' name initial text =
      option auto (long name <> metavar "N" <> value initial <> showDefault <> help text)
    settings =
      (\size rows n -> defaultConfig{window = size, chunkLines = rows, workers = n})
        <$> number' "window" (window defaultConfig) "Readings in each window"
        <*> number' "chunk" (chunkLines defaultConfig) "Lines parsed at a time"

main :: IO ()
main =
  execParser (info (commands <**> helper) (progDesc "Rolling features in bounded memory")) >>= \case
    Generate rows sensors malformed seed -> do
      hSetBinaryMode stdout True
      hSetBuffering stdout (BlockBuffering (Just 65536))
      generate rows (max 1 sensors) malformed (seeded seed)
    Run path features rejected config -> do
      totals <- process config path features rejected
      report totals
    Bench path counts config -> do
      putStrLn "workers   rows/second"
      forM_ counts $ \n -> do
        totals <- process config{workers = n} path Nothing Nothing
        printf "%7d   %11.0f\n" n (rowsPerSecond totals)

data Totals = Totals
  { accepted :: !Int
  , refused :: !Int
  , seconds :: !Double
  }

rowsPerSecond :: Totals -> Double
rowsPerSecond totals = fromIntegral (accepted totals + refused totals) / seconds totals

report :: Totals -> IO ()
report totals = do
  stats <- getRTSStats
  hPrintf stderr "accepted         %d\n" (accepted totals)
  hPrintf stderr "rejected         %d\n" (refused totals)
  hPrintf stderr "rows/second      %.0f\n" (rowsPerSecond totals)
  hPrintf
    stderr
    "peak live heap   %.1f MB\n"
    (fromIntegral (max_live_bytes stats) / 1e6 :: Double)

process :: Config -> FilePath -> Maybe FilePath -> Maybe FilePath -> IO Totals
process config path features rejected = do
  setNumCapabilities (workers config)
  begin <- getMonotonicTime
  (good, bad) <-
    withBinaryFile path ReadMode $ \input ->
      withOutput features $ \featureFile ->
        withOutput rejected $ \rejectedFile ->
          withPipeline config (csvReading valueCount) (C.sourceHandle input) $ \results ->
            -- Turning numbers into text is slow, so workers do that too.
            mapOrdered (workers config) render (results .| CL.chunksOf (chunkLines config)) $
              \rendered ->
                runConduit $ rendered .| C.foldM (write featureFile rejectedFile) (0, 0)
  end <- getMonotonicTime
  pure (Totals good bad (end - begin))
  where
    render batch =
      ( (length rows, textFor features (foldMap featureLine rows))
      , (length rejections, textFor rejected (foldMap rejectedLineText rejections))
      )
      where
        (rejections, rows) = partitionEithers batch

    -- Skip the work if the text would be thrown away.
    textFor destination text = case destination of
      Nothing -> Lazy.empty
      Just _ -> Builder.toLazyByteString text

    write featureFile rejectedFile (!good, !bad) ((n, rowText), (m, rejectedText)) = do
      mapM_ (`Lazy.hPut` rowText) featureFile
      mapM_ (`Lazy.hPut` rejectedText) rejectedFile
      pure (good + n, bad + m)

-- | Open a file for writing, if there is one.
withOutput :: Maybe FilePath -> (Maybe Handle -> IO a) -> IO a
withOutput Nothing use = use Nothing
withOutput (Just path) use = withBinaryFile path WriteMode (use . Just)

commaSeparated :: [Builder] -> Builder
commaSeparated fields = mconcat (intersperse "," fields) <> "\n"

featureLine :: Features -> Builder
featureLine row =
  commaSeparated $
    [ Builder.byteString (sensor (reading row))
    , Builder.intDec (time (reading row))
    , Builder.intDec (target (reading row))
    ]
      <> map
        Builder.doubleDec
        ( concatMap
            S.toList
            [measurements (reading row), rollingMean row, rollingDeviation row, zScore row]
        )

rejectedLineText :: Rejection -> Builder
rejectedLineText rejection =
  Builder.intDec (rejectedLine rejection)
    <> "\t"
    <> Builder.stringUtf8 (reason rejection)
    <> "\t"
    <> Builder.byteString (original rejection)
    <> "\n"

-- | Write simulated data. The target is 1 for readings with an unusual value.
generate :: Int -> Int -> Double -> Gen -> IO ()
generate rows sensors malformed = go 0
  where
    go n gen = when (n < rows) $ do
      let (line, gen') = runRand (simulate n) gen
      Builder.hPutBuilder stdout line
      go (n + 1) gen'

    simulate n = do
      key <- uniformInt sensors
      damaged <- (< malformed) <$> uniform
      unusual <- (< 0.05) <$> uniform
      noise <- mapM (const normal) [1 .. valueCount]
      let base = fromIntegral key + sin (fromIntegral n / 10000)
          shown = [Builder.doubleDec (base + x + (if unusual then 5 else 0)) | x <- noise]
          fields =
            ["sensor-" <> Builder.intDec key, Builder.intDec n, if unusual then "1" else "0"]
              <> shown
      pure (commaSeparated (if damaged then take 4 fields <> ["?"] else fields))
