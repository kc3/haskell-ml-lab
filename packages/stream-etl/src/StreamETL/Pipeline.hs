{-# LANGUAGE DerivingStrategies #-}
{-# LANGUAGE LambdaCase #-}

-- | From raw bytes to rolling features.
--
-- > read bytes -> split into lines -> parse in parallel -> restore order -> add features
--
-- Rolling features depend on the order of rows, so only parsing runs in
-- parallel. The number of workers never changes the output.
module StreamETL.Pipeline
  ( Config (..)
  , defaultConfig
  , withPipeline
  , Features (..)
  , rollingFeatures
  )
where

import Data.ByteString (ByteString)
import Data.Conduit
import Data.Conduit.List qualified as CL
import Data.Map.Strict (Map)
import Data.Map.Strict qualified as Map
import Data.Maybe (fromMaybe)
import Data.Vector.Storable (Vector)
import Data.Vector.Storable qualified as S
import StreamETL.Lines
import StreamETL.Parallel
import StreamETL.Parse
import StreamETL.Window

-- | How to run a pipeline. Numbers below 1 count as 1, except 'headerLines'.
data Config = Config
  { workers :: !Int
  -- ^ How many threads parse lines.
  , chunkLines :: !Int
  -- ^ How many lines a worker parses at a time. Small chunks spend more time on
  -- coordination; large ones use more memory.
  , window :: !Int
  -- ^ How many readings each rolling feature covers, including the latest.
  , maxLineLength :: !Int
  -- ^ Lines with more bytes than this are rejected.
  , headerLines :: !Int
  -- ^ How many lines to skip at the start.
  }
  deriving stock (Eq, Show)

-- | One worker, chunks of 500 lines, windows of 20 readings, lines of up to
-- 4096 bytes and no header.
defaultConfig :: Config
defaultConfig =
  Config
    { workers = 1
    , chunkLines = 500
    , window = 20
    , maxLineLength = 4096
    , headerLines = 0
    }

-- | A reading and what is known about its sensor's recent past.
data Features = Features
  { reading :: !Reading
  -- ^ The latest reading.
  , rollingMean :: !(Vector Double)
  -- ^ The mean of each measurement over the window.
  , rollingDeviation :: !(Vector Double)
  -- ^ The standard deviation of each measurement over the window.
  , zScore :: !(Vector Double)
  -- ^ How many standard deviations the latest measurement is from the mean, or
  -- 0 if the measurement hasn't varied.
  }
  deriving stock (Eq, Show)

-- | Run a pipeline. The consumer receives one result for each line, in order:
-- features, or the reason the line was rejected. Rejected lines have no effect
-- on the features of other lines.
--
-- Memory use depends on the settings and the number of sensors, not on the
-- length of the input. Each sensor needs space for one window.
withPipeline
  :: Config
  -> Parser Reading
  -> ConduitT () ByteString IO ()
  -- ^ The input, divided in any way.
  -> (ConduitT () (Either Rejection Features) IO () -> IO r)
  -- ^ The consumer. The pipeline stops when it returns.
  -> IO r
withPipeline config parser input consume =
  mapOrdered (workers config) (map (parseLine parser)) chunks $ \parsed ->
    consume (parsed .| CL.concat .| rollingFeatures (window config))
  where
    chunks =
      input
        .| boundedLines (max 1 (maxLineLength config))
        .| (CL.drop (headerLines config) >> CL.chunksOf (max 1 (chunkLines config)))

-- | Add rolling features to readings, and pass rejections through.
rollingFeatures
  :: (Monad m)
  => Int
  -- ^ The number of readings in each window.
  -> ConduitT (Either Rejection Reading) (Either Rejection Features) m ()
rollingFeatures size = go Map.empty
  where
    go !windows =
      await >>= \case
        Nothing -> pure ()
        Just (Left rejection) -> yield (Left rejection) >> go windows
        Just (Right latest) -> do
          let (features, windows') = addReading size latest windows
          yield (Right features)
          go windows'

-- | Windows for each sensor. The number of measurements is part of the key
-- because summaries can only be combined if they have the same length.
type Windows = Map (ByteString, Int) (Window Moments)

addReading :: Int -> Reading -> Windows -> (Features, Windows)
addReading size latest windows = (features, Map.insert key current windows)
  where
    values = measurements latest
    key = (sensor latest, S.length values)
    !current = push (moments values) (Map.findWithDefault (emptyWindow size) key windows)
    recent = fromMaybe (moments values) (summary current)
    !features =
      Features
        { reading = latest
        , rollingMean = average recent
        , rollingDeviation = deviation recent
        , zScore = S.zipWith3 score values (average recent) (deviation recent)
        }
    score x mean spread
      | spread > 0 = (x - mean) / spread
      | otherwise = 0
