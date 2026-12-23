{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE OverloadedStrings #-}

-- | Predicting whether a room is occupied from its sensors.
--
-- "StreamETL" turns the file into features, and "TypedNN" learns from them.
module Occupancy
  ( -- * Reading data
    occupancyReading
  , Loaded (..)
  , loadReadings

    -- * Preparing features
  , FeatureCount
  , featureVector
  , Scaling
  , fitScaling
  , applyScaling
  , toExamples

    -- * Measuring results
  , Scores (..)
  , scores
  )
where

import Control.Monad (replicateM, void)
import Data.ByteString (ByteString)
import Data.Conduit
import Data.Conduit.List qualified as CL
import Data.Either (partitionEithers)
import Data.List.NonEmpty (NonEmpty)
import Data.Semigroup (sconcat)
import Data.Time.Calendar (fromGregorianValid, toModifiedJulianDay)
import Data.Vector qualified as V
import Data.Vector.Storable (Vector)
import Data.Vector.Storable qualified as S
import GHC.TypeLits (KnownNat)
import ML.Core.Metrics
import StreamETL
import Text.Megaparsec (between, (<|>))
import Text.Megaparsec.Byte (char)
import TypedNN (Label, SomeVecs (..), Vec, label, resize, someVecs)

-- | A line of the UCI Occupancy Detection files: a row number, a time, five
-- measurements and whether the room was occupied. Only some of the files put
-- quotes around the time.
--
-- Times are converted to seconds, counted from a fixed point in the past.
occupancyReading :: Parser Reading
occupancyReading = do
  void (quoted wholeNumber) <* comma
  seconds <- (quoted timestamp <|> timestamp) <* comma
  values <- replicateM 5 (number <* comma)
  occupied <- (0 <$ char 48) <|> (1 <$ char 49)
  pure (Reading "room" seconds occupied (S.fromList values))
  where
    quoted = between (char 34) (char 34)

-- | A time such as @2015-02-04 17:51:59@.
timestamp :: Parser Int
timestamp = do
  day <-
    fromGregorianValid
      <$> (fromIntegral <$> wholeNumber <* char 45)
      <*> (wholeNumber <* char 45)
      <*> (wholeNumber <* char 32)
  hours <- wholeNumber <* char 58
  minutes <- wholeNumber <* char 58
  seconds <- wholeNumber
  case day of
    Just d
      | hours < 24 && minutes < 60 && seconds < 60 ->
          pure $
            fromIntegral (toModifiedJulianDay d) * 86400
              + hours * 3600
              + minutes * 60
              + seconds
    _ -> fail "not a real time"

-- | The contents of a file.
data Loaded = Loaded
  { rejections :: [Rejection]
  -- ^ Lines that couldn't be used.
  , rows :: [Features]
  -- ^ The other lines, in order.
  }

-- | Run the feature pipeline and keep its results in memory.
loadReadings :: Config -> ConduitT () ByteString IO () -> IO Loaded
loadReadings config input =
  uncurry Loaded . partitionEithers
    <$> withPipeline
      config
      occupancyReading
      input
      (\results -> runConduit (results .| CL.consume))

-- | The number of features for each reading.
type FeatureCount = 15

-- | The five measurements, then their rolling means, then their z-scores.
--
-- Nothing in this type says how many features there are. 'toExamples' checks
-- that the number is the one the model expects.
featureVector :: Features -> Vector Double
featureVector row = S.concat [measurements (reading row), rollingMean row, zScore row]

-- | How to give features a similar size, which makes training easier.
data Scaling = Scaling (Vector Double) (Vector Double)

-- | Find the mean and spread of each feature. Use training data only: anything
-- learned from test data would make the results look better than they are.
fitScaling :: NonEmpty (Vector Double) -> Scaling
fitScaling vectors = Scaling (average combined) (S.map orOne (deviation combined))
  where
    combined = sconcat (fmap moments vectors)
    -- A feature that never changes can't be scaled.
    orOne spread = if spread > 0 then spread else 1

-- | Subtract the mean and divide by the spread.
applyScaling :: Scaling -> Vector Double -> Vector Double
applyScaling (Scaling means spreads) =
  S.zipWith3 (\mean spread x -> (x - mean) / spread) means spreads

-- | Turn feature arrays and classes into examples for a network with @n@
-- inputs. This is where data whose size is known only at run time becomes
-- typed. 'Nothing' if any size or class doesn't fit.
toExamples
  :: forall n
   . (KnownNat n)
  => [(Vector Double, Int)]
  -> Maybe (V.Vector (Vec n, Label 2))
toExamples raw = do
  SomeVecs vectors <- someVecs (map fst raw)
  inputs <- traverse (resize @_ @n) vectors
  labels <- traverse (label . snd) raw
  pure (V.fromList (zip inputs labels))

-- | How well predictions match the truth. Precision and recall are for the
-- occupied class.
data Scores = Scores
  { accuracyScore :: Either MetricError Double
  -- ^ The fraction of predictions that are right.
  , precisionScore :: Either MetricError Double
  -- ^ When the prediction is "occupied", how often it is right.
  , recallScore :: Either MetricError Double
  -- ^ When the room is occupied, how often the prediction says so.
  }

-- | Compare predicted classes with true ones.
scores :: [Int] -> [Int] -> Scores
scores predicted actual =
  Scores
    { accuracyScore = accuracy predicted actual
    , precisionScore = precision 1 predicted actual
    , recallScore = recall 1 predicted actual
    }
