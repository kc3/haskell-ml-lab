-- | Describing the results of inference.
--
-- Most functions take results with ordinary weights that sum to 1. Use
-- 'normalize' for weighted results and 'equally' for a chain.
module BayesDSL.Summary
  ( -- * Weights
    normalize
  , equally
  , logEvidence

    -- * Estimates
  , expectation
  , probability
  , credibleInterval

    -- * Quality
  , weightedSize
  , chainSize
  )
where

import BayesDSL.Model (LogWeight (..))
import Data.List (sortOn)
import Data.Vector.Unboxed qualified as V
import ML.Core.Math (logSumExp)

-- | Rescale weights to sum to 1. 'Nothing' if there are no results, or if none
-- of them is possible.
normalize :: [(a, LogWeight)] -> Maybe [(a, Double)]
normalize results
  | isInfinite total || isNaN total = Nothing
  | otherwise = Just [(a, exp (w - total)) | (a, LogWeight w) <- results]
  where
    total = totalWeight results

-- | Give every result the same weight.
equally :: [a] -> [(a, Double)]
equally results = [(a, share) | a <- results]
  where
    share = 1 / fromIntegral (length results)

-- | The logarithm of the average weight. For results of
-- 'BayesDSL.Inference.importance', this estimates how probable the observations
-- are under the model, which can be used to compare models.
logEvidence :: [(a, LogWeight)] -> Double
logEvidence results = totalWeight results - log (fromIntegral (length results))

totalWeight :: [(a, LogWeight)] -> Double
totalWeight = logSumExp . V.fromList . map (logWeight . snd)

-- | The average of a quantity.
expectation :: (a -> Double) -> [(a, Double)] -> Double
expectation f results = sum [f a * w | (a, w) <- results]

-- | The probability that something is true.
probability :: (a -> Bool) -> [(a, Double)] -> Double
probability test = expectation (\a -> if test a then 1 else 0)

-- | The range that holds the given share of the probability, with equal amounts
-- left out on each side. For example, 0.95 gives a 95% interval. 'Nothing' if
-- there are no results.
credibleInterval :: Double -> [(Double, Double)] -> Maybe (Double, Double)
credibleInterval _ [] = Nothing
credibleInterval share results = Just (quantile tail', quantile (1 - tail'))
  where
    tail' = (1 - share) / 2
    ordered = sortOn fst results
    values = map fst ordered
    cumulative = drop 1 (scanl (+) 0 (map snd ordered))
    -- Rounding can leave the total slightly below 1, so the largest value is
    -- used if no other one qualifies.
    quantile p = case [x | (x, c) <- zip values cumulative, c >= p] of
      x : _ -> x
      [] -> last values

-- | How many independent, equally weighted results would be about as informative
-- as these weighted ones. A small number compared with the length means that a
-- few results have most of the weight.
weightedSize :: [(a, Double)] -> Double
weightedSize results = total * total / sum [w * w | (_, w) <- results]
  where
    total = sum (map snd results)

-- | How many independent results would be about as informative as this chain.
-- Uses autocorrelation, cut off by Geyer's initial positive sequence rule.
--
-- A chain that never moves gives 1. A chain stuck in one region can still give a
-- large number, so also compare chains with different seeds.
chainSize :: [Double] -> Double
chainSize chain
  | n < 4 = fromIntegral n
  | variance <= 0 = 1
  | otherwise = min (fromIntegral n) (fromIntegral n / max 1e-12 (2 * pairs 0 - 1))
  where
    xs = V.fromList chain
    n = V.length xs
    mean = V.sum xs / fromIntegral n
    centered = V.map (subtract mean) xs
    variance = covariance 0
    covariance lag =
      V.sum (V.zipWith (*) centered (V.drop lag centered)) / fromIntegral n
    -- Correlations are added in pairs, whose sums are positive in theory. A
    -- negative sum means that only noise is left.
    pairs lag
      | lag + 1 >= n || pair <= 0 = 0
      | otherwise = pair + pairs (lag + 2)
      where
        pair = (covariance lag + covariance (lag + 1)) / variance
