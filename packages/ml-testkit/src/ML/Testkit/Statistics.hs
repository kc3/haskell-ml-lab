-- | Assertions about random samples, with tolerances based on standard error.
module ML.Testkit.Statistics
  ( Estimate (..)
  , estimateMean
  , withinStdErrors
  )
where

import Data.List (foldl')
import Test.QuickCheck (Property, counterexample)

-- | An estimated quantity and its uncertainty.
data Estimate = Estimate
  { estimate :: Double
  -- ^ The estimated value.
  , stdError :: Double
  -- ^ The standard error of the estimate.
  }
  deriving (Eq, Show)

-- | The mean of independent samples. 'Nothing' for fewer than two samples,
-- because the standard error is then undefined.
estimateMean :: [Double] -> Maybe Estimate
estimateMean xs
  | n < 2 = Nothing
  | otherwise = Just (Estimate mean (sqrt (sumSquares / (count - 1) / count)))
  where
    -- Welford's algorithm.
    (n, mean, sumSquares) = foldl' step (0 :: Int, 0, 0) xs
    count = fromIntegral n
    step (!k, !m, !s) x =
      let k' = k + 1
          delta = x - m
          m' = m + delta / fromIntegral k'
       in (k', m', s + delta * (x - m'))

-- | @withinStdErrors limit expected actual@ checks that an estimate lies
-- within a number of standard errors of the expected value.
withinStdErrors :: Double -> Double -> Estimate -> Property
withinStdErrors limit expected actual =
  counterexample
    ("expected " <> show expected <> ", got " <> show actual)
    (abs (estimate actual - expected) <= limit * stdError actual)
