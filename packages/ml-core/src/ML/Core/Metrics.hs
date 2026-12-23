-- | Metrics for evaluating predictions.
--
-- Every function takes predictions before true values, and reports unusable
-- input instead of returning NaN.
module ML.Core.Metrics
  ( MetricError (..)
  , meanSquaredError
  , crossEntropy
  , accuracy
  , precision
  , recall
  )
where

import Data.List (foldl')
import Data.Vector.Generic (Vector, (!?))

-- | Why a metric could not be computed.
data MetricError
  = -- | The numbers of predictions and true values differ.
    LengthMismatch Int Int
  | -- | There is nothing to evaluate.
    EmptyInput
  | -- | A true class has no predicted probability.
    UnknownClass Int
  | -- | Precision with no positive predictions, or recall with no positive
    -- true values.
    NoPositives
  deriving (Eq, Show)

-- | The mean of the squared differences.
meanSquaredError :: [Double] -> [Double] -> Either MetricError Double
meanSquaredError predicted actual =
  mean . map (\(p, a) -> (p - a) * (p - a)) <$> pairs predicted actual

-- | The mean negative log-probability given to the true class. Each prediction
-- holds one log-probability per class.
crossEntropy :: (Vector v Double) => [v Double] -> [Int] -> Either MetricError Double
crossEntropy logProbabilities classes = do
  examples <- pairs logProbabilities classes
  mean <$> traverse loss examples
  where
    loss (row, c) = maybe (Left (UnknownClass c)) (Right . negate) (row !? c)

-- | The fraction of predictions that are correct.
accuracy :: (Eq a) => [a] -> [a] -> Either MetricError Double
accuracy predicted actual =
  mean . map (\(p, a) -> if p == a then 1 else 0) <$> pairs predicted actual

-- | Of the examples predicted to be in the given class, the fraction that are.
precision :: (Eq a) => a -> [a] -> [a] -> Either MetricError Double
precision positive predicted actual = pairs predicted actual >>= hitRate positive

-- | Of the examples in the given class, the fraction predicted to be.
recall :: (Eq a) => a -> [a] -> [a] -> Either MetricError Double
recall positive predicted actual =
  pairs predicted actual >>= hitRate positive . map (\(p, a) -> (a, p))

-- | Of the pairs whose first element matches, the fraction whose second does.
hitRate :: (Eq a) => a -> [(a, a)] -> Either MetricError Double
hitRate positive examples =
  case [if b == positive then 1 else 0 | (a, b) <- examples, a == positive] of
    [] -> Left NoPositives
    hits -> Right (mean hits)

pairs :: [a] -> [b] -> Either MetricError [(a, b)]
pairs as bs
  | n /= m = Left (LengthMismatch n m)
  | n == 0 = Left EmptyInput
  | otherwise = Right (zip as bs)
  where
    n = length as
    m = length bs

mean :: [Double] -> Double
mean xs = total / fromIntegral count
  where
    (total, count) = foldl' (\(!t, !n) x -> (t + x, n + 1)) (0, 0 :: Int) xs
