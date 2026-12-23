-- | Functions written to avoid overflow, underflow and loss of precision.
module ML.Core.Math
  ( sigmoid
  , logSigmoid
  , softplus
  , logSumExp
  , softmax
  , logSoftmax
  )
where

import Data.Vector.Generic (Vector)
import Data.Vector.Generic qualified as V
import Numeric (log1p)

-- | The logistic function, @1 / (1 + exp (-x))@.
sigmoid :: Double -> Double
sigmoid x
  | x >= 0 = 1 / (1 + exp (-x))
  | otherwise = let e = exp x in e / (1 + e)

-- | @log (sigmoid x)@, accurate even where 'sigmoid' rounds to 0 or 1.
logSigmoid :: Double -> Double
logSigmoid x = negate (softplus (negate x))

-- | @log (1 + exp x)@, a smooth version of ReLU.
softplus :: Double -> Double
softplus x
  | x > 0 = x + log1p (exp (-x))
  | otherwise = log1p (exp x)

-- | @log (sum (map exp xs))@. The empty sum is 0, so the result for an empty
-- vector is negative infinity.
logSumExp :: (Vector v Double) => v Double -> Double
logSumExp xs
  | V.any isNaN xs = 0 / 0
  | isInfinite top = top
  | otherwise = top + log (V.foldl' (\acc x -> acc + exp (x - top)) 0 xs)
  where
    top = V.foldl' max (-1 / 0) xs

-- | Convert finite scores to probabilities that sum to 1.
softmax :: (Vector v Double) => v Double -> v Double
softmax = V.map exp . logSoftmax

-- | The logarithm of 'softmax'. Scores must be finite.
logSoftmax :: (Vector v Double) => v Double -> v Double
logSoftmax xs = V.map (subtract total) xs
  where
    total = logSumExp xs
