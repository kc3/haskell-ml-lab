{-# LANGUAGE DerivingStrategies #-}
{-# LANGUAGE GADTs #-}

-- | Probability distributions.
module BayesDSL.Distribution
  ( Dist (..)
  , isValid
  , logDensity
  , draw
  , logGamma
  )
where

import ML.Core.Math (sigmoid)
import ML.Core.RNG (Rand, normal, uniform)

-- | A distribution over values of type @a@.
data Dist a where
  -- | A mean and a standard deviation, which must be positive.
  Normal :: Double -> Double -> Dist Double
  -- | Two shapes, which must be positive. Values lie between 0 and 1.
  Beta :: Double -> Double -> Dist Double
  -- | A shape and a rate, which must be positive. The mean is the shape
  -- divided by the rate.
  Gamma :: Double -> Double -> Dist Double
  -- | The probability of 'True'.
  Bernoulli :: Double -> Dist Bool

deriving stock instance Eq (Dist a)

deriving stock instance Show (Dist a)

-- | Whether the parameters are in range. The other functions here give
-- meaningless results for a distribution that isn't valid.
isValid :: Dist a -> Bool
isValid dist = case dist of
  Normal mean spread -> finite mean && positive spread
  Beta a b -> positive a && positive b
  Gamma shape rate -> positive shape && positive rate
  Bernoulli p -> p >= 0 && p <= 1
  where
    finite x = not (isNaN x || isInfinite x)
    positive x = x > 0 && finite x

-- | The logarithm of the probability of a value, or of the probability density
-- for continuous distributions. Impossible values give negative infinity.
logDensity :: Dist a -> a -> Double
logDensity dist x = case dist of
  Normal mean spread ->
    let z = (x - mean) / spread in -(z * z / 2) - log spread - log (2 * pi) / 2
  Beta a b
    | x < 0 || x > 1 -> impossible
    | otherwise ->
        (a - 1) `timesLog` x
          + (b - 1) `timesLog` (1 - x)
          + logGamma (a + b)
          - logGamma a
          - logGamma b
  Gamma shape rate
    | x < 0 -> impossible
    | otherwise ->
        (shape - 1) `timesLog` x - rate * x + shape * log rate - logGamma shape
  Bernoulli p -> log (if x then p else 1 - p)
  where
    impossible :: Double
    impossible = -1 / 0

-- | @k * log x@, but 0 when @k@ is 0, even if @x@ is 0 too.
timesLog :: Double -> Double -> Double
timesLog 0 _ = 0
timesLog k x = k * log x

-- | Take a random value.
draw :: Dist a -> Rand a
draw dist = case dist of
  Normal mean spread -> (\z -> mean + spread * z) <$> normal
  -- If x and y have gamma distributions, x / (x + y) has a beta distribution.
  -- Using logarithms avoids dividing 0 by 0 when the shapes are small.
  Beta a b -> (\x y -> sigmoid (x - y)) <$> logGammaDraw a <*> logGammaDraw b
  Gamma shape rate -> (\x -> exp x / rate) <$> logGammaDraw shape
  Bernoulli p -> (< p) <$> uniform

-- | The logarithm of a value from a gamma distribution with rate 1. See
-- Marsaglia and Tsang, "A Simple Method for Generating Gamma Variables".
logGammaDraw :: Double -> Rand Double
logGammaDraw shape
  | shape < 1 = do
      x <- logGammaDraw (shape + 1)
      u <- uniform
      pure (x + log (1 - u) / shape)
  | otherwise = attempt
  where
    d = shape - 1 / 3
    c = 1 / sqrt (9 * d)
    attempt = do
      z <- normal
      u <- uniform
      let root = 1 + c * z
          logV = 3 * log root
      if root > 0 && log (1 - u) < z * z / 2 + d - d * exp logV + d * logV
        then pure (log d + logV)
        else attempt

-- | The logarithm of the gamma function, for positive numbers.
logGamma :: Double -> Double
logGamma x
  -- The series below is accurate only for large numbers, so move up to one
  -- using gamma x = gamma (x + 1) / x.
  | x < 20 = logGamma (x + 1) - log x
  | otherwise =
      (x - 0.5) * log x
        - x
        + log (2 * pi) / 2
        + (1 / 12 - (1 / 360 - (1 / 1260 - r / 1680) * r) * r) / x
  where
    r = 1 / (x * x)
