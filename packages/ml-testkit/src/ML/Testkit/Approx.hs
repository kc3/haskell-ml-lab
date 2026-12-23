-- | Approximate equality for floating-point results.
module ML.Testkit.Approx
  ( Tolerance (..)
  , approxEqual
  , approxProperty
  , approxListProperty
  )
where

import Test.QuickCheck (Property, conjoin, counterexample, property)

-- | Two numbers are close if they satisfy either bound. The relative bound
-- handles large values; the absolute bound handles values near zero.
data Tolerance = Tolerance
  { relative :: Double
  -- ^ Allowed difference as a fraction of the larger magnitude.
  , absolute :: Double
  -- ^ Allowed difference regardless of magnitude.
  }
  deriving (Eq, Show)

-- | Compare two numbers. NaN is never close to anything, and an infinity is
-- close only to itself.
approxEqual :: Tolerance -> Double -> Double -> Bool
approxEqual tol a b
  | a == b = True
  | isInfinite a || isInfinite b = False
  | otherwise =
      abs (a - b) <= max (absolute tol) (relative tol * max (abs a) (abs b))

-- | 'approxEqual' as a property that reports both values. The expected value
-- comes first.
approxProperty :: Tolerance -> Double -> Double -> Property
approxProperty tol expected actual =
  counterexample
    ("expected " <> show expected <> ", got " <> show actual)
    (approxEqual tol expected actual)

-- | Compare lists element by element. Lists of different lengths never match.
approxListProperty :: Tolerance -> [Double] -> [Double] -> Property
approxListProperty tol expected actual
  | length expected /= length actual =
      counterexample
        ("lengths differ: " <> show (length expected) <> " and " <> show (length actual))
        (property False)
  | otherwise = conjoin (zipWith (approxProperty tol) expected actual)
