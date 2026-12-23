-- | Checking derivatives against central finite differences.
--
-- Finite differences are only meaningful where the function is smooth. Keep
-- inputs away from kinks, such as zero for ReLU.
module ML.Testkit.Gradient
  ( centralDifference
  , numericGradient
  , checkGradient
  )
where

import ML.Testkit.Approx (Tolerance, approxListProperty)
import Test.QuickCheck (Property)

-- | Estimate the derivative of a function at a point. The step is the cube
-- root of machine epsilon, scaled up for large inputs, which balances
-- truncation error against rounding error.
centralDifference :: (Double -> Double) -> Double -> Double
centralDifference f x = (f hi - f lo) / (hi - lo)
  where
    h = 6.055454452393343e-6 * max 1 (abs x)
    hi = x + h
    lo = x - h

-- | Estimate a gradient one coordinate at a time.
numericGradient :: ([Double] -> Double) -> [Double] -> [Double]
numericGradient f = go id
  where
    go _ [] = []
    go before (x : after) =
      centralDifference (\x' -> f (before (x' : after))) x
        : go (before . (x :)) after

-- | Check a claimed gradient at one point.
checkGradient
  :: Tolerance
  -> ([Double] -> Double)
  -- ^ The function.
  -> ([Double] -> [Double])
  -- ^ Its claimed gradient.
  -> [Double]
  -- ^ Where to check it.
  -> Property
checkGradient tol f gradF xs =
  approxListProperty tol (numericGradient f xs) (gradF xs)
