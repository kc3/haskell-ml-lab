-- | Differentiable functions on numbers.
--
-- Names ending in @D@ avoid clashes with the Prelude.
module OpticAD.Scalar
  ( -- * Arithmetic
    add
  , sub
  , mul
  , divide
  , neg
  , scale
  , shift
  , square

    -- * Elementary functions
  , expD
  , logD
  , sqrtD
  , sinD
  , cosD
  , tanhD

    -- * Activations
  , sigmoid
  , relu
  )
where

import OpticAD.Diff (Diff (..))

-- | Build a function from its value and slope at a point.
scalar :: (Num a) => (a -> (a, a)) -> Diff a a
scalar f = Diff $ \x -> let (y, slope) = f x in (y, (* slope))

-- | Add two numbers.
add :: (Num a) => Diff (a, a) a
add = Diff (\(x, y) -> (x + y, \d -> (d, d)))

-- | Subtract the second number from the first.
sub :: (Num a) => Diff (a, a) a
sub = Diff (\(x, y) -> (x - y, \d -> (d, negate d)))

-- | Multiply two numbers.
mul :: (Num a) => Diff (a, a) a
mul = Diff (\(x, y) -> (x * y, \d -> (d * y, d * x)))

-- | Divide the first number by the second.
divide :: (Fractional a) => Diff (a, a) a
divide = Diff $ \(x, y) ->
  let q = x / y in (q, \d -> (d / y, negate (d * q / y)))

-- | Negate a number.
neg :: (Num a) => Diff a a
neg = scale (-1)

-- | Multiply by a fixed number.
scale :: (Num a) => a -> Diff a a
scale k = scalar (\x -> (k * x, k))

-- | Add a fixed number.
shift :: (Num a) => a -> Diff a a
shift k = scalar (\x -> (x + k, 1))

-- | Square a number.
square :: (Num a) => Diff a a
square = scalar (\x -> (x * x, 2 * x))

-- | The exponential function.
expD :: (Floating a) => Diff a a
expD = scalar (\x -> let y = exp x in (y, y))

-- | The natural logarithm.
logD :: (Floating a) => Diff a a
logD = scalar (\x -> (log x, 1 / x))

-- | The square root. Its slope at zero is infinite.
sqrtD :: (Floating a) => Diff a a
sqrtD = scalar (\x -> let y = sqrt x in (y, 1 / (2 * y)))

-- | Sine.
sinD :: (Floating a) => Diff a a
sinD = scalar (\x -> (sin x, cos x))

-- | Cosine.
cosD :: (Floating a) => Diff a a
cosD = scalar (\x -> (cos x, negate (sin x)))

-- | Hyperbolic tangent.
tanhD :: (Floating a) => Diff a a
tanhD = scalar (\x -> let y = tanh x in (y, 1 - y * y))

-- | The logistic function.
sigmoid :: (Floating a) => Diff a a
sigmoid = scalar (\x -> let y = 1 / (1 + exp (negate x)) in (y, y * (1 - y)))

-- | Replace negative numbers with zero. The function has no derivative at
-- zero; this uses 0 there.
relu :: (Num a, Ord a) => Diff a a
relu = scalar (\x -> if x > 0 then (x, 1) else (0, 0))
