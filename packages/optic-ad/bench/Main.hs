module Main (main) where

import Control.Category ((>>>))
import ML.Testkit.Approx
import ML.Testkit.Gradient
import Numeric.AD.Mode.Reverse qualified as Reverse
import OpticAD
import Test.Tasty.Bench
import Test.Tasty.HUnit

type Pair a = (a, a)

-- | 64 numbers as nested pairs.
type Inputs = Pair (Pair (Pair (Pair (Pair (Pair Double)))))

-- | The sum of @tanh x ^ 2@ over all inputs.
sumTanhSquared :: Diff Inputs Double
sumTanhSquared = both (both (both (both (both (both (tanhD >>> square))))))
  where
    both :: Diff a Double -> Diff (Pair a) Double
    both f = par f f >>> add

-- | The same function on a list.
sumTanhSquaredList :: (Floating a) => [a] -> a
sumTanhSquaredList = sum . map (\x -> tanh x * tanh x)

inputs :: [Double]
inputs = [fromIntegral i / 32 - 1 | i <- [0 .. 63 :: Int]]

nested :: Inputs
nested = build 32 (build 16 (build 8 (build 4 (build 2 (build 1 (inputs !!)))))) 0
  where
    build :: Int -> (Int -> a) -> Int -> Pair a
    build width f i = (f i, f (i + width))

flatten :: Inputs -> [Double]
flatten = halves (halves (halves (halves (halves (halves pure)))))
  where
    halves :: (a -> [Double]) -> Pair a -> [Double]
    halves f (a, b) = f a <> f b

main :: IO ()
main =
  defaultMain
    [ testCase "all three methods agree" $ do
        let expected = Reverse.grad sumTanhSquaredList inputs
            agrees relativeError actual = do
              length actual @?= length expected
              assertBool "gradients differ" $
                and (zipWith (approxEqual (Tolerance relativeError 1e-8)) expected actual)
        agrees 1e-12 (flatten (gradient sumTanhSquared nested))
        agrees 1e-6 (numericGradient sumTanhSquaredList inputs)
    , bgroup
        "gradient of 64 inputs"
        [ bench "value only" $ nf sumTanhSquaredList inputs
        , bench "optic-ad" $ nf (gradient sumTanhSquared) nested
        , bench "ad, reverse mode" $ nf (Reverse.grad sumTanhSquaredList) inputs
        , bench "finite differences" $ nf (numericGradient sumTanhSquaredList) inputs
        ]
    ]
