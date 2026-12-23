module Main (main) where

import Control.Monad (replicateM)
import Data.List (nub, sort)
import Data.Vector.Unboxed (Vector)
import Data.Vector.Unboxed qualified as V
import ML.Core.Math
import ML.Core.Metrics
import ML.Core.RNG (Rand, evalRand, runRand, seeded, splitGen, uniform, uniformInt)
import ML.Core.RNG qualified as RNG
import ML.Testkit.Approx
import ML.Testkit.Statistics
import Test.Tasty
import Test.Tasty.HUnit
import Test.Tasty.QuickCheck

main :: IO ()
main = defaultMain (testGroup "ml-core" [mathTests, metricTests, rngTests])

-- | Expected value on the left.
(~==) :: Double -> Double -> Property
(~==) = approxProperty Tolerance{relative = 1e-12, absolute = 1e-12}

infix 4 ~==

moderate :: Gen Double
moderate = choose (-20, 20)

scores :: Gen (Vector Double)
scores = V.fromList <$> listOf1 moderate

infinity :: Double
infinity = 1 / 0

mathTests :: TestTree
mathTests =
  testGroup
    "math"
    [ testProperty "sigmoid matches its definition" $
        forAll moderate $
          \x -> 1 / (1 + exp (-x)) ~== sigmoid x
    , testProperty "sigmoid x + sigmoid (-x) = 1" $
        \x -> 1 ~== sigmoid x + sigmoid (-x)
    , testProperty "logSigmoid matches its definition" $
        forAll moderate $
          \x -> log (sigmoid x) ~== logSigmoid x
    , testCase "logSigmoid is finite where sigmoid underflows" $ do
        sigmoid (-1000) @?= 0
        logSigmoid (-1000) @?= -1000
    , testProperty "softplus x - softplus (-x) = x" $
        forAll moderate $
          \x -> x ~== softplus x - softplus (-x)
    , testProperty "logSumExp matches its definition" $
        forAll scores $
          \xs -> log (V.sum (V.map exp xs)) ~== logSumExp xs
    , testProperty "logSumExp handles large scores" $
        forAll scores $
          \xs -> 5000 + logSumExp xs ~== logSumExp (V.map (+ 5000) xs)
    , testCase "logSumExp edge cases" $ do
        logSumExp (V.empty :: Vector Double) @?= -infinity
        logSumExp (V.fromList [-infinity, -infinity]) @?= -infinity
        logSumExp (V.fromList [infinity, -infinity]) @?= infinity
        isNaN (logSumExp (V.fromList [0 / 0])) @?= True
    , testProperty "softmax sums to 1" $
        forAll scores $
          \xs -> 1 ~== V.sum (softmax xs)
    , testProperty "softmax ignores a shared offset" $
        forAll scores $ \xs ->
          approxListProperty
            Tolerance{relative = 1e-9, absolute = 1e-12}
            (V.toList (softmax xs))
            (V.toList (softmax (V.map (+ 1000) xs)))
    ]

metricTests :: TestTree
metricTests =
  testGroup
    "metrics"
    [ testCase "mean squared error" $
        meanSquaredError [1, 2, 3] [1, 4, 0] @?= Right (13 / 3)
    , testCase "cross-entropy uses the true class" $
        crossEntropy [V.fromList [-1, -2], V.fromList [-3, -5]] [0, 1] @?= Right 3
    , testCase "accuracy" $ accuracy predicted actual @?= Right 0.625
    , testCase "precision" $ precision True predicted actual @?= Right 0.75
    , testCase "recall" $ recall True predicted actual @?= Right 0.6
    , testCase "unusable input" $ do
        meanSquaredError [] [] @?= Left EmptyInput
        recall True [True, False] [True] @?= Left (LengthMismatch 2 1)
        crossEntropy [V.fromList [0]] [1] @?= Left (UnknownClass 1)
        precision True [False] [True] @?= Left NoPositives
        recall True [True] [False] @?= Left NoPositives
    ]
  where
    -- 3 true positives, 1 false positive, 2 false negatives, 2 true negatives.
    predicted = [True, True, True, True, False, False, False, False]
    actual = [True, True, True, False, True, True, False, False]

rngTests :: TestTree
rngTests =
  testGroup
    "random values"
    [ testCase "seed 42 gives the recorded values" $
        evalRand ((,,) <$> uniform <*> uniformInt 1000 <*> shuffled 5) (seeded 42)
          @?= (6.914759747836596e-2, 663, V.fromList [4, 3, 1, 2, 0])
    , testProperty "uniform stays in range" $ \seed ->
        all (\x -> x >= 0 && x < 1) (evalRand (replicateM 100 uniform) (seeded seed))
    , testProperty "uniformInt stays in range" $ \seed (Positive n) ->
        all
          (\x -> x >= 0 && x < n)
          (evalRand (replicateM 100 (uniformInt n)) (seeded seed))
    , testCase "uniformInt reaches every value" $
        sort (nub (evalRand (replicateM 500 (uniformInt 6)) (seeded 1))) @?= [0 .. 5]
    , testProperty "normal has mean 0 and variance 1"
        $ once
        $ let xs = evalRand (replicateM 50000 RNG.normal) (seeded 7)
           in meanIs 0 xs .&&. meanIs 1 (map (\x -> x * x) xs)
    , testProperty "shuffle keeps every element" $ \seed (xs :: [Int]) ->
        sort (V.toList (evalRand (RNG.shuffle (V.fromList xs)) (seeded seed)))
          === sort xs
    , testProperty "shuffle puts each element first equally often"
        $ once
        $ let firsts = evalRand (replicateM 30000 (V.head <$> shuffled 3)) (seeded 3)
           in conjoin
                [meanIs (1 / 3) [if x == k then 1 else 0 | x <- firsts] | k <- [0, 1, 2]]
    , testCase "split generators differ" $
        let (child, parent) = runRand splitGen (seeded 5)
            firstFive = evalRand (replicateM 5 uniform)
         in assertBool "both gave the same values" (firstFive child /= firstFive parent)
    ]
  where
    meanIs expected = maybe (property False) (withinStdErrors 4 expected) . estimateMean

shuffled :: Int -> Rand (Vector Int)
shuffled n = RNG.shuffle (V.enumFromN 0 n)
