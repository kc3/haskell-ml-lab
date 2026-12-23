module Main (main) where

import BayesDSL
import Control.Monad (replicateM, void, when)
import Data.List (nub)
import ML.Core.RNG (Rand, evalRand, seeded)
import ML.Testkit.Approx
import ML.Testkit.Statistics
import Test.Tasty
import Test.Tasty.HUnit
import Test.Tasty.QuickCheck hiding (sample)

main :: IO ()
main =
  defaultMain $
    testGroup
      "bayes-dsl"
      [ distributionTests
      , modelTests
      , posteriorTests
      , changingTests
      , summaryTests
      ]

close :: Double -> Double -> Property
close = approxProperty Tolerance{relative = 1e-9, absolute = 1e-9}

distributionTests :: TestTree
distributionTests =
  testGroup
    "distributions"
    [ testProperty "logGamma matches factorials" $
        forAll (choose (1, 100)) $ \n ->
          close (sum (map log [1 .. fromIntegral n - 1])) (logGamma (fromIntegral (n :: Int)))
    , testProperty "logGamma at one half" $ once (close (log pi / 2) (logGamma 0.5))
    , testCase "impossible values" $ do
        logDensity (Beta 2 3) 1.5 @?= -infinity
        logDensity (Gamma 2 3) (-1) @?= -infinity
        logDensity (Bernoulli 1) False @?= -infinity
    , testProperty "densities at the edge of the range"
        $ once
        $ approxListProperty
          Tolerance{relative = 0, absolute = 1e-13}
          [0, 0, 0]
          [logDensity (Beta 1 1) 0, logDensity (Beta 1 1) 1, logDensity (Gamma 1 1) 0]
    , continuous (Normal 1.5 2) (-20, 23) 1.5 4
    , continuous (Beta 2 3) (0, 1) 0.4 0.04
    , continuous (Gamma 3 2) (0, 40) 1.5 0.75
    , testProperty "Gamma with a shape below 1" $ moments (Gamma 0.3 2) 0.15 0.075
    , testProperty "Beta with shapes below 1" $ moments (Beta 0.3 0.2) 0.6 0.16
    , testProperty "Bernoulli"
        $ once
        $ meanIs 0.3 [if x then 1 else 0 | x <- draws (Bernoulli 0.3)]
    , testCase "Beta with tiny shapes stays between 0 and 1" $
        assertBool "" (all (\x -> x >= 0 && x <= 1) (draws (Beta 1e-4 1e-4)))
    ]
  where
    infinity = 1 / 0
    draws :: Dist a -> [a]
    draws dist = evalRand (replicateM 40000 (draw dist)) (seeded 11)
    continuous dist (from, to) mean variance =
      testGroup
        (show dist)
        [ testProperty "density adds up to 1 with the right mean"
            $ once
            $ approxListProperty
              Tolerance{relative = 1e-5, absolute = 1e-5}
              [1, mean]
              [integrate density, integrate (\x -> x * density x)]
        , testProperty "samples have the right mean and variance" $ moments dist mean variance
        ]
      where
        density = exp . logDensity dist
        integrate f =
          let count = 20000 :: Int
              width = (to - from) / fromIntegral count
           in width * sum [f (from + (fromIntegral i + 0.5) * width) | i <- [0 .. count - 1]]
    moments dist mean variance =
      once $
        let xs = draws dist
         in meanIs mean xs .&&. meanIs variance [(x - mean) * (x - mean) | x <- xs]

-- | The mean of independent samples is within 4 standard errors.
meanIs :: Double -> [Double] -> Property
meanIs expected = maybe (property False) (withinStdErrors 4 expected) . estimateMean

run :: Rand (Either ModelError a) -> IO a
run action = either (assertFailure . show) pure (evalRand action (seeded 5))

failure :: Either ModelError a -> Maybe ModelError
failure = either Just (const Nothing)

modelTests :: TestTree
modelTests =
  testGroup
    "models"
    [ testCase "a repeated name is an error in every algorithm" $
        problems (sample "x" (Bernoulli 0.5) >> sample "x" (Bernoulli 0.5))
          @?= [DuplicateName "x"]
    , testCase "invalid parameters are an error in every algorithm" $
        problems (observe (Bernoulli 1.5) True)
          @?= [InvalidDistribution "Bernoulli 1.5"]
    , testCase "enumeration refuses continuous choices" $
        failure (enumerate (sample "x" (Normal 0 1))) @?= Just (NotEnumerable "x")
    , testCase "contradictory observations are reported" $
        failure
          (evalRand (metropolisHastings 100 (observe (Bernoulli 0) True)) (seeded 1))
          @?= Just NoPossibleOutcome
    , testCase "a model without choices has one outcome" $ do
        chain <- run (metropolisHastings 10 (pure 'a'))
        nub (samples chain) @?= "a"
    , testCase "the prior ignores observations and factors" $ do
        with <- run (prior 100 (conversionRate [True, True, True]))
        without <- run (prior 100 (conversionRate []))
        with @?= without
    , testCase "long models built from the left don't slow down" $ do
        let steps = iterate (>> factor mempty) (pure ()) !! 100000
        results <- run (importance 1 steps)
        length results @?= 1
    ]
  where
    problems model =
      nub . concatMap (maybe [] pure) $
        [ failure (evalRand (prior 1 model) (seeded 1))
        , failure (evalRand (importance 1 model) (seeded 1))
        , failure (evalRand (metropolisHastings 1 model) (seeded 1))
        , failure (enumerate model)
        ]

conversionRate :: [Bool] -> Model Double
conversionRate visits = do
  rate <- sample "rate" (Beta 1 1)
  mapM_ (observe (Bernoulli rate)) visits
  pure rate

-- | An unknown mean with a normal prior, seen through noise of a known size.
noisyMean :: [Double] -> Model Double
noisyMean seen = do
  mean <- sample "mean" (Normal 1 2)
  mapM_ (observe (Normal mean 1.5)) seen
  pure mean

posteriorTests :: TestTree
posteriorTests =
  testGroup
    "posteriors match closed forms"
    [ matches "Beta-Bernoulli" (conversionRate visits) betaMean (betaMean * (1 - betaMean) / 13)
    , matches "Normal-Normal" (noisyMean seen) normalMean (1 / precision)
    , testCase "evidence for Beta-Bernoulli" $ do
        results <- run (importance 40000 (conversionRate visits))
        -- The probability of one particular order: a beta function.
        let exact = logGamma 8 + logGamma 4 - logGamma 12
            actual = logEvidence results
        assertBool (show (exact, actual)) (abs (exact - actual) < 0.03)
    ]
  where
    -- 7 of 10 visits converted.
    visits = replicate 7 True <> replicate 3 False
    betaMean = (1 + 7) / (1 + 1 + 10)
    seen = [2.1, 3.4, 2.8, 1.9]
    precision = 1 / 4 + 4 / 2.25
    normalMean = (1 / 4 + sum seen / 2.25) / precision
    matches name model mean variance =
      testGroup
        name
        [ testCase "importance sampling" $ do
            results <- run (importance 40000 model)
            case normalize results of
              Nothing -> assertFailure "no possible outcomes"
              Just weighted ->
                check (weightedSize weighted) (`expectation` weighted)
        , testCase "Metropolis-Hastings" $ do
            chain <- drop 1000 . samples <$> run (metropolisHastings 60000 model)
            check (chainSize chain) (\f -> expectation f (equally chain))
        ]
      where
        check size average = do
          assertBool ("effective size was " <> show size) (size > 1000)
          near "mean" mean (average id) (sqrt (variance / size))
          -- For a distribution close to normal, the variance of the squared
          -- deviation is about 2 * variance ^ 2.
          near
            "variance"
            variance
            (average (\x -> (x - mean) * (x - mean)))
            (variance * sqrt (2 / size))

near :: String -> Double -> Double -> Double -> Assertion
near what expected actual stdErr =
  assertBool
    (what <> ": expected " <> show expected <> ", got " <> show actual <> " +- " <> show stdErr)
    (abs (expected - actual) <= 4 * stdErr)

-- | The number of choices depends on the first one, and the last choice keeps
-- its name but changes its distribution.
branching :: Model (Bool, Bool)
branching = do
  long <- sample "long" (Bernoulli 0.4)
  when long $ do
    a <- sample "a" (Bernoulli 0.7)
    b <- sample "b" (Bernoulli 0.2)
    observe (Bernoulli (if a == b then 0.9 else 0.3)) True
  end <- sample "end" (Bernoulli (if long then 0.8 else 0.1))
  factor (LogWeight (if end then log 2 else 0))
  pure (long, end)

changingTests :: TestTree
changingTests =
  testGroup
    "models whose choices change"
    [ testCase "importance sampling matches enumeration" $ do
        results <- run (importance 40000 branching)
        weighted <- maybe (assertFailure "no outcomes") pure (normalize results)
        compareWith (const (weightedSize weighted)) (`probability` weighted)
    , testCase "Metropolis-Hastings matches enumeration" $ do
        chain <- drop 1000 . samples <$> run (metropolisHastings 200000 branching)
        compareWith
          (\test -> chainSize [if test x then 1 else 0 | x <- chain])
          (`probability` equally chain)
    , testCase "a name may change type between runs" $ do
        -- The normal choice never affects the probability of the first one.
        let model = do
              numeric <- sample "numeric" (Bernoulli 0.3)
              if numeric
                then void (sample "x" (Normal 0 1))
                else void (sample "x" (Bernoulli 0.5))
              pure numeric
        chain <- samples <$> run (metropolisHastings 60000 model)
        let indicators = [if x then 1 else 0 | x <- chain]
        near
          "probability"
          0.3
          (expectation id (equally indicators))
          (sqrt (0.21 / chainSize indicators))
    ]
  where
    compareWith
      :: (((Bool, Bool) -> Bool) -> Double) -> (((Bool, Bool) -> Bool) -> Double) -> Assertion
    compareWith size estimated = do
      exact <- either (assertFailure . show) pure (enumerate branching)
      weights <- maybe (assertFailure "no outcomes") pure (normalize exact)
      mapM_
        ( \outcome -> do
            let p = probability (== outcome) weights
            near
              (show outcome)
              p
              (estimated (== outcome))
              (sqrt (p * (1 - p) / size (== outcome)))
        )
        [(a, b) | a <- [False, True], b <- [False, True]]

summaryTests :: TestTree
summaryTests =
  testGroup
    "summaries"
    [ testProperty "weights far too small to represent still work"
        $ once
        $ approxListProperty
          Tolerance{relative = 1e-9, absolute = 0}
          [0.5, 0.5]
          (maybe [] (map snd) (normalize [((), LogWeight (-5000)), ((), LogWeight (-5000))]))
    , testCase "impossible results can't be normalized" $
        normalize [('a', LogWeight (-1 / 0))] @?= Nothing
    , testCase "no results can't be normalized" $
        normalize ([] :: [(Char, LogWeight)]) @?= Nothing
    , testCase "credible interval" $
        credibleInterval 0.9 (equally [1 .. 100]) @?= Just (5, 95)
    , testCase "credible interval respects weights" $
        credibleInterval 0.5 [(3, 0.1), (1, 0.1), (2, 0.8)] @?= Just (2, 2)
    , testProperty "equal weights are worth their number" $ \(Positive n) ->
        close (fromIntegral n) (weightedSize (equally (replicate n ())))
    , testCase "one dominant weight is worth about one result" $
        assertBool "" (weightedSize [((), 0.999), ((), 0.0005), ((), 0.0005)] < 1.01)
    , testCase "independent values are worth about their number" $ do
        let size = chainSize (evalRand (replicateM 10000 (draw (Normal 0 1))) (seeded 9))
        assertBool (show size) (size > 8000)
    , testCase "a slowly moving chain is worth much less" $ do
        -- Each value is 0.9 times the last one plus noise. In theory the
        -- effective size is the length times (1 - 0.9) / (1 + 0.9).
        let noise = evalRand (replicateM 100000 (draw (Normal 0 1))) (seeded 9)
            size = chainSize (scanl (\x e -> 0.9 * x + e) 0 noise)
            theory = 100000 / 19
        assertBool (show size) (abs (size - theory) < 0.2 * theory)
    ]
