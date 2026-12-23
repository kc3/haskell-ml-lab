-- | Compare two versions of a page by how many visitors they convert.
module Main (main) where

import BayesDSL
import Data.Word (Word64)
import ML.Core.RNG (Rand, evalRand, seeded)
import Options.Applicative hiding (Failure, Success)
import System.Exit (die)
import Text.Printf (printf)

data Options = Options
  { groupA :: Group
  , groupB :: Group
  , runs :: Int
  , seed :: Word64
  }

data Group = Group
  { conversions :: Int
  , visitors :: Int
  }

options :: Parser Options
options =
  Options
    <$> (Group <$> count "conversions-a" 120 <*> count "visitors-a" 1000)
    <*> (Group <$> count "conversions-b" 150 <*> count "visitors-b" 1000)
    <*> count "runs" 100000
    <*> option auto (long "seed" <> metavar "N" <> value 1 <> showDefault)
  where
    count name initial =
      option auto (long name <> metavar "N" <> value initial <> showDefault)

-- | The conversion rates of both versions. Every rate is equally likely at
-- first.
comparison :: Group -> Group -> Model (Double, Double)
comparison a b = do
  rateA <- sample "rate A" (Beta 1 1)
  rateB <- sample "rate B" (Beta 1 1)
  observeGroup rateA a
  observeGroup rateB b
  pure (rateA, rateB)

-- | The same as observing each visitor in turn, but in one step.
observeGroup :: Double -> Group -> Model ()
observeGroup rate group =
  factor . LogWeight $
    fromIntegral (conversions group) * logDensity (Bernoulli rate) True
      + fromIntegral (visitors group - conversions group) * logDensity (Bernoulli rate) False

main :: IO ()
main = do
  chosen <-
    execParser (info (options <**> helper) (progDesc "Compare two conversion rates"))
  mapM_ checkGroup [groupA chosen, groupB chosen]
  let model = comparison (groupA chosen) (groupB chosen)
      solve :: Rand (Either ModelError a) -> IO a
      solve inference = either (die . show) pure (evalRand inference (seeded (seed chosen)))

  printf
    "exact mean rates: A %.4f, B %.4f\n"
    (exactMean (groupA chosen))
    (exactMean (groupB chosen))

  weighted <- solve (importance (runs chosen) model)
  results <- maybe (die "No outcome fits the data.") pure (normalize weighted)
  printf "\nimportance sampling, %d runs\n" (runs chosen)
  printf "  effective sample size  %.0f\n" (weightedSize results)
  describe results

  chain <- solve (metropolisHastings (runs chosen) model)
  -- The first tenth may still depend on the starting point.
  let kept = drop (runs chosen `div` 10) (samples chain)
  printf "\nMetropolis-Hastings, %d steps\n" (runs chosen)
  printf "  effective sample size  %.0f\n" (chainSize (map (uncurry subtract) kept))
  printf "  accepted changes       %.1f%%\n" (100 * acceptance chain)
  describe (equally kept)
  where
    exactMean group =
      fromIntegral (conversions group + 1) / fromIntegral (visitors group + 2) :: Double

checkGroup :: Group -> IO ()
checkGroup group
  | conversions group < 0 || conversions group > visitors group =
      die "Conversions must be between 0 and the number of visitors."
  | otherwise = pure ()

describe :: [((Double, Double), Double)] -> IO ()
describe results = do
  summarize "rate A" fst
  summarize "rate B" snd
  summarize "B minus A" (uncurry subtract)
  printf
    "  probability that B is better  %.1f%%\n"
    (100 * probability (uncurry (<)) results)
  where
    summarize :: String -> ((Double, Double) -> Double) -> IO ()
    summarize name f =
      case credibleInterval 0.95 [(f r, w) | (r, w) <- results] of
        Nothing -> putStrLn "  no results"
        Just (low, high) ->
          printf
            "  %-10s  mean %7.4f   95%% interval %7.4f to %7.4f\n"
            name
            (expectation f results)
            low
            high
