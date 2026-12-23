{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE DataKinds #-}

-- | Raw sensor files in, evaluated classifiers out.
module Main (main) where

import Control.Monad (unless, when)
import Data.Conduit.Combinators qualified as C
import Data.List.NonEmpty (nonEmpty)
import Data.Vector (Vector)
import Data.Vector qualified as V
import Data.Word (Word64)
import ML.Core.RNG (evalRand, runRand, seeded, splitGen)
import Occupancy
import Options.Applicative
import StreamETL (Config (..), Features (..), Reading (..), defaultConfig)
import System.Exit (die)
import System.IO (IOMode (ReadMode), withBinaryFile)
import Text.Printf (printf)
import TypedNN hiding (Config (..))
import TypedNN qualified as NN

data Options = Options
  { trainingFile :: FilePath
  , testFile :: FilePath
  , epochs :: Int
  , seed :: Word64
  }

options :: Parser Options
options =
  Options
    <$> strOption (path "training" "examples/data/datatraining.txt" "Readings to learn from")
    <*> strOption (path "test" "examples/data/datatest2.txt" "Later readings to test on")
    <*> option auto (setting "epochs" 20 "Passes over the training data")
    <*> option auto (setting "seed" 1 "Seed for all randomness")
  where
    path name initial text =
      long name <> metavar "FILE" <> value initial <> showDefault <> help text
    setting name initial text =
      long name <> metavar "N" <> value initial <> showDefault <> help text

main :: IO ()
main = do
  chosen <-
    execParser (info (options <**> helper) (progDesc "Predict whether a room is occupied"))
  training <- loadFile "training" (trainingFile chosen)
  test <- loadFile "test" (testFile chosen)

  let times = map (time . reading) . rows
  unless (maximum (0 : times training) < minimum (maxBound : times test)) $
    die "The test readings must all be later than the training readings."

  let raw loaded = [(featureVector row, target (reading row)) | row <- rows loaded]
  scaling <-
    maybe (die "There are no training readings.") (pure . fitScaling) $
      nonEmpty (map fst (raw training))
  let prepare loaded = toExamples @FeatureCount [(applyScaling scaling x, c) | (x, c) <- raw loaded]
  (trainingSet, testSet) <-
    maybe (die "The features don't fit the model.") pure $
      (,) <$> prepare training <*> prepare test

  let known = classes trainingSet
      actual = classes testSet
      common = if 2 * sum known > length known then 1 else 0
      row name (onTraining, onTest) =
        printScores name (scores onTraining known) (scores onTest actual)
  putStrLn ""
  printf "%-24s %8s   %s\n" "" "training" "------------ test ------------"
  printf "%-24s %8s   %8s  %9s  %7s\n" "model" "accuracy" "accuracy" "precision" "recall"
  row "most common class" (common <$ known, common <$ actual)
  row "logistic regression" (learn @'[FeatureCount, 2] chosen trainingSet testSet)
  row "one hidden layer of 16" (learn @'[FeatureCount, 16, 2] chosen trainingSet testSet)

loadFile :: String -> FilePath -> IO Loaded
loadFile name path = do
  loaded <- withBinaryFile path ReadMode (loadReadings config . C.sourceHandle)
  printf
    "%-9s %6d readings, %d rejected (%s)\n"
    (name <> ":")
    (length (rows loaded))
    (length (rejections loaded))
    path
  when (null (rows loaded)) $ die ("No usable readings in " <> path)
  pure loaded
  where
    -- Readings are about a minute apart, so a window covers 15 minutes.
    config = defaultConfig{workers = 4, window = 15, headerLines = 1}

classes :: Vector (x, Label n) -> [Int]
classes = map (labelIndex . snd) . V.toList

-- | Train a network of the given shape. The result is its predictions for the
-- training examples and for the test examples.
learn
  :: forall sizes
   . (KnownArch sizes)
  => Options
  -> Vector (Example sizes)
  -> Vector (Example sizes)
  -> ([Int], [Int])
learn chosen trainingSet testSet = (predictions trainingSet, predictions testSet)
  where
    predictions = map (labelIndex . predict final . fst) . V.toList
    (modelGen, shuffles) = runRand splitGen (seeded (seed chosen))
    model = evalRand (initialize Tanh) modelGen :: Model sizes
    history = train (NN.Config (adam 0.001) 32) trainingSet shuffles model
    final = case drop (epochs chosen - 1) history of
      progress : _ | epochs chosen > 0 -> trained progress
      _ -> model

printScores :: String -> Scores -> Scores -> IO ()
printScores name onTraining onTest =
  printf
    "%-24s %8s   %8s  %9s  %7s\n"
    name
    (percent (accuracyScore onTraining))
    (percent (accuracyScore onTest))
    (percent (precisionScore onTest))
    (percent (recallScore onTest))
  where
    percent :: Either e Double -> String
    percent = either (const "n/a") (printf "%.1f%%" . (* 100))
