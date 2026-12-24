{-# LANGUAGE DataKinds #-}

-- | Compare attention with a fully connected network on a recall task.
module Main (main) where

import Control.Category ((>>>))
import Control.Monad (forM_, when)
import Data.Vector (Vector)
import Data.Vector qualified as V
import Data.Vector.Storable qualified as S
import Data.Word (Word64)
import ML.Core.Metrics (accuracy)
import ML.Core.RNG (evalRand, seeded, splitGen)
import OpticAD (Diff)
import Options.Applicative
import Text.Printf (printf)
import TypedNN
import TypedNN.Datasets

-- | 6 positions with 12 inputs, 16 numbers per position inside the model, 32
-- hidden units and 4 classes.
type Attentive = SequenceModel 6 12 16 32 4

-- | The same input as one long vector.
type Connected = '[72, 32, 4]

data Options = Options
  { examples :: Int
  , epochs :: Int
  , seed :: Word64
  }

options :: Parser Options
options =
  Options
    <$> number "examples" 2000 "Training examples"
    <*> number "epochs" 10 "Passes over the data"
    <*> number "seed" 1 "Seed for all randomness"
  where
    number name initial text =
      option auto (long name <> metavar "N" <> value initial <> showDefault <> help text)

main :: IO ()
main = do
  chosen <-
    execParser (info (options <**> helper) (progDesc "Learn to look up values by key"))
  let (training, test, attentive0, connected0, shuffles) =
        flip evalRand (seeded (seed chosen)) $ do
          trainingGen <- splitGen
          testGen <- splitGen
          attentiveGen <- splitGen
          connectedGen <- splitGen
          shuffleGen <- splitGen
          pure
            ( evalRand (recall (examples chosen)) trainingGen
            , evalRand (recall 2000) testGen
            , evalRand initializeSequence attentiveGen :: Attentive
            , evalRand (initialize Tanh) connectedGen :: Model Connected
            , shuffleGen
            )
      attentiveRuns = map snd (descend config sequenceLoss training shuffles attentive0)
      connectedRuns = map trained (train config (V.map flat training) shuffles connected0)
      runs = take (epochs chosen) (zip3 [1 :: Int ..] attentiveRuns connectedRuns)
  printf
    "parameters: attention %d, fully connected %d\n\n"
    (S.length (flatten attentive0))
    (S.length (flatten (params connected0)))
  putStrLn "         attention           fully connected"
  putStrLn "epoch   training    test    training    test"
  forM_ runs $ \(n, attentive, connected) ->
    when (n == 1 || n `mod` max 1 (epochs chosen `div` 5) == 0 || n == epochs chosen) $
      printf
        "%5d    %s  %s     %s  %s\n"
        n
        (score (predictSequence attentive) training)
        (score (predictSequence attentive) test)
        (score (predict connected . flattenMat) training)
        (score (predict connected . flattenMat) test)
  forM_ (take 1 (reverse runs)) $ \(_, attentive, _) ->
    forM_ (V.take 3 test) (explain attentive)
  where
    config = Config (adam 0.003) 32
    flat (x, true) = (flattenMat x, true)

-- | The loss for one example.
sequenceLoss :: (Mat 6 12, Label 4) -> Diff Attentive Double
sequenceLoss (x, true) = withInput x >>> sequenceForward >>> softmaxCrossEntropy true

score :: (Mat 6 12 -> Label 4) -> Vector (Mat 6 12, Label 4) -> String
score model labelled =
  either (const "  n/a ") (printf "%5.1f%%" . (* 100)) $
    accuracy (map (model . fst) (V.toList labelled)) (map snd (V.toList labelled))

-- | Show where the last position looks for its answer.
explain :: Attentive -> (Mat 6 12, Label 4) -> IO ()
explain model (x, true) = do
  printf
    "\nwhat is stored under key %d? answer %d, correct %d\n"
    (position (keyPart 5))
    (labelIndex (predictSequence model x))
    (labelIndex true)
  forM_ [0 .. 4] $ \i ->
    printf
      "  key %d, value %d   attention %5.1f%%\n"
      (position (keyPart i))
      (position (S.drop 8 (rowOf 12 i (matElements x))))
      (100 * (rowOf 6 5 shares S.! i))
  printf "  the question itself  attention %5.1f%%\n" (100 * (rowOf 6 5 shares S.! 5))
  where
    shares = matElements (attentionWeights model x)
    keyPart i = S.take 8 (rowOf 12 i (matElements x))
    position = S.maxIndex
    rowOf width i = S.take width . S.drop (i * width)
