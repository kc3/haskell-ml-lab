{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE DataKinds #-}

-- | Train a small classifier and report its progress.
module Main (main) where

import Control.Monad (forM_, when)
import Data.Vector (Vector)
import Data.Word (Word64)
import ML.Core.RNG (Rand, evalRand, runRand, seeded, splitGen)
import Options.Applicative
import Text.Printf (printf)
import TypedNN
import TypedNN.Datasets

data Options = Options
  { problem :: Problem
  , epochs :: Int
  , seed :: Word64
  , output :: Maybe FilePath
  }

data Problem = Xor | Spiral

options :: Parser Options
options =
  Options
    <$> hsubparser
      ( command "xor" (info (pure Xor) (progDesc "Learn exclusive or"))
          <> command "spiral" (info (pure Spiral) (progDesc "Separate three spiral arms"))
      )
    <*> option
      auto
      (long "epochs" <> metavar "N" <> value 100 <> showDefault <> help "Passes over the data")
    <*> option
      auto
      (long "seed" <> metavar "N" <> value 1 <> showDefault <> help "Seed for all randomness")
    <*> optional
      (strOption (long "save" <> metavar "FILE" <> help "Write the trained model to a file"))

main :: IO ()
main = do
  chosen <- execParser (info (options <**> helper) (progDesc "Train a small classifier"))
  case problem chosen of
    Xor -> run @'[2, 8, 2] chosen (Config (adam 0.05) 4) (pure xor) (pure xor)
    Spiral -> run @'[2, 32, 3] chosen (Config (adam 0.01) 32) (spiral 100) (spiral 100)

-- | Train on one set of examples and measure accuracy on another.
run
  :: forall sizes
   . (KnownArch sizes)
  => Options
  -> Config
  -> Rand (Vector (Example sizes))
  -> Rand (Vector (Example sizes))
  -> IO ()
run chosen config makeTraining makeTest = do
  putStrLn "epoch   loss     training  test"
  forM_ (zip history (drop 1 (map Just history) <> [Nothing])) $ \(progress, next) -> do
    let n = epoch progress
        final = null next
    when (n == 1 || n `mod` max 1 (epochs chosen `div` 10) == 0 || final) $
      printf
        "%5d   %.4f   %s    %s\n"
        n
        (meanLoss progress)
        (percent (accuracyOn (trained progress) training))
        (percent (accuracyOn (trained progress) test))
    when final $
      forM_ (output chosen) $ \path -> do
        save path (trained progress)
        putStrLn ("Saved the model to " <> path)
  where
    history = take (epochs chosen) (train config training shuffles model)
    ((training, test, model), shuffles) = flip runRand (seeded (seed chosen)) $ do
      -- Separate generators, so that changing one step doesn't affect another.
      trainingGen <- splitGen
      testGen <- splitGen
      modelGen <- splitGen
      pure
        ( evalRand makeTraining trainingGen
        , evalRand makeTest testGen
        , evalRand (initialize Tanh) modelGen :: Model sizes
        )
    percent = either (const "  n/a ") (printf "%5.1f%%" . (* 100))
