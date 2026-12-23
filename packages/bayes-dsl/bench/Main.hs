module Main (main) where

import BayesDSL
import ML.Core.RNG (evalRand, seeded)
import Test.Tasty.Bench

main :: IO ()
main =
  defaultMain
    [ bgroup
        "1000 runs of a model with 100 observations"
        [ bench "prior" $ nf (solve (fmap sum) . prior 1000) model
        , bench "importance sampling" $
            nf (solve (fmap (sum . map (logWeight . snd))) . importance 1000) model
        , bench "Metropolis-Hastings" $
            nf (solve (fmap (sum . samples)) . metropolisHastings 1000) model
        ]
    ]
  where
    solve summarize action =
      either (error . show) id (summarize (evalRand action (seeded 1)))
    model = do
      rate <- sample "rate" (Beta 1 1)
      mapM_ (observe (Bernoulli rate)) (take 100 (cycle [True, False, False]))
      pure rate
