module Main (main) where

import MCTSLab
import MCTSLab.Connect4
import ML.Core.RNG (seeded)
import Test.Tasty.Bench

main :: IO ()
main =
  defaultMain
    [ bgroup
        "Connect 4 opening, 6 moves ahead"
        [ bench "minimax" $ whnf (score . minimax estimate 6 . gameTree) emptyBoard
        , bench "alpha-beta" $ whnf (score . alphaBeta estimate 6 . gameTree) emptyBoard
        ]
    , bench "Connect 4 opening, 1000 random games" $
        whnf (\s -> visits (search defaultExploration s (seeded 1) !! 1000)) emptyBoard
    ]
