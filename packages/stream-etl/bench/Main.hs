{-# LANGUAGE OverloadedStrings #-}

module Main (main) where

import Data.List (foldl')
import Data.Vector.Storable qualified as S
import StreamETL
import Test.Tasty.Bench

main :: IO ()
main =
  defaultMain
    [ bench "parse one line of 4 values" $
        nf (parseLine (csvReading 4)) (Line 1 "sensor-1,1000,1,1.25,-2.5,3.75,5" False)
    , bgroup
        "1000 updates of 4 values"
        [ bench ("window of " <> show size) $
            whnf (fmap average . summary . fill size) values
        | size <- [10, 100, 1000]
        ]
    ]
  where
    values = [S.fromList [x, x * 2, x * 3, x * 4] | x <- [1 .. 1000]]
    fill size = foldl' (\w x -> push (moments x) w) (emptyWindow size)
