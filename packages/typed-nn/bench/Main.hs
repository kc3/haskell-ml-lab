{-# LANGUAGE DataKinds #-}

module Main (main) where

import Control.Category ((>>>))
import Data.Vector qualified as V
import ML.Core.RNG (evalRand, seeded)
import OpticAD (zero)
import Test.Tasty.Bench
import TypedNN
import TypedNN.Datasets

main :: IO ()
main =
  defaultMain
    [ -- The results are strict arrays, so evaluating the constructor is enough.
      bgroup
        "128x128 kernels"
        [ bench "matVec" $ whnf (matVec matrix) vector
        , bench "transposedMatVec" $ whnf (transposedMatVec matrix) vector
        , bench "outer" $ whnf (outer vector :: Vec 128 -> Mat 128 128) vector
        ]
    , bgroup
        "2-32-3 network"
        [ bench "output for one example" $ whnf (logits model) (fst (V.head examples))
        , bench "gradient for one example" $
            whnf (snd . lossAndGradient model) (V.take 1 examples)
        , bench "gradient for a batch of 32" $
            whnf (snd . lossAndGradient model) (V.take 32 examples)
        , bench "Adam update" $ whnf (fst . update (adam 0.01) (params model)) (zero, start)
        ]
    , bgroup
        "attention model, 6 positions of 16 numbers"
        [ bench "output for one example" $
            whnf (sequenceLogits attentive) (fst (V.head sequences))
        , bench "gradient for one example" $
            whnf (snd . meanGradient sequenceLoss (V.take 1 sequences)) attentive
        ]
    ]
  where
    matrix = replicateMat 0.5 :: Mat 128 128
    vector = replicateVec 0.25 :: Vec 128
    model = evalRand (initialize Tanh) (seeded 1) :: Model '[2, 32, 3]
    examples = evalRand (spiral 100) (seeded 2)
    attentive = evalRand initializeSequence (seeded 1) :: SequenceModel 6 12 16 32 4
    sequences = evalRand (recall 1) (seeded 2)
    sequenceLoss (x, true) = withInput x >>> sequenceForward >>> softmaxCrossEntropy true
