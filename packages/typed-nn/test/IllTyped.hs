{-# LANGUAGE DataKinds #-}
{-# OPTIONS_GHC -fdefer-type-errors -Wno-deferred-type-errors #-}
{-# OPTIONS_GHC -fno-defer-typed-holes -fno-defer-out-of-scope-variables #-}

-- | Expressions GHC must reject, each beside a version it must accept.
module IllTyped
  ( layersDiffer
  , layersMatch
  , wrongArchitecture
  , rightArchitecture
  , wrongInput
  , rightInput
  , wrongLabel
  , rightLabel
  , wrongLength
  , rightLength
  , wrongAttention
  , rightAttention
  , coercedVector
  , coercedMatrix
  , unchangedVector
  )
where

import Data.Coerce (coerce)
import OpticAD (evaluate, zero)
import TypedNN

layersDiffer :: Params '[2, 3, 1]
layersDiffer = (zero :: Dense 2 3) :& (zero :: Dense 4 1) :& Output

layersMatch :: Params '[2, 3, 1]
layersMatch = (zero :: Dense 2 3) :& (zero :: Dense 3 1) :& Output

-- | Both networks have the same inputs and outputs. Only the hidden layers
-- differ.
wrongArchitecture :: Params '[2, 3, 1]
wrongArchitecture =
  fst (update (adam 0.1) (zero :: Params '[2, 4, 1]) (zero :: Params '[2, 3, 1], start))

rightArchitecture :: Params '[2, 3, 1]
rightArchitecture =
  fst (update (adam 0.1) (zero :: Params '[2, 3, 1]) (zero :: Params '[2, 3, 1], start))

model :: Model '[2, 3, 1]
model = Model Tanh zero

wrongInput :: Vec 1
wrongInput = logits model (replicateVec 0 :: Vec 3)

rightInput :: Vec 1
rightInput = logits model (replicateVec 0 :: Vec 2)

wrongLabel :: Label 4 -> Double
wrongLabel true = evaluate (softmaxCrossEntropy true) (replicateVec 0 :: Vec 3)

rightLabel :: Label 3 -> Double
rightLabel true = evaluate (softmaxCrossEntropy true) (replicateVec 0 :: Vec 3)

sequenceModel :: SequenceModel 3 2 4 5 2
sequenceModel = zero

wrongLength :: Vec 2
wrongLength = sequenceLogits sequenceModel (zero :: Mat 6 2)

rightLength :: Vec 2
rightLength = sequenceLogits sequenceModel (zero :: Mat 3 2)

wrongAttention :: Block 4 5
wrongAttention = Block (zero :: Attention 3) zero zero

rightAttention :: Block 4 5
rightAttention = Block (zero :: Attention 4) zero zero

coercedVector :: Vec 4
coercedVector = coerce (replicateVec 0 :: Vec 3)

-- | The same number of elements, but a different shape.
coercedMatrix :: Mat 3 2
coercedMatrix = coerce (replicateMat 0 :: Mat 2 3)

unchangedVector :: Vec 3
unchangedVector = coerce (replicateVec 0 :: Vec 3)
