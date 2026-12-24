{-# LANGUAGE DataKinds #-}
{-# LANGUAGE DerivingStrategies #-}
{-# LANGUAGE ExplicitNamespaces #-}

-- | A single-head attention block, and a small model that uses it to classify
-- sequences.
--
-- A sequence of @n@ positions with @d@ numbers each is a @'Mat' n d@, with one
-- row per position.
module TypedNN.Attention
  ( -- * Models
    SequenceModel (..)
  , initializeSequence
  , sequenceLogits
  , predictSequence
  , attentionWeights

    -- * Parameters
  , Attention (..)
  , Block (..)

    -- * Differentiable parts
  , sequenceForward
  , block
  , attend
  , denseRows
  , softmaxRows
  , matProduct
  )
where

import Control.Category ((>>>))
import Data.Vector.Storable qualified as S
import GHC.TypeLits (KnownNat, Nat, type (<=))
import ML.Core.Math (logSumExp)
import ML.Core.RNG (Rand)
import OpticAD (Additive (..), Diff (..), evaluate)
import TypedNN.Network (Dense (..), randomDense)
import TypedNN.Parameters
import TypedNN.Tensor

-- | The weights of one attention head for positions of @d@ numbers.
data Attention (d :: Nat) = Attention
  { queryWeights :: !(Mat d d)
  -- ^ What each position looks for.
  , keyWeights :: !(Mat d d)
  -- ^ What each position can be found by.
  , valueWeights :: !(Mat d d)
  -- ^ What each position passes on.
  }
  deriving stock (Eq, Show)

-- | Attention, followed by a small network with @h@ hidden units that is
-- applied to each position separately.
data Block (d :: Nat) (h :: Nat) = Block
  { attention :: !(Attention d)
  , expand :: !(Dense d h)
  , contract :: !(Dense h d)
  }
  deriving stock (Eq, Show)

-- | A classifier for sequences of exactly @n@ positions. Each position has @i@
-- inputs, which become @d@ numbers inside the model. There are @o@ classes.
data SequenceModel (n :: Nat) (i :: Nat) (d :: Nat) (h :: Nat) (o :: Nat) = SequenceModel
  { embedding :: !(Dense i d)
  , positions :: !(Mat n d)
  -- ^ Added to each position, so that the model can tell them apart.
  , body :: !(Block d h)
  , readout :: !(Dense d o)
  -- ^ Applied to the last position.
  }
  deriving stock (Eq, Show)

instance (KnownNat d) => Additive (Attention d) where
  zero = Attention zero zero zero
  (^+^) = zipParamsWith (+)

instance (KnownNat d) => Parameters (Attention d) where
  mapParams f (Attention q k v) = Attention (mapParams f q) (mapParams f k) (mapParams f v)
  zipParamsWith f (Attention q k v) (Attention q' k' v') =
    Attention (zipParamsWith f q q') (zipParamsWith f k k') (zipParamsWith f v v')
  arrays (Attention q k v) = arrays q <> arrays k <> arrays v
  takeArrays = Attention <$> takeArrays <*> takeArrays <*> takeArrays

instance (KnownNat d, KnownNat h) => Additive (Block d h) where
  zero = Block zero zero zero
  (^+^) = zipParamsWith (+)

instance (KnownNat d, KnownNat h) => Parameters (Block d h) where
  mapParams f (Block a e c) = Block (mapParams f a) (mapParams f e) (mapParams f c)
  zipParamsWith f (Block a e c) (Block a' e' c') =
    Block (zipParamsWith f a a') (zipParamsWith f e e') (zipParamsWith f c c')
  arrays (Block a e c) = arrays a <> arrays e <> arrays c
  takeArrays = Block <$> takeArrays <*> takeArrays <*> takeArrays

instance
  (KnownNat n, KnownNat i, KnownNat d, KnownNat h, KnownNat o)
  => Additive (SequenceModel n i d h o)
  where
  zero = SequenceModel zero zero zero zero
  (^+^) = zipParamsWith (+)

instance
  (KnownNat n, KnownNat i, KnownNat d, KnownNat h, KnownNat o)
  => Parameters (SequenceModel n i d h o)
  where
  mapParams f (SequenceModel e p b r) =
    SequenceModel (mapParams f e) (mapParams f p) (mapParams f b) (mapParams f r)
  zipParamsWith f (SequenceModel e p b r) (SequenceModel e' p' b' r') =
    SequenceModel
      (zipParamsWith f e e')
      (zipParamsWith f p p')
      (zipParamsWith f b b')
      (zipParamsWith f r r')
  arrays (SequenceModel e p b r) = arrays e <> arrays p <> arrays b <> arrays r
  takeArrays = SequenceModel <$> takeArrays <*> takeArrays <*> takeArrays <*> takeArrays

-- | Choose random weights and zero biases.
initializeSequence
  :: forall n i d h o
   . (KnownNat n, KnownNat i, KnownNat d, KnownNat h, KnownNat o)
  => Rand (SequenceModel n i d h o)
initializeSequence =
  SequenceModel
    <$> randomDense 1
    <*> randomMat spread
    <*> (Block <$> heads <*> randomDense 1 <*> randomDense 1)
    <*> randomDense 1
  where
    heads = Attention <$> randomMat spread <*> randomMat spread <*> randomMat spread
    spread = 1 / sqrt (fromIntegral (dimension @d))

-- | The scores a model gives to each class, before softmax.
sequenceLogits
  :: (KnownNat n, KnownNat i, KnownNat d, KnownNat h, KnownNat o, 1 <= n)
  => SequenceModel n i d h o
  -> Mat n i
  -> Vec o
sequenceLogits model x = evaluate sequenceForward (model, x)

-- | The class with the highest score.
predictSequence
  :: (KnownNat n, KnownNat i, KnownNat d, KnownNat h, KnownNat o, 1 <= n, 1 <= o)
  => SequenceModel n i d h o
  -> Mat n i
  -> Label o
predictSequence model = largest . sequenceLogits model

-- | How much each position (row) uses each other position (column). Every row
-- adds up to 1.
attentionWeights
  :: (KnownNat n, KnownNat i, KnownNat d)
  => SequenceModel n i d h o
  -> Mat n i
  -> Mat n n
attentionWeights model x = evaluate (similarity >>> softmaxRows) (queries, keys)
  where
    embedded = evaluate denseRows (embedding model, x) ^+^ positions model
    queries = matMul embedded (queryWeights (attention (body model)))
    keys = matMul embedded (keyWeights (attention (body model)))

-- | A whole model as a differentiable function of its parameters and input.
sequenceForward
  :: (KnownNat n, KnownNat i, KnownNat d, KnownNat h, KnownNat o, 1 <= n)
  => Diff (SequenceModel n i d h o, Mat n i) (Vec o)
sequenceForward = Diff $ \(SequenceModel e p b r, x) ->
  let (embedded, backEmbedding) = runDiff denseRows (e, x)
      (hidden, backBlock) = runDiff block (b, embedded ^+^ p)
      (scores, backReadout) = runDiff denseRows (r, outer one (lastRow hidden))
   in ( lastRow scores
      , \dy ->
          let (dr, dLast) = backReadout (outer one dy)
              (db, dEmbedded) = backBlock (outer lastPosition (lastRow dLast))
              (de, dx) = backEmbedding dEmbedded
           in -- Positions are added to the embedding, so both have the same
              -- gradient.
              (SequenceModel de dEmbedded db dr, dx)
      )
  where
    -- A sequence with a single position.
    one = replicateVec 1 :: Vec 1
    lastPosition = oneHot lastLabel

-- | One block. Each part adds to its input instead of replacing it, which
-- makes training easier.
block
  :: (KnownNat n, KnownNat d, KnownNat h) => Diff (Block d h, Mat n d) (Mat n d)
block = Diff $ \(Block a e c, x) ->
  let (attended, backAttend) = runDiff attend (a, x)
      middle = x ^+^ attended
      (expanded, backExpand) = runDiff denseRows (e, middle)
      active = mapMat tanh expanded
      (contracted, backContract) = runDiff denseRows (c, active)
   in ( middle ^+^ contracted
      , \dy ->
          let (dc, dActive) = backContract dy
              dExpanded = zipMatWith (\d t -> d * (1 - t * t)) dActive active
              (de, dMiddle) = backExpand dExpanded
              dMiddle' = dy ^+^ dMiddle
              (da, dx) = backAttend dMiddle'
           in (Block da de dc, dMiddle' ^+^ dx)
      )

-- | Attention: every position takes a weighted average of values from all
-- positions. The weights depend on how well its query matches their keys.
--
-- With one head, the usual output projection adds nothing that the value
-- weights can't do, so there isn't one.
attend :: (KnownNat n, KnownNat d) => Diff (Attention d, Mat n d) (Mat n d)
attend = Diff $ \(Attention wq wk wv, x) ->
  let (queries, backQueries) = runDiff matProduct (x, wq)
      (keys, backKeys) = runDiff matProduct (x, wk)
      (values, backValues) = runDiff matProduct (x, wv)
      (shares, backShares) = runDiff (similarity >>> softmaxRows) (queries, keys)
      (output, backOutput) = runDiff matProduct (shares, values)
   in ( output
      , \dy ->
          let (dShares, dValues) = backOutput dy
              (dQueries, dKeys) = backShares dShares
              (dx1, dq) = backQueries dQueries
              (dx2, dk) = backKeys dKeys
              (dx3, dv) = backValues dValues
           in (Attention dq dk dv, dx1 ^+^ dx2 ^+^ dx3)
      )

-- | How well each query (row) matches each key (column). Dividing by the
-- square root of the size keeps the scores from growing with it.
similarity
  :: forall n d. (KnownNat n, KnownNat d) => Diff (Mat n d, Mat n d) (Mat n n)
similarity = Diff $ \(queries, keys) ->
  ( mapMat (* factor) (matMul queries (transposeMat keys))
  , \dy ->
      let d = mapMat (* factor) dy
       in (matMul d keys, matMul (transposeMat d) queries)
  )
  where
    factor = 1 / sqrt (fromIntegral (dimension @d))

-- | Multiply two matrices.
matProduct
  :: (KnownNat r, KnownNat k, KnownNat c) => Diff (Mat r k, Mat k c) (Mat r c)
matProduct = Diff $ \(a, b) ->
  (matMul a b, \dy -> (matMul dy (transposeMat b), matMul (transposeMat a) dy))

-- | Turn each row of scores into positive shares that add up to 1.
softmaxRows :: (KnownNat r, KnownNat c) => Diff (Mat r c) (Mat r c)
softmaxRows = Diff $ \scores ->
  let shares = mapRows softmax scores
   in (shares, zipRowsWith pull shares)
  where
    softmax row = let total = logSumExp (toVector row) in mapVec (\s -> exp (s - total)) row
    pull share dy =
      let average = S.sum (toVector (zipVecWith (*) share dy))
       in zipVecWith (\p d -> p * (d - average)) share dy

-- | Apply the same layer to every position.
denseRows
  :: (KnownNat n, KnownNat i, KnownNat o) => Diff (Dense i o, Mat n i) (Mat n o)
denseRows = Diff $ \(Dense w b, x) ->
  ( matMul x (transposeMat w) ^+^ outer ones b
  , \dy ->
      ( Dense (matMul (transposeMat dy) x) (transposedMatVec dy ones)
      , matMul dy w
      )
  )
  where
    ones = replicateVec 1
