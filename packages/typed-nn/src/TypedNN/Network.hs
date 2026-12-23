{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE DerivingStrategies #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE TypeFamilies #-}
{-# LANGUAGE UndecidableInstances #-}
{-# LANGUAGE UndecidableSuperClasses #-}

-- | Fully connected networks, described by a type-level list of layer sizes.
module TypedNN.Network
  ( -- * Models
    Model (..)
  , Activation (..)
  , initialize
  , logits
  , predict

    -- * Parameters
  , Dense (..)
  , Params (..)
  , Input
  , Final
  , KnownArch (..)
  , mapParams
  , zipParamsWith
  , flatten
  , unflatten

    -- * Differentiable parts
  , forward
  , dense
  , activate
  )
where

import Control.Category (id, (>>>))
import Control.Monad.Trans.Class (lift)
import Control.Monad.Trans.State.Strict (StateT (..))
import Data.Functor.Identity (Identity (..))
import Data.Vector.Storable (Vector)
import Data.Vector.Storable qualified as S
import GHC.TypeLits (KnownNat, Nat, type (<=))
import ML.Core.RNG (Rand, normal)
import OpticAD (Additive (..), Diff (..), evaluate, exr, gradient, par)
import OpticAD qualified as AD
import TypedNN.Tensor
import Prelude hiding (id)

-- | The function applied after every layer except the last.
data Activation = Tanh | Sigmoid | Relu
  deriving stock (Bounded, Enum, Eq, Read, Show)

-- | A network with the given layer sizes, from input to output.
data Model (sizes :: [Nat]) = Model
  { activation :: !Activation
  -- ^ Used by every hidden layer.
  , params :: !(Params sizes)
  -- ^ The numbers that training changes.
  }
  deriving stock (Eq, Show)

-- | The weights and biases of one layer with @i@ inputs and @o@ outputs.
data Dense (i :: Nat) (o :: Nat) = Dense
  { weights :: !(Mat o i)
  -- ^ One row per output.
  , biases :: !(Vec o)
  -- ^ Added to each output.
  }
  deriving stock (Eq, Show)

-- | The parameters of every layer. A gradient has the same type, so it can
-- only be combined with parameters of the same architecture.
data Params (sizes :: [Nat]) where
  -- | The end of the network, which must have at least one output.
  Output :: (KnownNat n, 1 <= n) => Params '[n]
  -- | A layer followed by the rest of the network.
  (:&)
    :: (KnownNat i, KnownNat o)
    => !(Dense i o)
    -> !(Params (o : rest))
    -> Params (i : o : rest)

infixr 5 :&

deriving stock instance Eq (Params sizes)

deriving stock instance Show (Params sizes)

-- | The number of inputs to a network.
type family Input (sizes :: [Nat]) :: Nat where
  Input (n : _) = n

-- | The number of outputs from a network.
type family Final (sizes :: [Nat]) :: Nat where
  Final '[n] = n
  Final (_ : rest) = Final rest

-- | Lists of layer sizes that describe a network: at least one size, and at
-- least one output.
class (KnownNat (Final sizes), 1 <= Final sizes) => KnownArch (sizes :: [Nat]) where
  -- | Build parameters by running an action for each layer, from input to
  -- output.
  buildParams
    :: (Applicative f)
    => (forall i o. (KnownNat i, KnownNat o) => f (Dense i o))
    -> f (Params sizes)

  -- | The layer sizes as ordinary numbers.
  layerSizes :: [Int]

instance (KnownNat n, 1 <= n) => KnownArch '[n] where
  buildParams _ = pure Output
  layerSizes = [dimension @n]

instance
  (KnownNat i, KnownNat o, KnownArch (o : rest))
  => KnownArch (i : o : rest)
  where
  buildParams layer = (:&) <$> layer <*> buildParams layer
  layerSizes = dimension @i : layerSizes @(o : rest)

instance (KnownNat i, KnownNat o) => Additive (Dense i o) where
  zero = Dense zero zero
  Dense w b ^+^ Dense w' b' = Dense (w ^+^ w') (b ^+^ b')

instance (KnownArch sizes) => Additive (Params sizes) where
  zero = runIdentity (buildParams (Identity zero))
  (^+^) = zipParamsWith (+)

-- | Apply a function to every parameter.
mapParams :: (Double -> Double) -> Params sizes -> Params sizes
mapParams _ Output = Output
mapParams f (Dense w b :& rest) =
  Dense (mapMat f w) (mapVec f b) :& mapParams f rest

-- | Combine the parameters of two networks with the same architecture.
zipParamsWith
  :: (Double -> Double -> Double) -> Params sizes -> Params sizes -> Params sizes
zipParamsWith _ Output Output = Output
zipParamsWith f (Dense w b :& rest) (Dense w' b' :& rest') =
  Dense (zipMatWith f w w') (zipVecWith f b b') :& zipParamsWith f rest rest'

-- | All parameters in one array: each layer's weights, then its biases.
flatten :: Params sizes -> Vector Double
flatten = S.concat . pieces
  where
    pieces :: Params s -> [Vector Double]
    pieces Output = []
    pieces (Dense w b :& rest) = matElements w : toVector b : pieces rest

-- | The inverse of 'flatten'. 'Nothing' if the array has the wrong length.
unflatten :: (KnownArch sizes) => Vector Double -> Maybe (Params sizes)
unflatten numbers = do
  (result, unused) <- runStateT (buildParams layer) numbers
  if S.null unused then Just result else Nothing
  where
    layer :: forall i o. (KnownNat i, KnownNat o) => StateT (Vector Double) Maybe (Dense i o)
    layer =
      Dense
        <$> (takeNumbers (dimension @o * dimension @i) >>= lift . mat)
        <*> (takeNumbers (dimension @o) >>= lift . vec)
    takeNumbers n = StateT (Just . S.splitAt n)

-- | Choose random weights and zero biases. Weights are scaled so that signals
-- keep a similar size from layer to layer.
initialize :: (KnownArch sizes) => Activation -> Rand (Model sizes)
initialize act = Model act <$> buildParams layer
  where
    layer :: forall i o. (KnownNat i, KnownNat o) => Rand (Dense i o)
    layer = do
      let inputs = dimension @i
          spread = sqrt (gain / fromIntegral inputs)
      numbers <- S.replicateM (dimension @o * inputs) ((* spread) <$> normal)
      case mat numbers of
        Just w -> pure (Dense w zero)
        Nothing -> error "initialize: impossible, the array has the size of the matrix"
    -- ReLU discards about half of its input, so it needs a larger scale.
    gain = case act of
      Relu -> 2
      _ -> 1

-- | The scores a model gives to each class, before softmax.
logits :: Model sizes -> Vec (Input sizes) -> Vec (Final sizes)
logits model x = evaluate (forward (activation model)) (params model, x)

-- | The class with the highest score.
predict :: (KnownArch sizes) => Model sizes -> Vec (Input sizes) -> Label (Final sizes)
predict model = largest . logits model

-- | A whole network as a differentiable function of its parameters and input.
forward :: Activation -> Diff (Params sizes, Vec (Input sizes)) (Vec (Final sizes))
forward act = Diff $ \input -> case fst input of
  Output -> runDiff exr input
  _ :& Output -> runDiff (after dense) input
  _ :& (_ :& _) -> runDiff (after (dense >>> activate act)) input
  where
    -- Apply the first layer, then the rest of the network.
    after
      :: Diff (Dense i o, Vec i) (Vec o)
      -> Diff (Params (i : o : rest), Vec i) (Vec (Final (o : rest)))
    after layer = detachFirst >>> par id layer >>> forward act

-- | Separate the first layer and its input from the rest of the network.
detachFirst
  :: Diff (Params (i : o : rest), Vec i) (Params (o : rest), (Dense i o, Vec i))
detachFirst = Diff $ \(layer :& rest, x) ->
  ((rest, (layer, x)), \(dRest, (dLayer, dx)) -> (dLayer :& dRest, dx))

-- | One layer: multiply by the weights, then add the biases.
dense :: (KnownNat i, KnownNat o) => Diff (Dense i o, Vec i) (Vec o)
dense = Diff $ \(Dense w b, x) ->
  ( zipVecWith (+) (matVec w x) b
  , \dy -> (Dense (outer dy x) dy, transposedMatVec w dy)
  )

-- | Apply an activation function to every element.
activate :: Activation -> Diff (Vec n) (Vec n)
activate Tanh = elementwise AD.tanhD
activate Sigmoid = elementwise AD.sigmoid
activate Relu = elementwise AD.relu

elementwise :: Diff Double Double -> Diff (Vec n) (Vec n)
elementwise f = Diff $ \x ->
  (mapVec (evaluate f) x, zipVecWith (*) (mapVec (gradient f) x))
{-# INLINE elementwise #-}
