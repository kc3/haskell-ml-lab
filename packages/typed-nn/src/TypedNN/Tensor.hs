{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE DerivingStrategies #-}
{-# LANGUAGE ExplicitNamespaces #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE RoleAnnotations #-}
{-# LANGUAGE NoStarIsType #-}

-- | Vectors and matrices with their sizes in their types.
--
-- This is the only module that works with unchecked arrays. The constructors
-- are hidden, so every value built elsewhere has the size its type claims.
module TypedNN.Tensor
  ( -- * Vectors
    Vec
  , vec
  , toVector
  , replicateVec
  , mapVec
  , zipVecWith

    -- * Matrices
  , Mat
  , mat
  , matElements
  , replicateMat
  , mapMat
  , zipMatWith

    -- * Products
  , matVec
  , transposedMatVec
  , outer
  , matMul
  , transposeMat

    -- * Rows
  , mapRows
  , zipRowsWith
  , lastRow
  , flattenMat

    -- * Labels
  , Label
  , label
  , labelIndex
  , lastLabel
  , largest
  , oneHot

    -- * Sizes known only at run time
  , SomeVecs (..)
  , someVecs
  , resize
  , dimension
  )
where

import Data.Proxy (Proxy (..))
import Data.Type.Equality ((:~:) (..))
import Data.Vector.Storable (Vector)
import Data.Vector.Storable qualified as S
import Data.Vector.Storable.Mutable qualified as M
import GHC.TypeLits
  ( KnownNat
  , Nat
  , SomeNat (..)
  , natVal
  , sameNat
  , someNatVal
  , type (*)
  , type (<=)
  )
import OpticAD (Additive (..))

type role Vec nominal

-- | A vector of @n@ numbers.
newtype Vec (n :: Nat) = UnsafeVec (Vector Double)
  deriving stock (Eq, Show)

type role Mat nominal nominal

-- | A matrix with @r@ rows and @c@ columns, stored row by row.
newtype Mat (r :: Nat) (c :: Nat) = UnsafeMat (Vector Double)
  deriving stock (Eq, Show)

instance (KnownNat n) => Additive (Vec n) where
  zero = replicateVec 0
  (^+^) = zipVecWith (+)

instance (KnownNat r, KnownNat c) => Additive (Mat r c) where
  zero = replicateMat 0
  (^+^) = zipMatWith (+)

-- | A size from a type, as an ordinary number.
dimension :: forall n. (KnownNat n) => Int
dimension = fromIntegral (natVal (Proxy @n))

-- | Check that an array has the expected size.
vec :: forall n. (KnownNat n) => Vector Double -> Maybe (Vec n)
vec xs
  | S.length xs == dimension @n = Just (UnsafeVec xs)
  | otherwise = Nothing

-- | Forget a vector's size.
toVector :: Vec n -> Vector Double
toVector (UnsafeVec xs) = xs

-- | A vector with the same number in every position.
replicateVec :: forall n. (KnownNat n) => Double -> Vec n
replicateVec = UnsafeVec . S.replicate (dimension @n)

-- | Apply a function to every element.
mapVec :: (Double -> Double) -> Vec n -> Vec n
mapVec f (UnsafeVec xs) = UnsafeVec (S.map f xs)
{-# INLINE mapVec #-}

-- | Combine two vectors element by element.
zipVecWith :: (Double -> Double -> Double) -> Vec n -> Vec n -> Vec n
zipVecWith f (UnsafeVec xs) (UnsafeVec ys) = UnsafeVec (S.zipWith f xs ys)
{-# INLINE zipVecWith #-}

-- | Check that an array, given row by row, has the expected size.
mat :: forall r c. (KnownNat r, KnownNat c) => Vector Double -> Maybe (Mat r c)
mat xs
  | S.length xs == dimension @r * dimension @c = Just (UnsafeMat xs)
  | otherwise = Nothing

-- | The elements of a matrix, row by row.
matElements :: Mat r c -> Vector Double
matElements (UnsafeMat xs) = xs

-- | A matrix with the same number in every position.
replicateMat :: forall r c. (KnownNat r, KnownNat c) => Double -> Mat r c
replicateMat = UnsafeMat . S.replicate (dimension @r * dimension @c)

-- | Apply a function to every element.
mapMat :: (Double -> Double) -> Mat r c -> Mat r c
mapMat f (UnsafeMat xs) = UnsafeMat (S.map f xs)
{-# INLINE mapMat #-}

-- | Combine two matrices element by element.
zipMatWith :: (Double -> Double -> Double) -> Mat r c -> Mat r c -> Mat r c
zipMatWith f (UnsafeMat xs) (UnsafeMat ys) = UnsafeMat (S.zipWith f xs ys)
{-# INLINE zipMatWith #-}

-- | Multiply a matrix by a vector.
matVec :: forall r c. (KnownNat r, KnownNat c) => Mat r c -> Vec c -> Vec r
matVec (UnsafeMat m) (UnsafeVec x) = UnsafeVec (S.generate rows rowDot)
  where
    rows = dimension @r
    columns = dimension @c
    -- Written as a loop because sum and zipWith were about three times slower.
    rowDot i = go 0 0
      where
        row = i * columns
        go !j !total
          | j < columns =
              go (j + 1) (total + S.unsafeIndex m (row + j) * S.unsafeIndex x j)
          | otherwise = total

-- | Multiply the transpose of a matrix by a vector.
transposedMatVec :: forall r c. (KnownNat r, KnownNat c) => Mat r c -> Vec r -> Vec c
transposedMatVec (UnsafeMat m) (UnsafeVec y) = UnsafeVec $ S.create $ do
  result <- M.replicate columns 0
  loop (dimension @r) $ \i -> do
    let yi = S.unsafeIndex y i
        row = i * columns
    loop columns $ \j ->
      M.unsafeModify result (+ yi * S.unsafeIndex m (row + j)) j
  pure result
  where
    columns = dimension @c

-- | The matrix whose element at row @i@ and column @j@ is @y[i] * x[j]@.
outer :: forall r c. (KnownNat r, KnownNat c) => Vec r -> Vec c -> Mat r c
outer (UnsafeVec y) (UnsafeVec x) = UnsafeMat $ S.create $ do
  result <- M.unsafeNew (rows * columns)
  loop rows $ \i -> do
    let yi = S.unsafeIndex y i
        row = i * columns
    loop columns $ \j ->
      M.unsafeWrite result (row + j) (yi * S.unsafeIndex x j)
  pure result
  where
    rows = dimension @r
    columns = dimension @c

-- | Multiply two matrices.
matMul
  :: forall r k c
   . (KnownNat r, KnownNat k, KnownNat c)
  => Mat r k
  -> Mat k c
  -> Mat r c
matMul (UnsafeMat a) (UnsafeMat b) = UnsafeMat $ S.create $ do
  result <- M.replicate (rows * columns) 0
  loop rows $ \i ->
    loop middle $ \j -> do
      let aij = S.unsafeIndex a (i * middle + j)
      loop columns $ \l ->
        M.unsafeModify
          result
          (+ aij * S.unsafeIndex b (j * columns + l))
          (i * columns + l)
  pure result
  where
    rows = dimension @r
    middle = dimension @k
    columns = dimension @c

-- | Swap rows and columns.
transposeMat :: forall r c. (KnownNat r, KnownNat c) => Mat r c -> Mat c r
transposeMat (UnsafeMat m) = UnsafeMat $ S.create $ do
  result <- M.unsafeNew (rows * columns)
  loop rows $ \i ->
    loop columns $ \j ->
      M.unsafeWrite result (j * rows + i) (S.unsafeIndex m (i * columns + j))
  pure result
  where
    rows = dimension @r
    columns = dimension @c

rowAt :: forall r c. (KnownNat c) => Int -> Mat r c -> Vec c
rowAt i (UnsafeMat m) = UnsafeVec (S.slice (i * dimension @c) (dimension @c) m)

-- | Apply a function to every row.
mapRows
  :: forall r c d. (KnownNat r, KnownNat c) => (Vec c -> Vec d) -> Mat r c -> Mat r d
mapRows f m =
  UnsafeMat (S.concat [toVector (f (rowAt i m)) | i <- [0 .. dimension @r - 1]])

-- | Combine two matrices row by row.
zipRowsWith
  :: forall r b c d
   . (KnownNat r, KnownNat b, KnownNat c)
  => (Vec b -> Vec c -> Vec d)
  -> Mat r b
  -> Mat r c
  -> Mat r d
zipRowsWith f a b =
  UnsafeMat
    (S.concat [toVector (f (rowAt i a) (rowAt i b)) | i <- [0 .. dimension @r - 1]])

-- | The last row.
lastRow :: forall r c. (KnownNat r, KnownNat c, 1 <= r) => Mat r c -> Vec c
lastRow = rowAt (dimension @r - 1)

-- | All rows joined into one vector.
flattenMat :: Mat r c -> Vec (r * c)
flattenMat (UnsafeMat m) = UnsafeVec m

loop :: (Monad m) => Int -> (Int -> m ()) -> m ()
loop n body = go 0
  where
    go i
      | i < n = body i >> go (i + 1)
      | otherwise = pure ()
{-# INLINE loop #-}

type role Label nominal

-- | One of @n@ classes, numbered from 0.
newtype Label (n :: Nat) = UnsafeLabel Int
  deriving stock (Eq, Ord, Show)

-- | Check that a class number is in range.
label :: forall n. (KnownNat n) => Int -> Maybe (Label n)
label i
  | i >= 0 && i < dimension @n = Just (UnsafeLabel i)
  | otherwise = Nothing

-- | The number of a class.
labelIndex :: Label n -> Int
labelIndex (UnsafeLabel i) = i

-- | The highest class number.
lastLabel :: forall n. (KnownNat n, 1 <= n) => Label n
lastLabel = UnsafeLabel (dimension @n - 1)

-- | The position of the largest element, or of the first if there are several.
largest :: (1 <= n) => Vec n -> Label n
largest (UnsafeVec xs) = UnsafeLabel (S.maxIndex xs)

-- | A vector with 1 at the position of the label and 0 elsewhere.
oneHot :: forall n. (KnownNat n) => Label n -> Vec n
oneHot (UnsafeLabel i) =
  UnsafeVec (S.generate (dimension @n) (\j -> if i == j then 1 else 0))

-- | Vectors that share a size known only at run time. Matching on the
-- constructor makes the size available as a type.
data SomeVecs where
  SomeVecs :: (KnownNat n) => [Vec n] -> SomeVecs

-- | Give arrays a common size. 'Nothing' if there are none, or if their sizes
-- differ.
someVecs :: [Vector Double] -> Maybe SomeVecs
someVecs [] = Nothing
someVecs arrays@(first : _) = do
  SomeNat (_ :: Proxy n) <- someNatVal (fromIntegral (S.length first))
  SomeVecs <$> traverse (vec @n) arrays

-- | Convert between two sizes that turn out to be equal.
resize :: forall m n. (KnownNat m, KnownNat n) => Vec m -> Maybe (Vec n)
resize v = case sameNat (Proxy @m) (Proxy @n) of
  Just Refl -> Just v
  Nothing -> Nothing
