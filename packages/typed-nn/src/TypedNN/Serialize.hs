{-# LANGUAGE DerivingStrategies #-}

-- | Saving and loading models as text.
module TypedNN.Serialize
  ( save
  , load
  , encode
  , decode
  , DecodeError (..)
  )
where

import Control.Monad (unless)
import Data.Vector.Storable qualified as S
import Text.Read (readMaybe)
import TypedNN.Network
import TypedNN.Parameters

-- | Why text could not be decoded.
data DecodeError
  = -- | The text isn't a saved model. The message says what is wrong.
    Malformed String
  | -- | The model has different layer sizes: those expected, then those found.
    WrongSizes [Int] [Int]
  deriving stock (Eq, Show)

-- | Write a model to a file, replacing its contents.
save :: (KnownArch sizes) => FilePath -> Model sizes -> IO ()
save path = writeFile path . encode

-- | Read a model from a file. The expected layer sizes come from the type.
load :: (KnownArch sizes) => FilePath -> IO (Either DecodeError (Model sizes))
load path = do
  text <- readFile path
  -- Finish reading before returning, so that the file is closed.
  length text `seq` pure (decode text)

-- | Convert a model to text. Decoding restores every finite number exactly.
encode :: forall sizes. (KnownArch sizes) => Model sizes -> String
encode model =
  unlines $
    [ header
    , show (activation model)
    , unwords (map show (layerSizes @sizes))
    ]
      <> map show (S.toList (flatten (params model)))

-- | Convert text to a model, checking its layer sizes against the type.
decode :: forall sizes. (KnownArch sizes) => String -> Either DecodeError (Model sizes)
decode text = case lines text of
  (firstLine : activationLine : sizesLine : numberLines)
    | firstLine == header -> do
        act <- parse "activation" activationLine
        found <- traverse (parse "layer size") (words sizesLine)
        unless (found == expected) (Left (WrongSizes expected found))
        numbers <- traverse (parse "number") numberLines
        maybe
          (Left (Malformed "wrong number of parameters"))
          (Right . Model act)
          (unflatten (S.fromList numbers))
  _ -> Left (Malformed "missing header")
  where
    expected = layerSizes @sizes

parse :: (Read a) => String -> String -> Either DecodeError a
parse what s =
  maybe (Left (Malformed ("invalid " <> what <> ": " <> show s))) Right (readMaybe s)

header :: String
header = "typed-nn model 1"
