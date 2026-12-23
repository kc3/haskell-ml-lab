{-# LANGUAGE DeriveAnyClass #-}
{-# LANGUAGE DerivingStrategies #-}
{-# LANGUAGE OverloadedStrings #-}

-- | Turning lines of text into readings, or into explanations of what is wrong
-- with them.
module StreamETL.Parse
  ( -- * Results
    Reading (..)
  , Rejection (..)

    -- * Parsing lines
  , Parser
  , parseLine
  , csvReading

    -- * Parsing fields
  , comma
  , textField
  , wholeNumber
  , number
  )
where

import Control.DeepSeq (NFData)
import Control.Monad (replicateM, void)
import Data.ByteString (ByteString)
import Data.ByteString qualified as B
import Data.List.NonEmpty qualified as NonEmpty
import Data.Scientific (toRealFloat)
import Data.Vector.Storable (Vector)
import Data.Vector.Storable qualified as S
import Data.Void (Void)
import GHC.Generics (Generic)
import StreamETL.Lines (Line (..))
import Text.Megaparsec
import Text.Megaparsec.Byte (char)
import Text.Megaparsec.Byte.Lexer qualified as L

-- | Measurements taken together by one sensor.
data Reading = Reading
  { sensor :: !ByteString
  -- ^ Which sensor. Rolling features are computed separately for each one.
  , time :: !Int
  -- ^ When, in seconds. The starting point is up to the parser.
  , target :: !Int
  -- ^ The class to predict.
  , measurements :: !(Vector Double)
  -- ^ The measured values, which are finite.
  }
  deriving stock (Eq, Generic, Show)
  deriving anyclass (NFData)

-- | A line that couldn't be used.
data Rejection = Rejection
  { rejectedLine :: !Int
  -- ^ The line number, starting from 1.
  , reason :: !String
  -- ^ What is wrong with it.
  , original :: !ByteString
  -- ^ The text, or the start of it if the line was too long.
  }
  deriving stock (Eq, Generic, Show)
  deriving anyclass (NFData)

-- | A parser for one line.
type Parser = Parsec Void ByteString

-- | Parse a whole line. Lines that were too long are always rejected.
parseLine :: Parser a -> Line -> Either Rejection a
parseLine parser line
  | tooLong line = Left (reject "line too long")
  | otherwise =
      either (Left . reject . describe) Right (parse (parser <* eof) "" (content line))
  where
    -- Copying lets the much larger block of input it came from be freed.
    reject why = Rejection (lineNumber line) why (B.copy (content line))
    describe bundle =
      let problem = NonEmpty.head (bundleErrors bundle)
       in "column "
            <> show (errorOffset problem + 1)
            <> ": "
            <> unwords (words (parseErrorTextPretty problem))

-- | Lines of the form @sensor,time,target,value,value,...@ with a fixed number
-- of values.
csvReading :: Int -> Parser Reading
csvReading size = do
  name <- textField <* comma
  seconds <- wholeNumber <* comma
  class_ <- wholeNumber
  values <- replicateM size (comma *> number)
  pure (Reading name seconds class_ (S.fromListN size values))

-- | The separator between fields.
comma :: Parser ()
comma = void (char 44)

-- | A field of any text except commas. It can't be empty.
textField :: Parser ByteString
textField = B.copy <$> takeWhile1P (Just "text") (/= 44)

-- | A whole number that isn't negative and fits in an 'Int'.
wholeNumber :: Parser Int
wholeNumber = do
  start <- getOffset
  n <- L.decimal :: Parser Integer
  if n > fromIntegral (maxBound :: Int)
    then region (setErrorOffset start) (fail "number too large")
    else pure (fromIntegral n)

-- | A decimal number, with an optional sign and exponent. Numbers too large for
-- a 'Double' are refused.
number :: Parser Double
number = do
  start <- getOffset
  x <- toRealFloat <$> L.signed (pure ()) L.scientific
  if isInfinite x
    then region (setErrorOffset start) (fail "number too large")
    else pure x
