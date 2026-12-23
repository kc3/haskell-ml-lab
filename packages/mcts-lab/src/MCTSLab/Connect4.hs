{-# LANGUAGE DerivingStrategies #-}
{-# LANGUAGE TypeFamilies #-}

-- | Connect 4 on the usual board of 7 columns and 6 rows.
module MCTSLab.Connect4
  ( Board
  , emptyBoard
  , fromMoves
  , pieceAt
  , showBoard
  , estimate
  )
where

import Control.Monad (foldM)
import Data.Bits
import Data.List (foldl', sortOn)
import Data.Word (Word64)
import MCTSLab.AlphaBeta (Score)
import MCTSLab.Game

-- | A position, with the pieces of each player in one 64-bit number.
--
-- Each column takes 7 bits, lowest row first. Only 6 of them hold pieces. The
-- seventh is always 0, which stops lines from running from the top of one
-- column into the bottom of the next.
data Board = Board !Word64 !Word64
  deriving stock (Eq, Show)

-- | The start of the game.
emptyBoard :: Board
emptyBoard = Board 0 0

instance Game Board where
  -- Columns are numbered from 0, left to right.
  type Move Board = Int

  toMove board
    | even (popCount (occupied board)) = First
    | otherwise = Second

  legalMoves board = case outcome board of
    Just _ -> []
    Nothing -> filter (hasRoom board) centerFirst

  play column board@(Board first second) = case toMove board of
    First -> Board (first .|. piece) second
    Second -> Board first (second .|. piece)
    where
      -- Adding 1 at the bottom of a column carries up to the first gap.
      piece = (occupied board + bottom column) .&. columnMask column

  outcome board@(Board first second)
    | hasLine first = Just (Win First)
    | hasLine second = Just (Win Second)
    | occupied board == fullBoard = Just Draw
    | otherwise = Nothing

columns, rows :: Int
columns = 7
rows = 6

-- | Columns in the middle belong to more lines, so they tend to be better.
centerFirst :: [Int]
centerFirst = sortOn (\c -> abs (c - columns `div` 2)) [0 .. columns - 1]

occupied :: Board -> Word64
occupied (Board first second) = first .|. second

square :: Int -> Int -> Word64
square column row = bit (column * 7 + row)

bottom :: Int -> Word64
bottom column = square column 0

columnMask :: Int -> Word64
columnMask column = 0x3F `unsafeShiftL` (column * 7)

fullBoard :: Word64
fullBoard = foldl' (.|.) 0 (map columnMask [0 .. columns - 1])

hasRoom :: Board -> Int -> Bool
hasRoom board column = occupied board .&. square column (rows - 1) == 0

-- | Whether a set of pieces contains four in a row. Each step combines the
-- pieces with a shifted copy of themselves, leaving pairs and then fours.
hasLine :: Word64 -> Bool
hasLine pieces = any along [1, 6, 7, 8]
  where
    along step =
      let pairs = pieces .&. (pieces `unsafeShiftR` step)
       in pairs .&. (pairs `unsafeShiftR` (2 * step)) /= 0

-- | Play a list of moves from the start. 'Nothing' if any of them is illegal.
fromMoves :: [Int] -> Maybe Board
fromMoves = foldM step emptyBoard
  where
    step board column
      | column `elem` legalMoves board = Just (play column board)
      | otherwise = Nothing

-- | Whose piece is at a column and row, counted from 0 at the bottom left.
pieceAt :: Board -> Int -> Int -> Maybe Player
pieceAt (Board first second) column row
  | first .&. square column row /= 0 = Just First
  | second .&. square column row /= 0 = Just Second
  | otherwise = Nothing

-- | Draw a position, using X for the first player and O for the second. Columns
-- are labelled from 1.
showBoard :: Board -> String
showBoard board =
  unlines $
    [ unwords [cell column row | column <- [0 .. columns - 1]]
    | row <- [rows - 1, rows - 2 .. 0]
    ]
      <> [unwords (map show [1 .. columns])]
  where
    cell column row = maybe "." symbol (pieceAt board column row)
    symbol First = "X"
    symbol Second = "O"

-- | A rough estimate for the player whose turn it is. It looks at every line of
-- four squares that only one player has pieces in, and counts lines with more
-- pieces for more.
estimate :: Board -> Score
estimate board@(Board first second) = case toMove board of
  First -> total
  Second -> negate total
  where
    total = foldl' (\acc line -> acc + value line) 0 winningLines
    value line = case (popCount (first .&. line), popCount (second .&. line)) of
      (n, 0) -> n * n
      (0, n) -> negate (n * n)
      _ -> 0

-- | All 69 lines of four squares.
winningLines :: [Word64]
winningLines =
  [ foldl' (.|.) 0 [square (column + i * dx) (row + i * dy) | i <- [0 .. 3]]
  | (dx, dy) <- [(1, 0), (0, 1), (1, 1), (1, -1)]
  , column <- [0 .. columns - 1]
  , column + 3 * dx < columns
  , row <- [0 .. rows - 1]
  , row + 3 * dy >= 0
  , row + 3 * dy < rows
  ]
