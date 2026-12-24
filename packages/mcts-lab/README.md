# mcts-lab

Two ways to choose a move in a game, and a tournament to compare them on Connect 4.

## The idea

A game is described once, by a type class, and both searches work with any game that has these functions:

```haskell
class Game s where
  type Move s
  toMove     :: s -> Player
  legalMoves :: s -> [Move s]
  play       :: Move s -> s -> s
  outcome    :: s -> Maybe Outcome
```

| Search | How it works | What it needs |
|---|---|---|
| **Alpha-beta** | Looks a fixed number of moves ahead, skipping moves that can't change the answer | A way to estimate how good an unfinished game is |
| **Monte Carlo tree search (MCTS)** | Plays many random games, spending more of them on promising moves | Only the rules |

## Example

The first player has three in a row, so both searches should finish it in column 3 (columns count from 0):

```haskell
import MCTSLab
import MCTSLab.Connect4
import ML.Core.RNG (seeded)

main :: IO ()
main = do
  let Just board = fromMoves [0, 0, 1, 1, 2, 2]
  print (fst <$> bestMove estimate 4 board)
  print (mostVisited (search defaultExploration board (seeded 1) !! 1000))
```

`cabal run connect4 -- play` starts a game against the computer, and `cabal run connect4 -- watch` shows the two searches playing each other.

## How the searches work

### Alpha-beta on a lazy tree

Suppose one move guarantees a score of 1, and the first reply to a second move already limits that move to 0. The second move can't be better, so its other replies don't matter. Alpha-beta uses this to skip most of the tree and still return the same score as a full search (*minimax*).

John Hughes uses this algorithm in [*Why Functional Programming Matters*](https://www.cse.chalmers.se/~rjmh/Papers/whyfp.html) to show how lazy evaluation makes programs modular. One function builds the tree of all possible games, and another decides how much of it to look at. The tree may be infinite or far too large to store, but only the parts that the search asks for are built, and each can be discarded after use. Without laziness, building and searching would have to be merged into one function to be efficient.

`gameTree` and `alphaBeta` are separate in the same way.

Hughes describes this pattern as a generator that makes many possible answers and a selector that picks one. MCTS follows it too: `search` returns an endless list of improving answers, and the caller decides when to stop.

### Monte Carlo tree search

Random games give a rough idea of how good a move is. The question is how to divide them between the moves. Playing only the best move so far could miss a better one that was unlucky early on, while dividing them equally wastes games on bad moves.

In [*Bandit based Monte-Carlo Planning*](https://doi.org/10.1007/11871842_29), Levente Kocsis and Csaba Szepesvári treat each position as a *bandit problem*: a choice between slot machines with unknown payouts. Their algorithm, UCT, applies a known solution called UCB1 at every position in the tree. It picks the move with the highest value of:

```math
\bar{X}_i + c \sqrt{\frac{\ln N}{n_i}}
```

`X̄ᵢ` is the move's average result so far, `nᵢ` is how often it was tried, and `N` is how often the position was visited. The second term is a bonus for uncertainty. It shrinks as a move is tried and grows slowly while it is ignored, so no move is ever abandoned. For a single bandit problem with results between 0 and 1, the paper uses `c = √2`, which is `defaultExploration` here.

They prove that the probability of choosing a wrong move at the root tends to zero as the number of games grows. The proof uses a larger `c` that depends on the length of the game. With a limited budget, mistakes are possible either way.

Each step of `search` does four things:

1. Follow the formula from the root until it reaches a position with an untried move.
2. Add that move to the tree.
3. Finish the game with random moves.
4. Update the averages along the path. Each player's choices use results from that player's side.

The final choice is the most visited move, not the one with the best average as in the paper. An average can be high after only a few lucky games.

## Tournament results

Each pair of games starts from the same random two-move opening, with the players swapping sides, to cancel out any advantage the opening gives. Both searches won all 400 of their games against random moves. Against each other, over 400 games per row:

| MCTS games per move | Alpha-beta depth | MCTS win rate | 95% interval |
|---|---|---|---|
| 1,000 | 2 | 60.6% | 55.8% to 65.3% |
| 1,000 | 4 | 36.6% | 32.1% to 41.5% |
| 1,000 | 6 | 31.1% | 26.8% to 35.8% |
| 3,000 | 6 | 36.9% | 32.3% to 41.7% |
| 10,000 | 6 | 50.5% | 45.6% to 55.4% |

Draws count as half a win. To reproduce a row, set its options:

```sh
cabal run connect4 -- tournament --pairs 200 --games 10000 --depth 6
```

Alpha-beta is the better choice for Connect 4. There are at most 7 moves to consider, and a simple estimate works well. MCTS is more useful when there are many moves or no good estimate.

## Performance

Measured from the opening position, on one thread:

| Task | Time |
|---|---|
| Minimax, 6 moves ahead | 63.5 ms |
| Alpha-beta, 6 moves ahead | 0.41 ms |
| MCTS, 1,000 random games | 2.7 ms |

Each player's pieces fit in one 64-bit number, so checking for four in a row takes a few shifts.

To reproduce, run `cabal bench mcts-lab`. Measured on an Intel Core Ultra 7 155H under WSL2.

## Limitations

- With 2,000 games per move, MCTS lost 1 of 200 tic-tac-toe games when moving second against a perfect player. With 10,000, it lost none of 1,200.
- Each search runs on one thread. Only separate games run in parallel.
- Neither search remembers positions that can be reached in more than one way, or reuses work from the previous move.
- The Connect 4 estimate only counts open lines.

## Testing

- The numbers of possible games and positions match published counts.
- Alpha-beta gives the same score as minimax, and never looks at more positions.
- Four in a row is found in the same positions as by a slow search of the grid.
- MCTS finds immediate wins, blocks immediate losses, and doesn't lose at tic-tac-toe to a perfect player over a fixed set of seeds.
- The same seed gives the same move.
