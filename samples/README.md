# Samples

- `opera-game.pgn`: Morphy's "Opera Game" (Paris, 1858), which ends in mate on move 17.
- `blackburne-trap.pgn`: a well-known opening trap. The review finds White's blunder 5. Nxf7?? and
  its refutation 5. Bxf7+. It also grades 7. Be2 a mistake that "allows a forced mate"; White was
  already lost, so it is not a blunder.
- `illegal.pgn`: a game whose 7th move is impossible. The bishop that could reach e2 was traded on
  move 4. This is the kind of slip an AI agent makes when it writes moves from memory.

```bash
bin/rookery-review review samples/opera-game.pgn
bin/rookery-review review samples/illegal.pgn          # refused: "move 7. Be2 is not a legal move"
bin/rookery-review analyse --fen "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"     # Rd8#, mate in 1
bin/rookery-review analyse --fen "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3" --line "Bb5 a6 Ba4 Nf6"
```
