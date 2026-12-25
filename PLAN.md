I'm a beginner. Build a project that trains an NNUE-style neural network, like
the one in Stockfish, to estimate VC deal payouts. It's separate from my
vc-deal-engine project, so don't change that one.

HOW TO WORK WITH ME
- First, save this whole prompt as PLAN.md.
- Do one phase at a time. Explain your plan in plain English and wait for my OK
  before coding.
- After each phase, run the tests, show me the real output, and ask me 3
  questions to check my understanding. Then stop.
- Commit after each phase I approve. Ask me before creating a GitHub repository,
  and make it private.
- Never invent results or change an expected answer to make a test pass. If my
  plan has a flaw, tell me.

MY LAPTOP
- It has an RTX 5050 with 8 GB of memory. Use Python and PyTorch. Check the
  official install instructions for a version that supports my GPU, and confirm
  it works. If it doesn't, use the CPU.
- Before any long job, run a small test, estimate the full time, and tell me. If
  it's over 30 minutes, suggest a faster way first.
- Leave at least 2 CPU cores free so I can keep using my laptop.
- Show a progress bar with the time remaining.
- Save progress regularly, and let me stop and resume without starting over.
- If the GPU runs out of memory, use a smaller batch size and tell me.

PHASE 1: EXACT SIMULATOR
- Use 8 inputs with 10 settings each: investment, pre-money, liquidation
  preference, participation cap, yearly dividend, years to exit, later dilution,
  and money owed to later investors first.
- Show me the settings and payout rules before coding. Label every assumption.
- Output the average investor and founder payouts over 10,000 fixed exits.
- Test against examples worked out by hand. All payouts, including any share for
  later investors, must add up to the exit.

PHASE 2: DATA
- Score 500,000 random deals with the simulator.
- Split them 80/10/10 into training, validation, and test sets, with no
  duplicate deals across sets. Use a fixed seed.

PHASE 3: TRAINING
- First build two baselines: a linear model and a small normal network.
- Then build the NNUE-style network: 80 on/off inputs (one per setting), a wide
  first layer, and small layers after it.
- Save the best version by validation error. Don't use the test set yet.

PHASE 4: FAST UPDATES
- When one term changes, update the first layer by subtracting the old setting
  and adding the new one, instead of recalculating everything. This is the main
  NNUE idea.
- Test that fast updates match a full recalculation, within tiny rounding
  differences.

PHASE 5: HONEST RESULTS
- On the test set, report the average error in dollars, the average of the worst
  1% of errors, and how often the network picks the same best single-term change
  as the simulator.
- Compare its speed with a well-optimized simulator and with full recalculation,
  on the same hardware.

---

# DECISIONS (approved 2026-12-25)

Everything above this line is the original prompt, unchanged. Where the two
differ, these decisions win.

## Phase 1: settings

| Input | Settings |
|---|---|
| Investment ($M) | 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5 |
| Pre-money ($M) | 5, 6, 7, 8, 10, 12, 15, 20, 25, 30 |
| Liquidation preference (x investment) | 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4 |
| Extra participation cap (x investment) | 0 (none), 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, no limit |
| Yearly dividend | 0, 1, 2, 3, 4, 5, 6, 8, 10, 12% |
| Years to exit | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 |
| Later dilution | 0, 5, 10, 15, 20, 30, 40, 50, 60, 70% |
| Owed to later investors first ($M) | 0, 0.5, 1, 2, 3, 5, 10, 20, 30, 50 |

"Participation cap" is called "extra participation cap" everywhere, because it
limits only the money on top of the preference.

## Phase 1: payout rules

1. Later investors are paid what they are owed first, up to the whole exit.
2. The investor picks whichever pays more:
   - Keep the preference: investment x (preference + dividend x years), then
     their ownership share of what is left, up to the extra participation cap.
   - Convert: give up the preference and dividends, and take their ownership
     share of everything left after step 1.
3. Everyone else splits the rest in proportion to their shares.

Ownership is investment / (investment + pre-money), then reduced by later
dilution. Later investors own the diluted part.

## Assumptions

- A1: Dividends are simple (not compounded), paid only at exit, and lost if the
  investor converts.
- A2: The cap limits only the extra money on top of the preference.
  vc-deal-engine caps the total payout instead.
- A3: Money owed to later investors works like a loan. It is separate from their
  ownership and never converts.
- A4: "Founders" means every other shareholder, including employees and earlier
  investors.
- A5: Every deal uses the same exits, so deal terms and the amount raised never
  change how well the company does.
- A6: A dollar in year 10 counts the same as a dollar today.
- A7: Exits follow the "normal" scenario from vc-deal-engine. That data already
  includes some real dilution, so our dilution input partly double-counts it.
- A8: There are no taxes, fees or option pool.

A5, A6 and A7 are listed in the README as the main limitations.

## Phase 1: exits

Use 10,000 evenly spaced points from the exit distribution, not random ones.

## Phase 2: hidden twins

With a 0% dividend, years to exit changes nothing, so deals that differ only in
years are really the same deal. Keep these hidden twins in the same set.

## Phase 5: best single-term change

The change that raises the investor's average payout most. Only pre-money,
preference, extra participation cap and dividend can change, by one setting in
the investor's favor (pre-money down, the others up). Everything else stays
fixed. Ties count as correct.
