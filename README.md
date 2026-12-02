# Offline Clash Royale benchmark

Python 3.12, CPU only. The simulator is pinned to RoyaleSim 0.1.59 and the `client160635007_20261103` card table.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python smoke_royalesim.py
```

The exact deck is Graveyard, Poison, **Evo Knight**, Hero Ice Wizard, Evo Furnace, **regular Skeletons**, Goblin Hut, and Barbarian Barrel. The smoke test checks those forms, retains a base-Knight simulator timing regression at delays 0, 5, and 30 ticks, and confirms that a charged Knight play appears as `Knight_EV1`.

## Simulator and tracker checks

```bash
.venv/bin/python simulator_fixtures.py
.venv/bin/python -m unittest -v test_visible_tracker.py test_benchmark_config.py test_shared_policy.py
```

`simulator_fixtures.py` records Hog paths and Goblin Hut pulls, evolved Knight damage reduction, Knight plus Graveyard timing, Hero Ice Wizard ability, and Evo Furnace spawn timing in `artifacts/simulator_fixtures.json`. The Hog and Graveyard comparisons are simulator observations. The pinned upstream source tests used as references are in RoyaleSim tag `v0.1.59` (commit `eecd5d8ac38e3e6ea2cc61834011ec113468ef2e`). The available `IL_Replay_1115` data has no continuous board frames. Upstream commits one board-resolved real replay from an older client, but it contains none of these target interactions; its broader recording corpus is private. No target fixture is independently verified against real play.

## Replay audit

Install the pinned analysis dependencies, then download and scan the pinned replay shards. The download is about 450 MB and uses at most four threads. The data and all outputs stay under gitignored `artifacts/`.

```bash
.venv/bin/python -m pip install -r requirements-benchmark.txt
.venv/bin/python download_replays.py
.venv/bin/python scan_replays.py
.venv/bin/python reconstruct_replays.py
```

The dataset is `A1A2CV3/IL_Replay_1115`, revision `90273c9116825a50c9f4bea0b643368cb77bff56`. `scan_replays.py` filters for the exact eight card keys and forms on either side. `reconstruct_replays.py` audits 50 whole matches across mirror, Hog, Golem, and Graveyard opponents. It checks candidate hand cycles, an optimistic elixir bound, simulator action legality, final crowns, and final tower HP. Original seeds, opening hands, and intermediate board frames are absent, so the audit exports no trusted board observations or wait labels for training.

The scan found 3,165 unique exact-deck matches among 156,160. In the 50-match audit, each replay admitted 35–70 compatible opening hands; one candidate hand and seed replay rejected an action in 42 matches. The other eight accepted all recorded actions, but only six matched final crowns and intermediate boards were still unverified. Usable training states: **0/50**. Wait labels: **0**. See `artifacts/il_replay_1115/reconstruction_50.json` for per-match rejection reasons.

## Search baseline and held-out benchmark

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python benchmark.py throughput
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python benchmark.py train --seeds 2
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python pairwise_bc.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python two_stage_bc.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python tactical_eval.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python benchmark.py evaluate --seeds 2
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python evaluate_two_stage.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python evaluate_two_stage.py --opponent scripted
```

Training uses seeds 1–2 and a search teacher against a simple scripted opponent. Evaluation uses seeds 101–107, the same five-tick command delay for all policies, and a longer-horizon search opponent held out of training. Random-legal, scripted, cloned, and teacher-search policies are compared by matchup. The clones rank only legal simulator actions from visible-state features. On the first two seeds, the binary and pairwise clones each lost 8/8; the two-stage clone won 1/8 against search but 4/8 against the weak script. Across all seven seeds and four matchups, the two-stage clone won 1/28 and the training search policy won 23/28 against the held-out search setting. A mirror side-swap calibration favored the shorter training search in three of four games, so the held-out setting is **not verified stronger**. Neither search setting is calibrated to strong human play. Search rollouts score full simulator state, making this a privileged local proxy. Checkpoints, loss traces, and per-match reports are in `artifacts/`. PPO is deferred until replay reconstruction and benchmark validity improve.

RoyaleSim 0.1.59 can reject its own `Battle.save()` snapshot with `snapshot entity tables are inconsistent`. In those states the benchmark rebuilds from the seed and accepted-command history and requires an identical state hash before search. Failed rebuilds trigger a fallback and are excluded from clean aggregate results. The first held-out run had no failed rebuilds; failing snapshots are retained in `artifacts/snapshot_failures/`.

For a disjoint extended evaluation without overwriting the first reports:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python evaluate_two_stage.py --seed-start 103 --seeds 5 --tag ext103_107
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python benchmark.py evaluate --seed-start 103 --seeds 5 --policies teacher_search --tag ext103_107
.venv/bin/python combine_benchmark.py
```

`combine_benchmark.py` checks that both policies used the same 28 matchup and seed pairs and writes combined per-match and per-matchup reports.

To calibrate search settings on mirror matches with sides swapped:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python calibrate_search.py --candidate-horizon 180 --candidate-positions 3 --tag long
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python calibrate_search.py --candidate-horizon 60 --candidate-positions 3 --tag h60p3
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python calibrate_search.py --candidate-horizon 120 --candidate-positions 3 --tag h120p3
```

The 120-tick, 3-placement setting won three of four mirror calibration games against the 120-tick, 2-placement training search. The final comparison freezes that setting and uses untouched seeds 201–205; no opponent tuning uses those seeds.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python evaluate_two_stage.py --seed-start 201 --seeds 5 --opponent-horizon 120 --opponent-positions 3 --tag final201_205
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python benchmark.py evaluate --seed-start 201 --seeds 5 --policies teacher_search --opponent-horizon 120 --opponent-positions 3 --tag final201_205
.venv/bin/python compare_final.py
```

On the untouched seeds, the 20 paired matches all passed the snapshot-rebuild check:

| Opponent archetype | Two-stage clone wins | Training search wins | Mean tower HP difference, clone / search |
| --- | ---: | ---: | ---: |
| Mirror | 0/5 | 3/5 | -6,121 / +1,213 |
| Hog | 0/5 | 5/5 | -4,963 / +3,029 |
| Golem | 0/5 | 3/5 | -9,935 / -1,048 |
| Graveyard | 0/5 | 5/5 | -6,406 / +6,706 |

The final comparison is in `artifacts/benchmark_final_comparison.json`, with per-match rows and readable loss traces alongside it. The 120-tick, 3-placement opponent beat the training search in only three of four side-swapped calibration games; this is limited evidence of local strength, not validation against strong players. `tactical_eval.py` shows the two-stage clone missed a Hog pull with Goblin Hut, Graveyard behind evolved Knight, and the best Ice Wizard defense. The match-level missed-defense and counterpush counters are heuristics and should not be treated as verified missed opportunities. Replay behavior cloning and PPO were not run because the audited replay actions did not establish trustworthy hand, timing, and board-state labels.

## Targeted Hog versus Hut update

The original `scene_hog_hut()` checkpoint fired its play trigger (0.955 probability, 0.23 threshold) but ranked the teacher's center Hut pull 6th among 12 legal plays and chose Knight. The updated candidate features describe each Hut's position relative to the visible Hog and its lane. Regenerating eight full-match teacher examples alone yielded no visible-Hog Hut candidates, so `collect_hog_hut_examples.py` adds 18 clean search-labeled approaches from separate training seeds 11–28. `two_stage_bc.py` retrains the ranker on the combined examples.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python inspect_hog_hut_checkpoint.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python benchmark.py train --seeds 2
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python collect_hog_hut_examples.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python two_stage_bc.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python inspect_hog_hut_checkpoint.py --checkpoint artifacts/two_stage_bc.pkl
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python hog_hut_targeted.py
```

On held-out seeds 301–306, three left-lane and three right-lane Hog approaches, Hut was legal and the trigger fired every time. The updated policy chose a pulling Hut with **zero tower hits in all six**. The teacher-preferred pull ranked first among all legal plays in four cases and second in two right-lane cases; the top-ranked center Hut in those two also pulled and allowed zero hits. The preserved old checkpoint chose Knight in all six and allowed 30 total tower hits. See `artifacts/hog_hut_baseline_diagnostic.json`, `artifacts/hog_hut_targeted.json`, and `artifacts/hog_hut_baseline_heldout.json`. These are isolated simulator scenes; the full benchmark and PPO remain deferred.

## Shared action-model CPU pilot

`shared_policy.py` uses one nonlinear scorer for every legal play on a uniform 1,000-millitile arena grid, plus wait and a legal Hero ability press. This finite grid has 627 positions; it does not represent every continuous simulator coordinate. The same visible-state, card-identity, and reusable spatial features apply to all eight cards. Card behavior comes from search rollout labels, with no card-specific tactical branch in the policy.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python collect_shared_examples.py --horizon 220
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python train_shared_policy.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python shared_hog_regression.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python evaluate_shared_pilot.py
```

The collector scored all legal grid actions in 22 states from four archetypes, scripted/random/search opponents, and separate Hog training scenes: 15,771 candidate labels, with every deck card legal in at least four source groups. The 120-tick probe failed Hog–Hut because it ended before the pull's tower benefit; those artifacts are preserved with `_h120`. The 220-tick checkpoint passes the six held-out Hog pulls with zero tower hits, but the longer teacher horizon favored wait in only one training state.

On matched whole matches at seeds 501–502 against the same held-out search opponent, both the preserved Hog checkpoint and the shared pilot lost **8/8**. Mean tower HP difference was -6,310 for the old checkpoint and -6,396 for the shared pilot. Play rates were 245/1,274 (19.23%) and 247/1,299 (19.01%); waits while a grid play was legal were 31 and 79. Neither policy played Graveyard or Poison in those matches. Results are in `artifacts/shared_pilot_summary.json` and `artifacts/shared_pilot_matches.json`; the new checkpoint is `artifacts/shared_policy_pilot.pkl`, and the preserved old checkpoint is `artifacts/two_stage_bc_hog_v2.pkl`. This small pilot does not justify replacing the old policy or starting PPO.

## RoyaleFish offline compatibility and replay audit

The exact-deck `C-furnace-graveyard-v862.pt` is pinned to RoyaleFish commit `706c5c9acfdba50dd901a8d21014f8eba8b9d96d` under `artifacts/royalefish_20261201/upstream`. FirstLight_CR is pinned to `4c82496ad5af49a3c7ea2392f26ff7bac33d9707` in the same artifact tree. The checkpoint loads on CPU with PyTorch 2.15.0+cpu, RoyaleSim 0.1.59, and card table `client160635007_20261103`. The default-table vocabulary and selected-table unit remap match the checkpoint's 149 card IDs and 244 unit rows. No newer delay-fixed exact-deck file was found on the published main or delay branches. The upstream [training note](https://github.com/fabiospalla9-tech/RoyaleFish/blob/706c5c9acfdba50dd901a8d21014f8eba8b9d96d/docs/new-models-november-2026.md) says v862 was trained with an unintended near-zero command delay.

The pilot compares the pinned RoyaleFish checkpoint with `artifacts/shared_policy_pilot.pkl`, preserving `artifacts/two_stage_bc_hog_v2.pkl`. Both policies face the same frozen search opponent on fresh seeds, with side swaps, four archetypes, symmetric 0 or 30 tick command delay, and no GPU. The RoyaleFish adapter uses the upstream action mapping: wait, four hand slots, three ability buttons, and a 576-cell own-frame placement grid. It uses the upstream play threshold `tau=0.3439` and deterministic argmax. Its input includes the opponent's simulator ability-ready bit and unfiltered simulator entities, so it is a **privileged simulator reference**. `artifacts/royalefish_20261201/input_audit.json` and `mapping_audit.json` record the input check.

```bash
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
python3.12 -m venv artifacts/royalefish_20261201/venv55
artifacts/royalefish_20261201/venv55/bin/python -m pip install 'royalesim==0.1.55' 'numpy==2.5.5'
.venv/bin/python smoke_royalesim.py
.venv/bin/python verify_royalefish_delay.py
RF_DELAY_OUT=delay_both_sides_royalesim055.json artifacts/royalefish_20261201/venv55/bin/python verify_royalefish_delay.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python royalefish_pilot.py --games-per-policy-delay 16 --horizon 120 --positions 2 --seed-start 1501 --tag royalefish_20261201_matched
.venv/bin/python summarize_royalefish_pilot.py artifacts/royalefish_20261201_matched/pilot_games.jsonl
```

The per-game file is append-only and reruns skip completed seed, matchup, seat, delay, and policy combinations. `artifacts/royalefish_20261201/manifest.json` records checkpoint hashes and versions. The two-side timing probe records Evo Knight submission, execution, appearance, and ready ticks separately at both delays. It also reproduces the upstream bug: setting a reported 30-tick delay after reset still executes the command at the submission tick on both tested simulator versions.

The pinned RoyaleFish replay converter needs `native_runner` from FirstLight_CR and calls `Battle.set_tower_troops` and `set_king_levels`, which neither tested RoyaleSim wheel exposes. An isolated `artifacts/royalefish_20261201/conversion_compat` copy guards those calls and fixes the pinned adapter's double count of `source_final_tower_hp.total`; upstream files are unchanged. It uses the original 50 audited exact-deck JSONL rows and writes each match incrementally:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python artifacts/royalefish_20261201/audit_converter.py
.venv/bin/python artifacts/royalefish_20261201/summarize_converter.py
RF_AUDIT_OUT=converter_50_royalesim055.jsonl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 artifacts/royalefish_20261201/venv55/bin/python artifacts/royalefish_20261201/audit_converter.py
.venv/bin/python artifacts/royalefish_20261201/summarize_converter.py artifacts/royalefish_20261201/converter_50_royalesim055.jsonl
```

On 0.1.59 the converter processed 50/50, accepted 3,865/4,455 recorded plays, and emitted 22,108 samples, but simulated winners matched only 27/50 recorded winners. On documented upstream 0.1.55, it accepted 4,047 plays and matched 29/50 winners. Eight matches use a Royal Chef tower troop that the compatibility copy cannot equip. All 50 original replays have uncertain opening hands and no independent board frames; the converter's 20,120 wait samples on 0.1.59 are simulator labels and none is validated as a legal real wait. See `converter_summary.json` and `converter_summary_royalesim055.json` for placement, timing, truncation, crowns, and tower-HP checks. Replay imitation remains deferred.

## Overnight player-visible RoyaleFish comparison

The provisional offline baseline is `artifacts/overnight_20261202/visible_v3_baseline.json`. It pins the exact v862 checkpoint, adapter class, RoyaleSim 0.1.59, selected `client160635007_20261103` card table (reported fingerprint `cards-160635007-20261103.1`), deterministic play threshold 0.3439, and verified symmetric 30-tick delay. The checkpoint is unchanged. `royalefish_visible` uses our visible tracker for opponent entities, reconstructs opponent Hero button state from visible Hero events, and records opponent plays only after they execute. A fixed observed execution delay lets it place those events at their inferable submission tick in the model's history. The original `royalefish_privileged` path remains available.

The adapter is a **simulator visibility proxy**: health and animation values of on-screen entities come directly from RoyaleSim. `hidden_uids()` identifies underground Tesla, but is not a general invisibility accessor for Ghost or tunneling Miner. Evolved instantaneous spells such as Zap currently use form 0 in visible history when no spawned entity reveals the form; Hero Bowler's ability bit can also differ during an active phase. These limitations and the abandoned v1/v2 adapter diagnoses are recorded in `artifacts/overnight_20261202/observation_audit.json` and `PROGRESS.md`. The six tests in `test_royalefish_visible.py` cover hidden-state invariance and actual hidden Tesla filtering on both seats, exact deck forms, legal play/wait, delayed history ordering, and Hero lifecycle.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python smoke_royalesim.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m unittest -v test_royalefish_visible.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python royalefish_pilot.py --matchups mirror,hog,golem,graveyard --delays 30 --policies royalefish_privileged,royalefish_visible,shared --games-per-policy-delay 8 --seed-start 2501 --horizon 120 --positions 2 --tag overnight_20261202_visible_v3_pilot
.venv/bin/python summarize_overnight.py artifacts/overnight_20261202_visible_v3_pilot/pilot_games.jsonl --policies royalefish_privileged,royalefish_visible,shared
.venv/bin/python verify_overnight.py artifacts/overnight_20261202_visible_v3_pilot/pilot_games.jsonl --matchups mirror,hog,golem,graveyard --seed-start 2501 --seeds-per-matchup 1 --positions 2
```

The 24-game v3 pilot passed exact-ID and delay verification. Across eight matched seats, privileged and visible RoyaleFish had **identical game results** (5 wins, 3 losses; mean tower-HP difference +236), spell use (32 Graveyard, 31 Poison), waits (85.15%), and rejected commands (10). The shared checkpoint lost all eight, played neither Graveyard nor Poison, and had mean tower-HP difference -5,047.5. Visible minus shared tower HP was +5,283.5 per paired seat. No true hidden entity appeared in those games; evolved spell and Bowler ability input approximations did not change their trajectories. This is a small simulator-opponent result, not evidence against strong human players.

A separate stronger-search Tesla probe used seed 4401 on both seats. The search opponent naturally played a hidden Tesla, and the visible encoder excluded it for 76 decision windows across the two games. Visible and privileged RoyaleFish both won 2/2; visible had +79 mean paired tower HP (one +158, one tie), while shared lost both. The sample is too small to establish that hidden-state access never helps. The exact per-game inputs, timing, and outcomes are in `artifacts/overnight_20261202_tesla_hidden_stress/`; reproduce with `--matchups tesla_variant --games-per-policy-delay 2 --seed-start 4401 --horizon 120 --positions 3 --tag overnight_20261202_tesla_hidden_stress` plus the common `--delays 30 --policies royalefish_privileged,royalefish_visible,shared` flags above.

The stronger fresh-seed run uses one frozen `SearchPolicy(120,3)` and includes Mirror, Hog, Golem, Graveyard, and new-to-CR-bot Royal Giant, Logbait, and Tesla deck variants. Absence of these variants from RoyaleFish replay pretraining cannot be verified. It is append-only and resumes by exact seed, matchup, seat, delay, policy, and opponent configuration:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python royalefish_pilot.py --matchups mirror,hog,golem,graveyard,royal_giant_variant,logbait_variant,tesla_variant --delays 30 --policies royalefish_privileged,royalefish_visible,shared --games-per-policy-delay 28 --seed-start 3501 --horizon 120 --positions 3 --tag overnight_20261202_stronger_extension
.venv/bin/python summarize_overnight.py artifacts/overnight_20261202_stronger_extension/pilot_games.jsonl --policies royalefish_privileged,royalefish_visible,shared
.venv/bin/python verify_overnight.py artifacts/overnight_20261202_stronger_extension/pilot_games.jsonl --matchups mirror,hog,golem,graveyard,royal_giant_variant,logbait_variant,tesla_variant --seed-start 3501 --seeds-per-matchup 2 --positions 3
.venv/bin/python analyze_visible_losses.py artifacts/overnight_20261202_stronger_extension/pilot_games.jsonl --older-diagnostics artifacts/overnight_20261202/visible_loss_diagnostics.jsonl --output artifacts/overnight_20261202/visible_loss_audit_84.json
```

The stronger extension completed **84/84 unique games and 28 matched policy triples** across two seeds per matchup. Visible and privileged RoyaleFish each went **17 wins, 11 losses**; shared went **2 wins, 26 losses**. Visible beat shared by +5,337.9 paired tower HP on average (higher in 26/28 seats), played Graveyard 125 and Poison 118 times, waited 84.83%, and had 21 rejected commands. Visible went 1/4 against Hog and Logbait and 2/4 against Golem. Its three Logbait losses all had positive total tower HP but lost on crowns or overtime tiebreak, with no rejected commands. `verification.json` passes exact IDs, environment, forms, and 30-tick execution on both teams; one reproducible spawn-sample misassociation remains in a shared Graveyard game (996/997 sampled appearances at execution +1). Full per-seed W/D/L, paired HP, and loss endings are in `overnight_summary.json`, `visible_loss_audit_84.json`, and `PROGRESS.md`.

## Full-match PPO warm-start pilot

The bounded CPU pilot copies the pinned visible v862 checkpoint, freezes its encoder, and applies two outcome-only PPO updates to its decision and placement heads plus a new value head. Training uses eight complete matches against scripted and search opponents; evaluation uses untouched seeds, both seats, five matchups, and the same frozen SearchPolicy(120,3) for the untrained copy and trained checkpoint. The runner uses the corrected deck, visible adapter, legal action masks, and verified symmetric 30-tick command delay.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python ppo_warmstart.py --tag ppo_warmstart_20261202_pilot
OMP_NUM_THREADS=1 .venv/bin/python audit_ppo.py artifacts/ppo_warmstart_20261202_pilot
OMP_NUM_THREADS=1 .venv/bin/python summarize_ppo.py artifacts/ppo_warmstart_20261202_pilot
```

The untrained copy reproduced 189/189 deterministic full-match decisions, including 26 nonwait decisions. Both PPO updates passed pre-update log-probability ratio and finite-gradient checks and changed the intended heads. In ten matched evaluation seats, trained versus frozen had **3 improved, 3 regressed, 4 unchanged outcomes**; both finished **4/0/6**. PPO lost both Logbait seats that frozen v862 won, with no rejected commands. Keep frozen v862 as the current offline policy. The run manifest, checkpoints, per-game rows, integrity checks, and full result breakdown are under `artifacts/ppo_warmstart_20261202_pilot/` and in `PROGRESS.md`.
