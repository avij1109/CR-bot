"""Small, resumable CPU PPO warm-start for the visible RoyaleFish policy.

The encoder is frozen; PPO updates the checkpoint's decision and placement
heads plus a new value head. Rewards are terminal match outcomes only.
"""
import argparse
import hashlib
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import royalesim
import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical

from benchmark import SCALE, state
from royalefish_pilot import (
    ROOT, UPSTREAM, VisibleRoyalefishPolicy, load_model, make_battle,
    own_observation, run_game,
)
from visible_tracker import VisibleTracker

SOURCE = UPSTREAM / "models" / "C-furnace-graveyard-v862.pt"
SOURCE_SHA256 = "8203b9e7a5d37cb88e862c205b2324dc7c9bab49ed9074fb0e6430648b12324e"
MATCHUPS = ("mirror", "hog", "golem", "graveyard", "logbait_variant")
DELAY = 30


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_trainable(path):
    net, tau = load_model(path)
    for p in net.parameters():
        p.requires_grad_(False)
    for head in (net.card_head, net.ability_head, net.pos_head):
        for p in head.parameters():
            p.requires_grad_(True)
    net.eval()
    value = nn.Linear(384, 1)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if "value" in payload:
        value.load_state_dict(payload["value"])
    return net, value, tau


def masked_logits(net, tokens, card_mask):
    cls = tokens[0]
    card = net.card_head(cls[None])[0]
    abilities = net.ability_head(torch.cat([cls.expand(3, -1), tokens[6:9]], -1)).flatten()
    logits = torch.cat([card, abilities])
    return logits.masked_fill(~card_mask, -1e4)


def action_logprob(net, tokens, card_mask, action, pos_mask, tau):
    logits = masked_logits(net, tokens, card_mask)
    valid = bool(card_mask[1:].any())
    if not valid:
        return logits[0] * 0, logits[0] * 0
    z = torch.logsumexp(logits[1:], 0) - logits[0] - math.log(4.0)
    play = Bernoulli(logits=z)
    if action == 0:
        return play.log_prob(torch.tensor(0.0)), play.entropy()
    selected = Categorical(logits=logits[1:])
    lp = play.log_prob(torch.tensor(1.0)) + selected.log_prob(torch.tensor(action - 1))
    entropy = play.entropy() + selected.entropy()
    if action <= 4:
        slot = action - 1
        pos_logits = net.pos_head(torch.cat([tokens[0], tokens[1 + slot]])[None])[0]
        pos_logits = pos_logits.masked_fill(~pos_mask.mask, -1e9)
        pos = Categorical(logits=pos_logits)
        return lp + pos.log_prob(torch.tensor(int(pos_mask.selected))), entropy + pos.entropy()
    return lp, entropy


class PositionMask:
    def __init__(self, mask, selected=-1):
        self.mask = mask
        self.selected = selected

    def __iter__(self):
        return iter(self.mask)


class PPOVisiblePolicy(VisibleRoyalefishPolicy):
    def __init__(self, net, value, tau, delay, rng):
        super().__init__(net, tau, delay)
        self.value = value
        self.rng = rng
        self.trajectory = []

    def choose(self, b, seat, catalogue, rng, observation=None):
        self.decisions += 1
        E, G, H, M, ready = self.encode(b, seat, observation)
        n, m = max(1, len(E)), max(1, len(M))
        e = np.zeros((1, n, 20), np.float32)
        e[0, :len(E)] = E
        mem = np.zeros((1, m, 7), np.float32)
        mem[0, :len(M)] = M
        player = state(b)["players"][seat]
        mask = torch.zeros(8, dtype=torch.bool)
        mask[0] = True
        if not player["pending"]:
            for k in range(4):
                if k < len(player["hand_costs"]) and player["hand_costs"][k] * 1000 <= player["elixir_milli"]:
                    mask[k + 1] = True
            for k in range(3):
                mask[k + 5] = b.check_deploy(seat, royalesim.HAND_SIZE + k, 0, 0) == 0
        with torch.no_grad():
            tokens, _ = self.net(torch.from_numpy(e), torch.tensor([len(E)]),
                                 torch.from_numpy(G[None]),
                                 torch.from_numpy(H[None].astype(np.int64)),
                                 torch.from_numpy(mem), torch.tensor([ready]))
            tokens = tokens[0, :9].detach().clone()
            logits = masked_logits(self.net, tokens, mask)
            if mask[1:].any():
                z = torch.logsumexp(logits[1:], 0) - logits[0] - math.log(4.0)
                probability = float(torch.sigmoid(z))
                play = bool(self.rng.random() < probability)
            else:
                probability, play = 0.0, False
            self.gate_probs.append(probability)
            if play:
                probs = torch.softmax(logits[1:], 0).numpy()
                action = int(self.rng.choices(range(1, 8), weights=probs)[0])
            else:
                action = 0
            posmask = PositionMask(torch.zeros(576, dtype=torch.bool))
            command = None
            if 1 <= action <= 4:
                slot = action - 1
                for cell in range(576):
                    cx, cy = cell % 18, cell // 18
                    if seat == 1:
                        cx, cy = 17 - cx, 31 - cy
                    posmask.mask[cell] = b.check_deploy(seat, slot, (cx * 1000 + 500) * SCALE,
                                                         (cy * 1000 + 500) * SCALE) == 0
                if not posmask.mask.any():
                    # A rare card with no legal cells must be a wait; avoid an
                    # invalid action and omit this transition from PPO.
                    action = 0
                    self.waits += 1
                    return None
                p = self.net.pos_logits(tokens[None], torch.tensor([slot]))[0]
                p = torch.softmax(p.masked_fill(~posmask.mask, -1e9), 0).numpy()
                cell = int(self.rng.choices(range(576), weights=p)[0])
                posmask.selected = cell
                cx, cy = cell % 18, cell // 18
                if seat == 1:
                    cx, cy = 17 - cx, 31 - cy
                command = (seat, slot, (cx * 1000 + 500) * SCALE, (cy * 1000 + 500) * SCALE)
            elif action >= 5:
                command = (seat, royalesim.HAND_SIZE + action - 5, 0, 0)
            else:
                self.waits += 1
            logp, _ = action_logprob(self.net, tokens, mask, action, posmask, self.tau)
            value = float(self.value(tokens[0]).squeeze())
            self.trajectory.append({"tokens": tokens, "mask": mask, "action": action,
                                    "posmask": posmask, "logp": float(logp),
                                    "value": value})
            return command


def evaluate_logp(net, transition, tau):
    return action_logprob(net, transition["tokens"], transition["mask"],
                          transition["action"], transition["posmask"], tau)


def ppo_update(net, value, tau, games, optimizer, epochs=2):
    transitions = [(t, reward) for trajectory, reward in games for t in trajectory]
    assert transitions, "no learner decisions"
    before = [float(evaluate_logp(net, t, tau)[0].detach()) for t, _ in transitions]
    ratios = [math.exp(now - t["logp"]) for now, (t, _) in zip(before, transitions)]
    max_deviation = max(abs(r - 1.0) for r in ratios)
    assert max_deviation < 1e-4, f"rollout/update logprob mismatch: {max_deviation}"
    advantages = torch.tensor([reward - t["value"] for t, reward in transitions])
    advantages = (advantages - advantages.mean()) / advantages.std().clamp_min(1e-6)
    targets = [reward for _, reward in transitions]
    rng = random.Random(907)
    last_loss = 0.0
    gradient_norms = []
    for _ in range(epochs):
        order = list(range(len(transitions)))
        rng.shuffle(order)
        for start in range(0, len(order), 32):
            indexes = order[start:start + 32]
            policy_terms, values, entropies = [], [], []
            for i in indexes:
                t, _ = transitions[i]
                lp, ent = evaluate_logp(net, t, tau)
                ratio = torch.exp(lp - t["logp"])
                adv = advantages[i]
                policy_terms.append(-torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv))
                values.append((value(t["tokens"][0]).squeeze() - targets[i]) ** 2)
                entropies.append(ent)
            loss = torch.stack(policy_terms).mean() + 0.5 * torch.stack(values).mean() - 0.001 * torch.stack(entropies).mean()
            assert torch.isfinite(loss), "nonfinite PPO loss"
            optimizer.zero_grad()
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group["params"]], 0.5)
            assert math.isfinite(float(grad)), "nonfinite PPO gradient"
            gradient_norms.append(float(grad))
            optimizer.step()
            last_loss = float(loss)
    return {"transitions": len(transitions), "ratio_max_deviation_before_update": max_deviation,
            "last_loss": last_loss, "gradient_norm_max": max(gradient_norms),
            "gradient_norm_min": min(gradient_norms), "weights_updated": True}


def save_checkpoint(path, net, value, tau, optimizer, batch):
    torch.save({"net." + k: v.detach().cpu() for k, v in net.state_dict().items()} |
               {"value": value.state_dict(), "tau": tau, "batch": batch,
                "optimizer": optimizer.state_dict()}, path)
    check_net, check_value, check_tau = load_trainable(path)
    assert check_tau == tau
    for a, b in zip(net.parameters(), check_net.parameters()):
        assert torch.equal(a, b)
    for a, b in zip(value.parameters(), check_value.parameters()):
        assert torch.equal(a, b)


def probe_copy(source, copy):
    old, tau = load_model(source)
    new, tau2 = load_model(copy)
    assert tau == tau2
    matches = []
    for matchup in ("mirror", "hog", "logbait_variant"):
        for seat in (0, 1):
            battle, catalogue, ids = make_battle(4901 + seat, matchup, seat, DELAY)
            tracker = VisibleTracker(seat, {i: r[2] for i, r in catalogue.items()},
                                     {matchup: {ids["Graveyard"]}})
            a = VisibleRoyalefishPolicy(old, tau, DELAY)
            b = VisibleRoyalefishPolicy(new, tau, DELAY)
            for tick in (100, 300, 500):
                battle.step([], tick - state(battle)["tick"])
                obs = own_observation(tracker, battle, seat)
                c1 = a.choose(battle, seat, catalogue, random.Random(1), obs)
                c2 = b.choose(battle, seat, catalogue, random.Random(1), obs)
                assert c1 == c2 and all(np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y
                                        for x, y in zip(a.last_input, b.last_input))
                matches.append((matchup, seat, tick, c1))
    class ComparingPolicy(VisibleRoyalefishPolicy):
        def __init__(self):
            super().__init__(old, tau, DELAY)
            self.copy_policy = VisibleRoyalefishPolicy(new, tau, DELAY)
            self.compared = self.nonwait = 0

        def choose(self, battle, seat, catalogue, rng, observation=None):
            original = super().choose(battle, seat, catalogue, rng, observation)
            copied = self.copy_policy.choose(battle, seat, catalogue, rng, observation)
            assert original == copied
            self.compared += 1
            self.nonwait += original is not None
            return original

        def record_own(self, *args):
            super().record_own(*args)
            self.copy_policy.record_own(*args)

        def record_enemy_visible(self, *args):
            super().record_enemy_visible(*args)
            self.copy_policy.record_enemy_visible(*args)

        def observe_spawn(self, *args):
            super().observe_spawn(*args)
            self.copy_policy.observe_spawn(*args)

        def observe_ability(self, *args):
            super().observe_ability(*args)
            self.copy_policy.observe_ability(*args)

    learner = ComparingPolicy()
    result = run_game(4907, "hog", 0, DELAY, "royalefish_visible", old, tau, None,
                      120, 2, learner_override=learner, opponent_kind="scripted",
                      shadow_inputs=False)
    assert learner.compared > 0 and learner.nonwait > 0
    return {"idle_probes": matches, "full_match_compared_decisions": learner.compared,
            "full_match_nonwait_decisions": learner.nonwait, "full_match_result": result["result"]}


def append_jsonl(path, row):
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="ppo_warmstart_20261202_pilot")
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    args = p.parse_args()
    assert not (args.train_only and args.eval_only)
    torch.set_num_threads(1)
    torch.manual_seed(20261202)
    assert digest(SOURCE) == SOURCE_SHA256
    out = ROOT / "artifacts" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    copy = out / "v862_untrained_copy.pt"
    if not copy.exists():
        shutil.copy2(SOURCE, copy)
    assert digest(copy) == SOURCE_SHA256
    if not (out / "copy_probe.json").exists():
        (out / "copy_probe.json").write_text(json.dumps(probe_copy(SOURCE, copy), indent=2) + "\n")
    net, value, tau = load_trainable(copy)
    optimizer = torch.optim.Adam([p for p in net.parameters() if p.requires_grad] +
                                 list(value.parameters()), lr=3e-5)
    training = [
        (5101, "mirror", 0, "scripted"),
        (5201, "hog", 1, "search"),
        (5301, "golem", 0, "scripted"),
        (5401, "graveyard", 1, "search"),
        (5501, "logbait_variant", 0, "scripted"),
        (5202, "hog", 0, "search"),
        (5302, "golem", 1, "scripted"),
        (5502, "logbait_variant", 1, "search"),
    ]
    plan = {"source_sha256": SOURCE_SHA256, "copy_sha256": digest(copy),
            "royalesim": "0.1.59", "card_table": "client160635007_20261103",
            "delay_ticks": DELAY, "training": training,
            "evaluation": [(6101 + 100*i, m, seat) for i, m in enumerate(MATCHUPS) for seat in (0, 1)],
            "reward": "win +1, draw 0, loss -1 only", "trainable": "decision and position heads; new value head",
            "frozen": "encoder", "eval": "deterministic v862 tau/argmax, frozen SearchPolicy(120,3)",
            "seed_separation": "training 5101–5502; evaluation 6101–6501",
            "source_path": str(SOURCE), "tag": args.tag}
    (out / "manifest.json").write_text(json.dumps(plan, indent=2) + "\n")
    train_rows = out / "train_games.jsonl"
    if not args.eval_only:
        for batch in range(2):
            checkpoint = out / f"batch{batch + 1}.pt"
            if checkpoint.exists():
                net, value, tau = load_trainable(checkpoint)
                optimizer = torch.optim.Adam([p for p in net.parameters() if p.requires_grad] +
                                             list(value.parameters()), lr=3e-5)
                optimizer.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["optimizer"])
                continue
            games = []
            for game_index, (seed, matchup, seat, opponent_kind) in enumerate(training[batch*4:(batch+1)*4]):
                rollout_path = out / f"batch{batch + 1}_game{game_index + 1}_rollout.pt"
                if rollout_path.exists():
                    saved = torch.load(rollout_path, map_location="cpu", weights_only=False)
                    row, trajectory = saved["row"], saved["trajectory"]
                else:
                    learner = PPOVisiblePolicy(net, value, tau, DELAY, random.Random(seed + 991))
                    row = run_game(seed, matchup, seat, DELAY, "ppo_sampling", net, tau, None, 120, 2,
                                   learner_override=learner, opponent_kind=opponent_kind,
                                   shadow_inputs=False)
                    row["batch"] = batch + 1
                    trajectory = learner.trajectory
                    temporary = rollout_path.with_suffix(".tmp")
                    torch.save({"row": row, "trajectory": trajectory}, temporary)
                    temporary.replace(rollout_path)
                existing = {(r["seed"], r["matchup"], r["seat"], r["batch"])
                            for r in (json.loads(line) for line in train_rows.open())} if train_rows.exists() else set()
                if (seed, matchup, seat, batch + 1) not in existing:
                    append_jsonl(train_rows, row)
                reward = 1.0 if row["result"] == "win" else -1.0 if row["result"] == "loss" else 0.0
                games.append((trajectory, reward))
                print("TRAIN", batch + 1, seed, matchup, seat, opponent_kind, row["result"],
                      row["wall_seconds"], len(trajectory), flush=True)
            stats = ppo_update(net, value, tau, games, optimizer)
            save_checkpoint(checkpoint, net, value, tau, optimizer, batch + 1)
            (out / f"batch{batch + 1}_update.json").write_text(json.dumps(stats, indent=2) + "\n")
            print("UPDATE", batch + 1, stats, flush=True)
    if args.train_only:
        return
    trained = out / "batch2.pt"
    assert trained.exists(), "train first"
    eval_rows = out / "eval_games.jsonl"
    completed = {(r["seed"], r["matchup"], r["seat"], r["policy"])
                 for r in (json.loads(line) for line in eval_rows.open())} if eval_rows.exists() else set()
    for name, path in (("frozen_v862", copy), ("ppo_batch2", trained)):
        model, model_tau = load_model(path)
        for seed, matchup, seat in plan["evaluation"]:
            if (seed, matchup, seat, name) in completed:
                continue
            row = run_game(seed, matchup, seat, DELAY, "royalefish_visible", model, model_tau,
                           None, 120, 3)
            row["policy"] = name
            row["checkpoint_sha256"] = digest(path)
            append_jsonl(eval_rows, row)
            print("EVAL", name, seed, matchup, seat, row["result"], row["wall_seconds"], flush=True)


if __name__ == "__main__":
    main()
