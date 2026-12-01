"""Two-side exact-deck execution and Evo Knight deployment timing probe."""
import json
import os
from pathlib import Path

import royalesim

from smoke_royalesim import CARD_TABLE, DECK

SCALE = royalesim.SUBTILE_PER_MILLITILE
ROOT = Path(__file__).resolve().parent


def run(delay):
    b = royalesim.Battle(card_names=None, slot_of_k=[[0,1,2]] * 2,
                         calibration_overrides={"cards.CARD_TABLE": json.dumps(CARD_TABLE)})
    ids = {r[0]: i for i, r in enumerate(json.loads(b.catalogue_json()))}
    deck = [ids[name] for _, name, _ in DECK]
    forms = [form for _, _, form in DECK]
    knight = ids["Knight"]
    evo = [[2 if cid == knight else 0 for cid in deck] for _ in range(2)]
    b.set_command_delay_ticks(delay, delay)
    b.reset(42, [deck,deck], 0, 0, [10000,10000], None, [], forms=[forms,forms], evo_counts=evo)
    assert b.command_delay_ticks() == (delay,delay)
    s = lambda: json.loads(b.state_json())
    for p in s()["players"]:
        assert p["forms"] == forms and p["deck"] == deck
        assert any(r[0] == knight and r[2] == 1 for r in p["evo"])
    b.step([],100)
    slots = [s()["players"][team]["hand"].index(knight) for team in (0,1)]
    cmds = [(0,slots[0],9000*SCALE,10000*SCALE),(1,slots[1],9000*SCALE,22000*SCALE)]
    assert all(b.check_deploy(*cmd)==0 for cmd in cmds)
    response = b.step(cmds,1)
    assert len(response)==2 and all(r[1]==0 and r[2]==100 for r in response),response
    rows = [{"team":team,"delay_ticks":delay,"submission_tick":100,"execution_tick":100 if delay==0 else None,
             "spawn_tick":None,"ready_tick":None,"unit_type":None} for team in (0,1)]
    types = json.loads(b.unit_types_json())
    fields = {name:i for i,name in enumerate(royalesim.ENTITY_FIELDS)}
    for _ in range(delay+25):
        for event in b.step_commands_run():
            tick,team,kind,what,reason=event
            if kind=="deploy" and what==knight:
                assert reason==0
                rows[team]["execution_tick"]=tick
        now=s()
        for team in (0,1):
            e=next((e for e in now["entities"] if e[1]==team and e[3]==knight and e[4]==-1),None)
            if e is None: continue
            if rows[team]["spawn_tick"] is None:
                rows[team]["spawn_tick"]=now["tick"]
                rows[team]["unit_type"]=types[e[fields["unit_type"]]]
            if e[fields["deploy_ticks"]]==0 and rows[team]["ready_tick"] is None:
                rows[team]["ready_tick"]=now["tick"]
        if all(r["ready_tick"] is not None for r in rows): break
        b.step([],1)
    for row in rows:
        assert row["execution_tick"]==100+delay,row
        assert row["spawn_tick"]==101+delay,row
        assert row["ready_tick"]==120+delay,row
        assert row["unit_type"]=="Knight_EV1",row
    return rows


def after_reset_probe():
    """Reproduce the upstream training bug: the setter reports 30 but has no effect."""
    b = royalesim.Battle(card_names=None, slot_of_k=[[0,1,2]] * 2,
                         calibration_overrides={"cards.CARD_TABLE": json.dumps(CARD_TABLE)})
    ids = {r[0]: i for i, r in enumerate(json.loads(b.catalogue_json()))}
    deck = [ids[name] for _, name, _ in DECK]
    forms = [form for _, _, form in DECK]
    b.reset(42, [deck, deck], 0, 0, [10000,10000], None, [], forms=[forms,forms])
    b.set_command_delay_ticks(30,30)
    b.step([],100)
    slot = json.loads(b.state_json())["players"][0]["hand"].index(ids["Knight"])
    response = b.step([(0,slot,9000*SCALE,10000*SCALE)],1)
    now = json.loads(b.state_json())
    appeared = any(e[1]==0 and e[3]==ids["Knight"] and e[4]==-1 for e in now["entities"])
    assert response[0][1]==0 and appeared
    return {"setter_called_after_reset":True,"reported_delay_ticks":list(b.command_delay_ticks()),
            "submission_tick":response[0][2],"spawn_tick":now["tick"],
            "effective_execution_tick":response[0][2],"effective_delay_ticks":0}


if __name__ == "__main__":
    rows = run(0)+run(30)
    target = ROOT / "artifacts" / "royalefish_20261201" / os.environ.get("RF_DELAY_OUT", "delay_both_sides.json")
    target.write_text(json.dumps(rows,indent=2)+"\n")
    print(json.dumps(rows,indent=2))
    bug = after_reset_probe()
    suffix = "_royalesim055" if os.environ.get("RF_DELAY_OUT") else ""
    bug_target = target.with_name("after_reset_delay_bug"+suffix+".json")
    bug_target.write_text(json.dumps(bug,indent=2)+"\n")
    print("after-reset",bug)
