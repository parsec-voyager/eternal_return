"""Flight harness probe (tools/flight_sim.py --probe, a plan with "other_settings": {"record": true}): is a replay
the flight, exactly? At the end, the recording's inputs are stepped again from its start (physics.advance(), as
physics.replay() steps them) and the drone's state compared with the one the flight ended in: REPLAY exact, or how
far apart; and how many frames' moves auto scale held short (the "approach" input under 1), which a replay has to
make the same way."""

import sys

LAST = {}


def frame(t, number, m, scene):
    physics = sys.modules[m.__name__.rpartition(".")[0] + ".physics"]
    if physics.state is not None:
        LAST["state"], LAST["frame"], LAST["physics"], LAST["drone"] = (physics.state, physics.frame, physics,
                                                                        m.drone_obj)


def report(out):
    if not LAST:
        print("REPLAY: no flight")
        return
    physics = LAST["physics"]
    take = physics.Recording.of(LAST["drone"])
    if take is None:
        print("REPLAY: no recording (the plan's other_settings need \"record\": true)")
        return
    state, held = take.start_state(), 0
    for each in range(take.start_frame + 1, LAST["frame"] + 1):
        inputs = take.inputs_at(each)
        held += inputs["approach"] < 1.0
        state, _ = physics.advance(state, inputs, take.dt, take.recenter_distance)
    flown = LAST["state"]
    apart = max(abs(a - b) for a, b in zip(tuple(state.position) + tuple(state.velocity) + tuple(state.orientation),
                                           tuple(flown.position) + tuple(flown.velocity) + tuple(flown.orientation)))
    print(f"REPLAY {'exact' if apart == 0.0 else f'OFF by {apart:.3g}'}: {LAST['frame'] - take.start_frame} frames "
          f"stepped again, {held} of them held short of what auto scale measures to")
