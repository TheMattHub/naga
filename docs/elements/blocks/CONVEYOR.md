Use CONVEYOR for a belt where length, speed and spacing matter. Parts take time to travel, the belt holds a limited number of them, and a blocked exit backs parts up. If the stretch is only a wait with no capacity, a [DELAY](delay.md) is simpler. For a vehicle that picks up and carries a part, use [TRANSPORT](transport.md).

## Behaviour and rules

The belt holds `floor(length / spacing)` parts, at least one. A part takes `length / speed` to cross. Consecutive parts enter at least `spacing / speed` apart, so the belt can never feed faster than that. If `length` is 0, the length is the network distance between `from_node` and `to_node`.

A full belt, or one whose entry rhythm is not met, holds back the station that feeds it. That station keeps its finished part and its resource. This is blocking after service, the same rule that [BUFFER](buffer.md) follows.

At the exit, a part leaves only when `exit_resource` (if set) is taken and any downstream belt has room. The part carries the resource on, so release it downstream, for example with a PROCESS whose action is Delay Release. With neither, the belt is a delay with a capacity.

With `accumulating` on, a blocked part stops at the end and the parts behind pack against it. With it off, the whole belt stops. Optional `stops` halt each part at a point, `diverts` send some parts out sideways on the links after the first, and `merges` let parts from another block join. The `conveyor_summary` frame reports occupancy, blocked time and transit time.

A PROCESS, DELAY or carrier BATCH can sit on the belt as a station. Its own `on` parameter places it: `{"belt": <this conveyor>, "at": <where the station starts, in the unit of length>, "length": <how much belt it covers>, "mode"?: ...}`. The belt's parts reach the station without a link, and the station always gives the part back to the belt. A station holds one part at a time, in one of three modes:

- `stop_belt` (the default): the whole belt halts while the station holds a part, accumulating or not. The belt is cut into sections at build time, and the results frames report them as `<belt>/1`, `<belt>/2` and so on; the trace and the 3D view show one belt.
- `pass`: a carrier BATCH loads a carrier while it rides through the station at belt speed. The carrier leaves with what it got.
- `side`: the part is taken off beside the belt onto the station's area. The belt keeps running, so parts behind ride past, and the part goes back on at the station's end when there is room. `"side": "left"` (the default) or `"right"` of travel.

A station's floor place follows its belt (`at + length / 2`, a belt width off for `side`). A station lies strictly inside the belt, overlaps no other station or point, and has no outgoing link. `stop_belt` needs a belt with no diverts, merges, zones or release rule. `side` needs an accumulating belt with no zones. `pass` is for a carrier BATCH only. In the editor, drop or drag the block onto a belt in the floor plan to put it on, and drag it off (or hold Alt) to take it off.
