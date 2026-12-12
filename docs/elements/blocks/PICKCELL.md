Use PICKCELL for one robot of a pick-and-place line. It is a delta or another picker that takes products off a [FLOWBELT](flowbelt.md) and puts them into the pockets of carriers riding another. It has no links: its areas name the belts. For a robot that loads a carrier waiting at a station, a [BATCH](batch.md) with a robot is the right block.

## Behaviour and rules

A pick or place area is a stretch of one belt. It runs `length` metres from `from` along the belt and `width` across it, centred `lateral` to the left of its line. The tool meets a product or a pocket at the area's `height`. The candidates are the items in its `search` stretch, which may start upstream of the area or run past its exit.

The area itself is the robot's software limit. The tool's centre must be inside it when the tool meets a target and when it stops tracking it. A target the robot could only meet outside is left alone while its belt moves, and becomes a candidate again when the belt stops. With `moves.on_limit` set to `stop`, such a target ends the run with an error instead.

Each move is gated. The tool hovers to where the target will be, turning on the way, and waits there if the target has not yet entered the area. It then descends, grips or releases, tracks the belt for a fixed time and lifts. The meeting point is solved from the belt's speed, so the tool arrives when the target does.

A timing table times the hover and the vertical legs, empty and loaded. The pick sequence and the place sequence each have their own speed override. Without a table, the robot record's `tcp_speed` and `tcp_accel` time the moves.

The strategy `pick_first` fills the tool, then empties it. The strategy `plan_first` waits until a place area holds a free pocket of the plan's type, then picks the plan's count. A sequential mode serves one product or pocket per move. It takes the cup that leaves another free cup nearest the next target. A concurrent mode turns and places the tool so every cup meets its own target within the tolerance.

Candidates are ranked by a policy; `exit`, the default, puts first the one leaving its area soonest. Areas are served most urgent first.

A carrier is any entity type whose Entities row has a `carrier` description. Only the free pockets of its lowest priority level are open, and a product goes only into a pocket of a matching type. The `types.reject` type is never picked, and the `types.wildcard` type matches any other.

Products and pockets are claimed when a move is planned, so two cells on one belt never take one product or fill one pocket twice. A placed product is loaded into its carrier and leaves the run with it.

The robot never polls. It sleeps until an item enters one of its search stretches, a belt of its changes speed, or another cell gives back a product or fills a pocket. Every segment is a `cycle_phase` row of the trace with the tool's pose at its end. Every grip and release is a row with its cup, product and pocket.
