Use LOT_DISPATCH when parts wait for test or process stations that run them in lots of one type, and the lot size depends on which station and equipment run it. The lot forms at the moment it starts, so the station, its equipment and the lot size are chosen together. A [BATCH](batch.md) in front of a station cannot do this. A [SEPARATE](separate.md) splits the lot again after the work.

## Behaviour and rules

An arriving part names its next phase in the attribute `phase_attribute`. It waits in the buffer of one area that runs that phase: an area that already holds a partial lot of its type and phase, else the least loaded one. The block tries each area again whenever a station, an equipment unit or an operator changes, a part arrives, a wait limit passes, or a released part leaves:

- Free stations go in order of their oldest waiting part that they can run. A station with a lot already on its way is skipped.
- For a station, the groups of one type and one phase: the type that has waited longest first, and within a type the most advanced phase.
- For a group, a variant this station can run with the parts waiting. Among those, the one whose equipment the fewest other waiting parts could use, then the lowest load per part, then the first row. Never random.
- A short lot starts only in two cases. With `release_from`, when the type's release target is fully started and no part of the type still in the plant could fill it. With `wait_limit`, once its oldest part has waited that long.
- With `operators`, a lot of a type starts only while one of its operator pools has an idle unit. The operator is checked, not seized.

The lot is one entity of type `lot_entity_type` carrying its parts, with `lot_type`, `station`, `area`, `variant`, `lot_size` and `lot_time` set. It seizes its station (a member of the area's station set) and one unit of each equipment pool together. Then it leaves by the link of its area's row. A RELEASE of the station set frees the station and the equipment.

## Plates

A plate is a fixture a part is mounted on before it is tested. In an area whose row names `plates` (a resource, the area's plate pool), an arriving part takes a plate, then waits for a unit of `plate_by` (an operator) for `plate_time`. Only plated parts join a lot; a part still being plated waits in the buffer and counts as one that can still fill a lot. A part keeps its plate until a RELEASE of the pool, so put that RELEASE where a part passes or leaves for rework. One RELEASE frees one area's pool, so a flow shared by several areas unplates after it splits by area. A part that comes back holding its plate (a recycle) waits in the same area again and is not plated twice.

Without `plate_limit` the plates are unlimited: the pool's capacity is not read. The `plate_summary` frame then reports the peak in use, the plates the area would need. With `plate_limit` the pool's capacity is the limit, and a part waits for a free plate. Set a `wait_limit` with it: plates held by parts of different types that each fall short of a lot are otherwise never given back. Plating is not checked against the shift calendar.
