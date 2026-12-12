# Pick-and-place lines

A pick-and-place line has products riding a wide belt, robots that take them off on
the move, and carriers (trays, totes, crates) riding a second belt to be filled. Use
it to answer "how many products does the line miss", "how full do the carriers
leave" and "what does one more cup on the tool, or one more robot, buy".

The bundled model `flow_pick_line.json` is a complete line built the way this page
describes: products in three lanes, two delta cells with two-cup tools, trays of
2 x 3 pockets at chain pitch, a fill rule and missed products by zone, with the
variants "Three-cup tools" and "Plan first". Run it and its variants and compare
the missed products and the full trays.

The bundled model `pick_and_place_line.json` is a larger line of the same kind: four
deltas in two pairs over products arriving in rows of three. Each delta picks a whole
row in one move (`pick_mode` `concurrent`, the tool turned across the belt) and places
it in one row of a tray (the tool turned along the tray belt), tracking the belt at
both. The first pair only uses trays holding at most two products, so it lays each
tray's first row and the second pair completes it. Its variants are "Single-cup tools"
and "Sequential picks".

## The pieces

| Piece | Block | What it does |
|---|---|---|
| Products | [CREATE](../reference/blocks/create.md) in arrival mode `Lanes` | stamps each product with its lane, lateral offset and angle |
| Product belt | [FLOWBELT](../reference/blocks/flowbelt.md) | carries products in place; one nobody takes falls off the end |
| Carrier belt | FLOWBELT with a `pitch` | brings a carrier every pitch of chain travel |
| Carrier | an Entities row with a `carrier` | the pockets a robot fills |
| Robot | [PICKCELL](../reference/blocks/pickcell.md) | picks from its pick areas, places in its place areas |
| Ends | [DISPOSE](../reference/blocks/dispose.md) | missed products, and carriers that leave |

A PICKCELL takes no links: its areas name the belts. Link the CREATE to the product
belt and each belt to its DISPOSE; the carrier belt needs no incoming link, its
pitch starts the flow.

## Products in lanes

The product type's row gives its size, which the pockets and the belt read, and its `shape`: a
solid such as `hemisphere` draws the products as domes on the belt and in the pockets (see
[Entities and attributes](entities-attributes.md#how-a-type-is-drawn)).

```json
{"name": "PRODUCT", "shape": "hemisphere", "color": "#E8A33D",
 "size": {"length": 0.07, "width": 0.07, "height": 0.03}}
```

Each lane has its own offset from the belt's centre line and its own rhythm of
arrivals, used in turn and repeated. `jitter` spreads the position and angle, and
`missing` leaves gaps.

```json
{"name": "products", "type": "CREATE",
 "params": {"e_type": "PRODUCT", "arrival_mode": "Lanes",
            "lanes": [{"lateral": -0.1, "intervals": [1.4, 1.9],
                       "jitter": {"along": 0.02, "lateral": 0.02, "yaw": 30}},
                      {"lateral": 0.0, "intervals": [1.7], "start": 0.5},
                      {"lateral": 0.1, "intervals": [1.5, 2.1], "start": 0.9}]}}
```

## The belts

The product belt needs a length and a speed. `zones` cuts its width into lanes
across, so missed products are counted by zone.

```json
{"name": "infeed", "type": "FLOWBELT",
 "params": {"length": 4.0, "speed": 0.2, "zones": {"width": 0.36, "count": 3}}}
```

The carrier belt brings one `pitch_type` entity every `pitch` of travel. The
spacing is a length, so a belt that slows keeps its carriers the same distance
apart. A model with a flow belt always needs a run length, since the pitch never stops
on its own.

```json
{"name": "trays", "type": "FLOWBELT",
 "params": {"length": 4.0, "speed": 0.12, "pitch": 0.4, "pitch_type": "TRAY"}}
```

## Carriers

A carrier is an entity type whose Entities row has a `carrier` description: its
shape (`tray`, `tote` or `crate`), its pockets as a layout (`slots`), and
optionally an outline sized from the slots, a wall, a margin and a pocket shape.

```json
{"name": "TRAY", "size": {"length": 0.34, "width": 0.24, "height": 0.04},
 "carrier": {"shape": "tray", "outline": "rect", "wall": 0.004, "margin": 0.006,
             "slots": {"grid": {"rows": 2, "cols": 3, "pitch": [0.1, 0.1]}},
             "pocket": {"rect": [0.08, 0.08]}}}
```

A slot may take more than one product (`capacity`), only one product type
(`type`), or fill before others (`per_slot` priorities). Only the free pockets of
the lowest priority level are open.

## The cell

```json
{"name": "cell_1", "type": "PICKCELL",
 "params": {"robot": "Delta picker",
            "tool": {"cups": {"row": {"count": 2, "pitch": 0.1}},
                     "cup": {"radius": 0.015, "height": 0.05, "held_height": 0.03}},
            "pick_areas": [{"belt": "infeed", "from": 1.1, "length": 0.6,
                            "width": 0.36, "height": 0.03}],
            "place_areas": [{"belt": "trays", "from": 1.1, "length": 0.6,
                             "width": 0.3, "height": 0.046}],
            "moves": {"lift": 0.05, "tracking_pick": 0.05, "tracking_place": 0.05}}}
```

`robot` names a record of the model's `robots`. The cell also needs a clock to time
its moves: a `timing` table, or a robot record with `tcp_speed` and `tcp_accel` (see
Timing below); with neither the model does not load.

An area is a stretch of one belt, `length` metres from `from` and `width` across.
It is the robot's software limit: the tool meets a product or a pocket only
inside it. Two cells on one belt never take one product or fill one pocket twice.

### The tool

The cups are a layout in metres from the tool's middle, x along, y across:

| Layout | Example |
|---|---|
| one cup | leave `tool` empty, or `{"row": {"count": 1}}` |
| a row | `{"row": {"count": 3, "pitch": 0.1}}` |
| a grid | `{"grid": {"rows": 2, "cols": 2, "pitch": [0.1, 0.1]}}` |
| a ring | `{"ring": {"count": 6, "pitch": 0.1, "centre": true}}` |
| your own | `{"offsets": [[0, 0], [0.1, 0, 90]]}`, a third value turns the product |

The same layouts describe a carrier's pockets.

### Timing

Give the cell a robot record with `tcp_speed` and `tcp_accel`, and the moves take
the time that profile allows. Or give it a timing table: rows of
`["ptp" or "lift", "empty" or "loaded", millimetres, seconds]`, with a speed
override for picking and one for placing. A table measured on your robot is the
better source; one made up to start with gives the shape of the times, not their
values.

```json
"timing": {"table": {"name": "my robot", "at_override": 1.0,
                     "rows": [["ptp", "empty", 1, 0.0008], ["ptp", "empty", 1000, 0.8],
                              ["ptp", "loaded", 1, 0.001], ["ptp", "loaded", 1000, 1.0],
                              ["lift", "empty", 10, 0.02], ["lift", "empty", 100, 0.2],
                              ["lift", "loaded", 10, 0.025], ["lift", "loaded", 100, 0.25]]},
           "override_pick": 1.0, "override_place": 1.0}
```

With a `robot` that has joints and `reach.at`, a meeting the arm cannot reach is
refused.

## Policies

| Setting | Choices |
|---|---|
| `strategy` | `pick_first` fills the tool, then empties it; `plan_first` waits for free pockets, then picks |
| `pick_mode`, `place_mode` | `sequential` (one product or pocket a move) or `concurrent` (one move for all cups) |
| `pick_policy` | presets `exit` (default: the one leaving soonest), `x_low_first`, `x_high_first`, `y_low_first`, `y_high_first`, `band`, `band_else_exit` |
| `place_policy` | presets `exit`, the four `x`/`y` ones, `emptiest_carrier`, `only_empty`, `fill_limit` |

A preset takes the fields it lacks from the policy: `{"preset": "fill_limit", "filter":
{"max_fill": 2}}` uses only carriers holding at most two products.

A concurrent pick needs a product within `tolerance_pick` of every free cup at once; it
does not fall back to one product a move. A row with a product missing is left unless
other products line up with the cups, and rides on to the next cell or off the belt.
| `types` | a reject type never picked, a wildcard type that matches any pocket |

## Line control

A belt's `control` changes the line's speed from what is on it. Each rule watches
a stretch of belt (`at`, `length`) and asks for a fraction of the speed, or a stop:

| Rule | Asks when |
|---|---|
| `fill` | a carrier in the stretch is filled below the fraction `below` (1: not yet full) |
| `crowd` | more than `above` good products are in the stretch |
| `stop` | a good product is in the stretch |
| `missed` | more than `above` products fell off within an `interval` |

```json
"control": {"rules": [{"rule": "fill", "at": 2.4, "length": 0.5, "below": 1, "speed": 0.5}]}
```

`linked` names belts that share the speed. The line runs stopped while a stop is
asked, else at the lowest speed asked. A place area's `speed_adjust` asks the
carrier belt to speed up or slow down by which third of the area the drop falls in.

## Robots as stations on a CONVEYOR

The same kind of line can be built from ordinary blocks: a CONVEYOR carries the trays and
each robot is a carrier BATCH placed on it as a station. Give the BATCH an `on` record
naming the belt, where the robot's reach starts and how long it is, with `"mode": "pass"`:

```json
"on": {"belt": "tray_belt", "at": 1.35, "length": 0.5, "mode": "pass"}
```

A tray then rides through each robot's window at belt speed and never stops. The robot
places products in it while it is inside the window, and the tray leaves with what it got.
An eye past the last robot can retype the trays by fill. The window's length sets how long
each robot has per tray: too short and no tray leaves full.

The CONVEYOR reference describes the other station modes, which stop the belt or take the
item off to one side.

## What a run reports

| Frame | What it holds |
|---|---|
| `pickcell_summary` | per cell: moves, cycles, cycle times and paths, manoeuvres per minute |
| `flowbelt_summary` | per belt: missed and rejected products, full, partial and empty carriers, travel |
| `flowbelt_zones` | per zone of a belt with `zones`: products missed |

The trace has a `cycle_phase` row per move segment with the tool's pose, and a row
per grip and release, which is what a 3D replay draws.

## See also

[FLOWBELT](../reference/blocks/flowbelt.md), [PICKCELL](../reference/blocks/pickcell.md),
[CREATE](../reference/blocks/create.md), [CONVEYOR](../reference/blocks/conveyor.md), [BATCH](../reference/blocks/batch.md), [Entities](../reference/model-file/entities.md),
[Motion cycles](motion.md).
