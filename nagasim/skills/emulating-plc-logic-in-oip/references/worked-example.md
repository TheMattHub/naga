# Worked example: a stretch-wrap line

A pallet line built and proved this way: pallets arrive about every 50 s, ride a roller infeed into a
stretch wrapper's station, are wrapped one at a time and leave on an outfeed. The numbers below are
from one run of OIP desktop 0.1.0; take your own from your line.

## OIP layout (through the tools)

| Part | Package | Placed | Tags |
|---|---|---|---|
| Station | `oip.roller-conveyor`, length 3, 0.4 m/s | `add_part` at [0, 1, 0] | runTag `StationRun` |
| Infeed, Outfeed | `oip.roller-conveyor`, length 4, 0.4 m/s | `snap_part` onto Station, near either end | `InfeedRun`, `OutfeedRun` |
| Wrapper | `oip.stretch-wrapper`, standHeight 1 | at [0, 1, 0], `rotationY` -pi/2 | start `WrapStart`, enable `Running`, busy `WrapBusy`, done `WrapDone`, in position `InPos` |
| Pallets in | `oip.box-spawner`, product `oip.box` 1.2 x 1.0 x 1.2 m, 1.2 a minute, jitter on, `conveyorId` the infeed, `keepSpacing` | over the infeed tail | run `SpawnerRun`, count `SpawnCount` |
| Infeed eye | `oip.diffuse-sensor` | `add_part` with `onto` the infeed, near its head | `InfeedEye` |
| Shipped | `oip.despawner` | past the outfeed head, on the floor | count `SinkCount` |

## The program's logic (Structured Text)

Inputs: Start, Stop, InfeedEye, InPos, WrapBusy, WrapDone, SpawnCount, SinkCount. Outputs: Running and
the run tags. Internal: Step, Occupied, EyeWas, Wraps.

```
Running := (Start OR Running) AND NOT Stop;
IF EyeWas AND NOT InfeedEye THEN Occupied := TRUE; END_IF;   (* a pallet entered the station *)
EyeWas := InfeedEye;
CASE Step OF
  0: IF InPos THEN Step := 1; END_IF;                        (* centred under the arm *)
  1: IF WrapBusy THEN Step := 2; END_IF;
  2: IF WrapDone THEN Step := 3; Wraps := Wraps + 1; END_IF;
  3: IF NOT InPos THEN Step := 0; Occupied := FALSE; END_IF; (* it has left *)
END_CASE;
SpawnerRun := Running;
InfeedRun := Running AND NOT (InfeedEye AND Occupied);       (* one pallet at a time *)
StationRun := Running AND (Step = 0 OR Step = 3);
OutfeedRun := Running;
WrapStart := Running AND Step = 1 AND NOT WrapBusy;          (* one rising edge a pallet *)
```

## The test (`run_test`, then `save_test` with the spec under `spec`)

```json
{"name": "pallets are wrapped one at a time and shipped", "duration": 400,
 "inputs": [{"at": 0.5, "tag": "Start", "value": true}, {"at": 1, "tag": "Start", "value": false}],
 "checks": [
  {"tag": "SinkCount", "eventually": true, "min": 3},
  {"tag": "Wraps", "always": true, "min": {"tag": "SinkCount"}},
  {"tag": "StationRun", "eventually": true, "equals": false},
  {"tag": "StationRun", "eventually": true, "from": 300, "equals": true},
  {"tag": "WrapBusy", "eventually": true, "equals": true}]}
```

It passed with 9 wrapped and 9 shipped. With `StationRun := Running;` (the hold removed) the second
check failed, so the test proves the hold.

## The Naga mirror

- Measured in OIP: a wrap cycle of 27.8 s (WrapBusy true to false), 4.7 m from the spawner to the
  wrap axis and 5.5 m from the axis to the outfeed end, at 0.4 m/s.
- Model: CREATE `Pallets in` (Uniform 25 to 75 s), CONVEYOR `Infeed` (`length` 4.7, `speed` 0.4,
  `spacing` 1.2), a PROCESS `Wrapper` of 27.8 s, CONVEYOR `Outfeed`
  (`length` 5.5), DISPOSE.
- Result: 53.4 s a pallet in Naga against about 54 s in OIP.

## The live files

The model's data source:

```json
"data_sources": [{"name": "oip", "kind": "opcua", "connection": "oip",
  "location": "ns=1;s=SpawnCount\nns=1;s=SinkCount", "options": {"interval_ms": 100}}]
```

The mapping (counters, so a forecast starts from an empty line):

```json
{"format": 1, "time": {"epoch": "1970-01-01T00:00:00+00:00", "unit": "seconds"},
 "signals": [
  {"source": "oip", "key": "ns=1;s=SpawnCount", "as": "counter", "block": "Pallets in"},
  {"source": "oip", "key": "ns=1;s=SinkCount", "as": "counter", "block": "Outfeed"}]}
```

The connections file is the caller's, never the model's:

```json
{"format": 1, "connections": {"oip": {"kind": "opcua", "url": "opc.tcp://127.0.0.1:4843",
  "private": true, "root": "ns=1;"}}}
```

Then `naga plant check map.json model.json`, start the OIP line, and
`naga twin run model.json --map map.json --connections connections.json --out twin --horizon 300 --every 15s --forecast-every 30s --max-cycles 40`.
