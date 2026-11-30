---
name: emulating-plc-logic-in-oip
description: Use when the PLC control logic of a line (conveyors, a wrapper, a press, sensors) should be built or proved on an emulated plant before commissioning, or when a Naga model should be checked against a physics line, using Open Industry Project (OIP) through its desktop MCP server alongside the Naga engine; also for virtual commissioning, Structured Text (IEC 61131-3) a test must prove, or a Naga twin reading OIP over OPC UA.
---

# Emulating PLC logic in OIP with Naga

Naga answers the capacity question (rates, buffers, how many machines); OIP proves the control logic
on a physics line with its own PLC; Naga's twin then reads the running OIP line over OPC UA and checks
that model and line agree. This skill is the order of work and the traps; the facts stay with the
tools: OIP's `get_guide` (parts, tags, the ST dialect, the test format) and Naga's model tools and
`naga <command> --help`.

## Connect

- **Naga:** the `naga` plugin's MCP server (`pip install "nagasim[mcp]"`), plus the `naga` CLI for the twin.
- **OIP:** the desktop app (openindustryproject.org), Settings > Agent connections on, then
  `claude mcp add --transport http oip http://127.0.0.1:5189/mcp`. The tools work only while the app is
  open on a window, one project at a time.
- **OPC UA:** in OIP's PLC panel tick "Publish the program's variables" (a person's step, no tool sets
  it). The server listens on the port that panel shows (4843 by default), no security, anonymous,
  node ids `ns=1;s=<Tag>`.

## Steps, each with its check

1. **Size it in Naga.** Build or open the model; `validate_model`, `run_model`. Check: no problems,
   utilisation and queues plausible. Note the cycle times and lengths you assumed.
2. **Read OIP's guide.** `get_guide`, then `get_package` for every part you will place. Check: you know
   each part's frame (origin, flow direction), its tag params and their direction.
3. **Lay out in OIP with its tools only.** `add_part`, then `snap_part` / `add_part` with `onto` to seat
   conveyors and devices; never write an OIP scene file by hand. Check: `get_problems` shows wiring
   warnings only for tags the program does not handle yet.
4. **Program.** `set_program` with `VAR_INPUT` for what the program reads and `VAR_OUTPUT` for what it
   commands; a Start/Stop latch that starts stopped. Check: `set_program` returns no problems and
   `get_problems` lists only tags no part connects: the buttons (Start, Stop) and program outputs
   no part reads (a `Running` latch, a count of processed items).
5. **Test the outcome.** `run_test` with a Start input and checks on outcome and liveness: things ship
   (`SinkCount` eventually at least N), every shipped item was processed (a counter tag at least another),
   the station both stops and runs again. A zone `probe` count of at most 1 on the station states
   "one at a time" directly. If the guarded case never arises at the normal feed (the hold never
   triggers), force it: a `faults` entry such as `actuatorDead` on the station for a span, or a burst
   of arrivals. Use `trace` before changing anything when it fails. Check: it passes.
6. **Prove the test can fail.** Break one rung (drop the hold), `run_test`: it must fail; a test
   that still passes never exercised that rung. Restore,
   rerun, `save_test`.
7. **Mirror in Naga.** Measure in OIP (trace the busy tag for the cycle; read positions for spawner to
   station axis and axis to exit) and put those numbers in the Naga model. Check: Naga's time in system
   is within a few percent of OIP's.
8. **Read it live.** Add an `opcua` data source to the model, a connections file and a counter mapping
   (see references/worked-example.md); `naga plant check`, then run OIP (`run`, press Start) and
   `naga twin run ... --connections FILE`; for a short run add `--forecast-every 30s --max-cycles N`
   (forecasts default to every 5 min). Check: forecasts `ok`, the twin's counters follow OIP's tags.

## Traps found on a real line

- OIP's stretch wrapper conveys along its local -Z: for a line along +X give it `rotationY` -pi/2.
  Wrong, the load stalls against the column or stops short of the station.
- A spawner whose product is `oip.unit-load` counts but makes no cargo; use a pallet-sized `oip.box`.
- OIP's live sim nearly stops while its window is minimised or covered (seen: under 1 s of sim in
  60 s), and `capture_view` then returns an old picture: keep the window visible for any live run.
  `run_test` is not affected.
- A single `set_tag` Stop was once lost (cause unknown): hold a Stop with `force_tag`, press Start
  with `set_tag` true then false and check `Running` latched.
- A counter-only mapping forecasts from an empty line (exits run about the WIP low) and warns
  `W_STATE_NOT_COVERED`: expected, not an error. So is `W_PLANT_EPOCH` with the 1970 epoch of the
  example mapping: live readings are stamped in Unix seconds, so it only means stamps do not read as dates.
- The twin refuses a typed conveyor (`type` plus `path`) with stops, diverts or merges
  (`E_TWIN_STATE`); a plain typed bed is fine. Older nagasim releases refuse every typed conveyor:
  use plain ones (`length`, `speed`, `spacing`) there.
- OIP's live sim runs on wall-clock time; `run_test` is deterministic and fast (400 s in about 1 s), so
  prove logic with `run_test` and keep the live run for the twin.
