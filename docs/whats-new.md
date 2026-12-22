# What's new

This page gives the major changes of each minor release, newest first: what you can do now
that you could not before, and what changes when you upgrade. Small fixes and details are left
out on purpose. Every change, fixes included, is in the [release notes](changelog.md).

## 0.25: agents in the 3D file, and mistakes found before the run

<!-- --8<-- [start:latest] -->
- **Agents in the animated 3D file.** The `.glb` of a run now holds the agents too, each at its
  place and heading, and shows a state change as it happens. An agent type's `look_3d` names a
  mesh, an altitude, a scale and an effect such as fire for each state; the engine alone draws a
  cube in the colour of the state. A run records up to 2000 agents of a population, spread over
  all of it, where it used to record the first 200.
- **Fleets that change size.** A population can take its size from a model variable through
  `count_variable`, and grows or shrinks whenever the variable is written. A dashboard `button`
  adds a step to a variable at each press, so a live run can add a drone at a time.
- **Mistakes found earlier.** `naga validate` warns when a model has no end and no run length, and
  every check warns when an expression reads an entity attribute that nothing sets. Before, only
  the run stopped on them.
- **More in the summary.** `naga run` prints the statistics the model records and the average wait
  for each resource, and `--json` carries both. `naga skill` prints the study guide itself, below
  the folder it is in.
- **Before you upgrade.** Some models give different numbers, because faults were corrected: belts
  with merge priority "merge" or with mixed item lengths at a merge, zoned belts with a divert
  and an eye, jobs preempted in the instant they get their resource, and `accrue: "busy"` failures
  on a machine that a full buffer can hold. An agent now also reads its own writes within one
  firing. The bundled models give the same numbers, and the model schema stays 34.

```python
from nagasim.core.session import SimSession

# A fleet of three whose size follows the variable `fleet`.
model = {"simulation": {"time_limit": 100},
         "variables": [{"name": "fleet", "initial": 3}],
         "agent_types": [{"name": "Drone", "initial_state": "Idle", "states": [{"name": "Idle"}]}],
         "populations": [{"name": "Drones", "type": "Drone", "count_variable": "fleet"}],
         "blocks": [], "links": []}
session = SimSession(model, seed=1)
session.advance(to=50)
session.set_variable("fleet", 5)      # two more from here on
results = session.finish()
print(results["agent_summary"])
```
<!-- --8<-- [end:latest] -->

## 0.24: runs in 3D, warehouses and test plants

- **A run as an animated 3D file.** `naga run MODEL --export gltf:PATH` writes the recorded run
  as one `.glb` that any glTF viewer plays, and the `study_animation` tool writes one beside its
  GIF. The file also holds the run's clock, its WIP and counts, and each block's state, so a
  program reads the numbers without a viewer. `--from` and `--to` choose the window, and a file
  over 25 MB is written again with less motion. With the engine alone, library blocks are drawn
  as tiles.
- **Warehouses.** The `storage` section lays out the slots of an aisle served by a stacker crane
  or by shuttles that keep to one level, and picks a slot at random, by class or by turnover.
  `PICKROUTE()` gives the metres a picker walks for an order under four routing rules, the
  shortest included. Vehicles report the share of their time spent waiting in traffic, and the
  bundled `warehouse_library` now uses all of these.
- **Test plants.** LOT_DISPATCH forms lots of one type and starts each with its machine and
  equipment taken together; with a shift schedule, only when the work fits before the shift
  ends. CREATE can release work against a daily plan or under a CONWIP cap, and a failure can
  count working time only and interrupt or hold the job it hits. WIP per type and station use
  come as new tables, and the bundled `test_plant` compares push with CONWIP.
- **Answers that say what they left out.** `naga run` and the player's trust card name the checks
  that could not run, and why. `naga discover LOG --player FILE` plays the recorded log beside one
  run of the model it discovered, so the two can be compared by eye. Agents start with the study
  tools only, and the browser viewer page is now about 3.3 MB.
- **Before you upgrade.** `nagasim.core.clipboard`, `link_tools`, `search` and `outline` moved to
  the product. `naga run --json` rows carry `key`, `mean`, `ci95` and `n`, without `metric` and
  `half_width`. `naga plant watch` is now `naga watch --map`, `naga policy-eval` is retired in
  favour of `run_scenarios(policies=)`, and `naga mcp --tools all` brings back every tool.
  `Usage %`, `Idle %` and `Down %` now sum to 100, so the six bundled models with failures give
  different numbers, and so do `automation_floor` and `warehouse_library`. The bundled
  `flow_pick_line` is gone; `pick_and_place_line` has its scenario. A floor plan on a network
  share is read only from the model's own folder.

```python
from nagasim.core import pickroute

# One order of 4 lines in 3 aisles of 10 slots, 10 m long and 4 m apart: the mean metres walked,
# with lines drawn at random, then 80% of them on the 20% of slots nearest the depot.
for rule in pickroute.RULES:
    spread = pickroute.mean_distance(4, rule, 3, 10, 10, 4)
    by_class = pickroute.mean_distance(4, rule, 3, 10, 10, 4, fast_slots=0.2, fast_lines=0.8)
    print(f"{rule:12} {spread:5.1f} m  {by_class:5.1f} m")
```
## 0.23: compare policies, pick lines and vehicle room

- **Compare policies.** A policy is a scenario: `naga scenarios --policies MODULE[:NAME]
  --baseline NAME` and `run_scenarios(policies=, baseline=)` run each policy on the paired seeds
  and add a `Gap %` column against the benchmark, with a gap chart per KPI in the report. A
  controller can be a class or a callable with no `decide`, built once per run, and its
  `collect()` dict comes back in `controller_state`. A controllers key that names no decision
  point is refused, naming the nearest one.
- **Pick-and-place lines.** FLOWBELT is a wide belt where products keep their place, and PICKCELL
  a robot with a multi-cup tool that picks off such belts into carriers, timed by a table or the
  robot's speed. A PROCESS, DELAY or carrier BATCH can also stand on a belt with `on`. The bundled
  models `flow_pick_line` and `pick_and_place_line` show them.
- **Vehicles that keep room.** With `traffic.spacing` on the network, every vehicle holds room
  on the road, a two-way segment is two lanes, and a lock-up stops the run with a named deadlock.
  A charger's `Avg Wait` counts the wait on the road for room. Four bundled vehicle models now run
  with it on, so their vehicle KPIs differ from 0.22.
- **Layouts and players you can read.** `check_layout` and `naga validate --layout` report
  `W_LAYOUT_OVERLAP` for things on the canvas closer than 20 units, and auto-layout keeps frames
  as groups. `naga run --player` and `naga scenarios --player` take `--from` and `--to` to
  record a window of a run and `--max-events` to record more of it. Agents get a shorter tool
  list: no annotation titles, descriptions under 1,000 characters, and `naga examples` prints
  names only (`--long` adds titles).
- **Before you upgrade.** Model schema 33 removes the robot BATCH multi-pick (`picks`, `tool`,
  `work_height`): a file that used it is refused with a hint to PICKCELL over FLOWBELT; to keep
  a `work_height`, raise the pattern's `deck_height`. A controllers key that named no decision
  point used to be ignored and is now an error. The four vehicle models above, and a charger's
  `Avg Queue` under spacing (vehicles on the node only), give different numbers.

```python
from nagasim import api


class Order:                      # a class is a factory: one instance per run
    def decide(self, request):
        return 0

    def collect(self):
        return {"asked": 1}


try:
    api.run_model("lost_sales_policy", replications=1, seed=0, controllers={"replenis": Order})
except ValueError as err:
    print(err)    # the key names no decision point: did you mean 'replenish'?
```

## 0.22: conveyor lines on the floor and lean logs

- **Conveyor lines on the floor.** A CONVEYOR can follow a `path` of straights and arcs, with
  ports that links name. Five belt types (`belt`, `roller`, `chain`, `pallet`, `mdr`) set
  datasheet defaults, an item with a `size` takes its own length, and belts gain zones, release
  and routing rules, divert angles and the CONVEYOR_TRANSFER block (pop-up, turntable, lift). A
  link may be an area link with a `delay` and a `capacity` instead. The bundled model
  `conveyor_line` shows a line, and the agent tools `place_piece`, `place_transfer`,
  `place_feeder`, `get_ports` and `check_layout` build one.
- **Typed belts in states and twins.** An initial state or a twin started from a plant can carry
  parts on a typed belt. A typed belt with stops, diverts, merges, zones, photo-eyes, a release
  rule or `one_load` is still refused by name.
- **Run log levels.** A run records at `kpi`, `series` or `full`, given as
  `run_model(..., log_level=)`, `simulation.log_level` or `naga run --log-level`, as in the
  snippet below. A frame the level left out raises `NotRecordedError` naming the level to re-run
  at, and studies, DOE and optimisation run at the lowest level that records their KPIs.
- **Logs that say when they were cut.** A resource, resource set or store log cut at its cap
  (default 100,000 rows) warns `W_LOG_TRUNCATED` once per run. `simulation.log_history` sets the
  cap and `simulation.log_resources` keeps a log only for the resources you name; an unlisted
  resource keeps exact utilisation, queue and wait KPIs, but its queue-length mode, percentile
  and std columns read as with logging off.
- **Many edits in one call.** The agent tool `apply_edits` applies a list of model edits as one
  undo step with one validation, and applies none if one fails.
- **Before you upgrade.** In the `link_flow` frame `Transfer Time` is now `Avg Delay`, and a
  link with capacity 0 has no row. The engine needs SimPy 4.1.2 or later, below 5, and a plain
  visit makes about 42% fewer calls. `Resource.queue` is a `collections.deque`: use
  `list(resource.queue)` to slice it. `forecast(...).results` is a series run, so its
  `entity_log` no longer holds the live entities at the end. Studies, DOE and optimisation run
  at the lowest level that records their KPIs, even when the model file sets
  `simulation.log_level`; give `log_level=` to keep more. Of the 62 bundled models 0.21.0 had,
  61 give the same results on two seed sets; `warehouse_library` differs, since its file changed
  (blocks renamed, the dock turned to face its belt).

```python
from nagasim import api

results = api.run_model("conveyor_line", replications=1, seed=0, log_level="kpi")
print(results.log_level)              # kpi
print("conveyor_flow" in results)     # True: the summary frames are kept
print("entity_log" in results)        # False: per-event logs need log_level="full"
```

## 0.21: plain answers and lean results

- **Answers that say yes or no.** A study's write-up, control room and slides open with Yes, No
  or Not clear yet, judged from each goal's 95% interval, and explain the terms they use. A run
  whose law checks fail reads "not valid" with the reason; a run that may be biased low (people
  still inside at the end, a cold start) keeps its numbers with that caveat.
- **Studies a person checks.** `naga study confirm` records a person's own check that the model
  matches reality, and each option's difference from the Baseline comes with its paired 95%
  interval.
- **The whole model is validated.** A misspelt key at any level is named with the nearest valid
  one, scenario override paths are checked, and a zero, negative or empty distribution value is
  refused before the run.
- **Lean results.** `run_model` and `run_scenarios` return only the result frames that have rows,
  as in the snippet below; `keep_empty=True` gives every frame.
  `uncertainty.input_uncertainty_frame` gives input uncertainty as a table, and
  `naga uncertainty --out` writes it.
- **Before you upgrade.** `results["store_summary"]` on a frame with no rows now raises a KeyError
  that names the change: use `results.get(...)`, `in`, or `keep_empty=True`. MCP clients read the
  structured answer instead of the text. Models with a zero or negative distribution value are
  refused. Bundled models give the same results as 0.20.1 (62 of 62, on two seed sets).

```python
from nagasim import api

results = api.run_model("single_server", replications=2, seed=0)
print(sorted(results))                # only the frames that have rows
print(results.get("store_summary"))   # None: this model has no store
```

## 0.20: yards, plugin results and checked studies

- **Cranes, piles and full rows.** Layout-only `cranes` and `stockpiles` sections draw each lift
  and a slab per stored entity in the player, and a block's `queue_row` may give `slots`. A run
  counts the arrivals that find the row full in a `slot_summary` frame, which a study can rank.
- **Plugin results.** A plugin block calls `ctx.record_kpi` and `ctx.add_artifact`, so its own
  KPIs reach `Results["plugin_kpis"]` and studies, and its objects `Results.artifacts`. The plugin
  folders and policy files a person trusts live in a per-user store, and `naga check` opens and
  runs a model before it calls it done.
- **Sharper studies.** `optimize` searches on a percentile or a composite with penalties and checks
  the winner on unseen holdout seeds; `experiments.size_capacity` sizes a capacity on paired
  runs, and `tornado` takes named structural changes. A FixedSchedule takes a `jitter`.
- **Studies you can check.** `naga study rerun` reruns a folder's versions (its `reproduce.json` steps
  only with `--steps`), and `naga study numbers` checks every tagged number of a write-up against its
  source file, as in the snippet below.
- **Before you upgrade.** Bundled models give the same results, except level averages in three
  hybrid models, which differ in the last digit.

<!-- no-run: my_study stands for your own study folder -->
```console
naga study numbers my_study
```

## 0.19: the building around the model

- **A building.** An optional `building` section holds rooms, walls with a height, thickness and
  finish, doors that stay on their wall, floor markings, labels and fixtures, in metres. A run
  never reads it, so it cannot change a result; drawing programs make the floor plan and 3D walls
  from it.
- **Wall checks.** `W_WALL_CROSSING` flags a path that walks through a wall where it has no
  opening, and `W_OPENING_OFF_WALL` a door that cuts no wall.
- **Plainer command line.** `naga run` prints a summary with intervals and law-check warnings
  (`--raw` keeps the old table, `--json` gives data); `naga check --json` gives data too.
- **Your own LOGIC classes.** `naga run --logic MODULE` and `run_model(logic=...)` take LOGIC block
  classes from your module, also with several workers.
- **Before you upgrade.** `InverseGaussian(mu, lambda)` now has mean `mu`, a FixedSchedule CREATE
  no longer adds an entity at its start, and a DECIDE in Condition mode with no true condition and
  no ELSE link stops the run. Bundled models give the same results.

## 0.18: logistics and energy sites as they run

- **Trucks, AGVs and belts.** Trucks unload and load pallet by pallet as carriers, an AGV can stay
  with a part across legs (`keep_vehicle`), and conveyors divert and merge at points along the belt.
- **Bigger sorters.** Sortation takes 1 to 200 lanes and a reject chute, built from a block group that
  a submodel `repeat`s by a parameter.
- **Energy sites.** A CHARGE block charges each EV at its own power under a shared site cap, and a
  `dispatch` section plans storage with a rolling-horizon optimiser.
- **Exact multi-unit seizes.** A seize of several units takes them all at once or none, so
  utilisation and busy cost are exact; `W_SET_PARTIAL_HOLD` is gone.
- **Before you upgrade.** Bundled models give the same results. `fleet_summary` has a new `Held %`
  column, and a model that seizes several units at once may give different (now exact) results.
  Logistics 3.x and Automation 2.x change assets you place from now on; a saved model keeps its own
  copy. A plain http data source behind a proxy is now refused: use its https address.

## 0.17: models that stay readable

- **Name warnings.** `W_LONG_NAME` flags a block or instance name over 20 characters, so a model
  stays readable on a canvas and in a report.
- **Richer playback.** `Timeline.state_at` now reports departures per exit and per block, and what
  ended in each sink, which is what per-exit counters draw.
- **Pictures for assets.** A library asset can carry a small `graphics.icon` line icon, and the 89
  bundled assets do. Auto-layout spaces blocks by their real width.
- **Before you upgrade.** Bundled names are shorter, so `clinic_library` and the three agent-based
  models that had long names draw a new random sample, statistically equal to the old one. Every
  other bundled model gives the same results.

## 0.16: results that say how far to trust them

- **Input uncertainty.** `naga uncertainty` resamples the data behind your distributions and reruns the
  model, so a KPI gets an interval for the run's noise and one for the input's, with the share each
  contributes. `what_if` now says when a verdict is smaller than the input spread.
- **A twin that raises its hand.** A twin alerts when a series shifts and stays shifted, and
  `naga twin --refit` proposes a recalibrated model that you approve or drop. An approved setpoint
  can be written to a soft PLC with `naga plc-write`, a dry run until you add `--write`.
- **More to model and check.** Conveyors take `stops`, and `path_checks` assert the order an entity
  moved through the model. `calibrate(method="abc")` returns a posterior with intervals, and
  `naga explain` ranks what drives a KPI, as in the snippet below.
- **More ways to use the engine.** `SimEnv.as_gymnasium_env()` trains a policy with Stable-Baselines3,
  `naga run --pace` ties the clock to wall time, and `nagasim.simpylog` turns a plain SimPy script into
  a log for `naga discover`.
- **Before you upgrade.** Results change for a model with an accumulating conveyor whose end
  blocks: a part now reaches the belt end no sooner than spacing divided by speed after the one ahead
  left. In the bundled `warehouse_forklifts` the belt's Blocked % falls by 0.01 to 0.03 points and
  throughput is unchanged. Every other bundled model gives the same results.

```console
naga explain single_server "system/Avg Throughput Time"
```

## 0.15: runs you can trust

- **Every run checks itself.** A run is held against the operational laws of queues (utilisation,
  offered load, Little's law, flow conservation), and it warns when too much work is still inside
  at the end or when a warm-up is missing. The warnings name the law and show in the `run_model`
  digest, the study steps and `naga check`.
- **What happened in a run.** `naga facts` lists what nothing else reports: blocks no entity
  entered, resources never used, resources idle while entities waited for them, and entities left
  at the end. These are facts with numbers, never verdicts, and agents get them as `run_facts`.
- **Answers with a verdict.** `what_if` compares a change on common random numbers and adds
  replications until the difference is clear, and `naga verify` checks the engine against nine
  textbook queues.
- **Checks over time, and pictures for agents.** A reality check can now ask that something
  happens `eventually`, or holds `before` or `between` given times, and `view_model` gives an agent
  the model's flowchart as an image.
- **Before you upgrade.** Results keep their values. The system frame gains a measured `Avg WIP`
  row beside `Avg WIP (Little)`, `resource_summary` gains `Queue Length at End`, and
  `run_scenarios` gains `Replications Needed` and `CRN Ratio`, so code that reads frames by
  position sees new rows and columns.

```console
naga facts model.json
```

## 0.14: an offline backup for the tool picker

- **A backup when Haiku cannot answer.** `--tool-picker-backup PATH` names a local or Hugging Face
  CrossEncoder (the `picker` extra). When the hosted Haiku picker fails or has no key, the backup ranks
  every tool, not only `find_tool`'s ten best, so the right tool still comes first more often.
- **Precision by hardware.** A cross-encoder loads in float16 on a CUDA GPU and in float32 on a CPU,
  which keeps the same picks and the best speed on each.
- **New evidence.** The page Pick tools with a small model compares the pickers over the whole 90-tool catalogue.

## 0.13: an assistant runs a simulation study

- **Studies an assistant can run.** The study tools keep a study in a folder: the question,
  goals with KPI ranges, assumptions and their sources, validation, and every model version with
  its checks. Each step runs and checks the whole model, and every answer names the next step, so
  another assistant or a person can resume it.
- **A live control room.** `naga room` or `naga mcp --room` serves the study's page on this
  machine: it updates itself while the chat works, its buttons approve the plan, ask for the next
  iteration or make a deliverable, and it has an assistant of its own.

<!-- no-run: a server that waits for its client -->
```console
naga mcp --root path/to/studies --room
```

- **The right tool, first.** `find_tool` searches the agent tools by intent, and an optional
  tool picker (`--tool-picker gte`, local, or `haiku`, hosted) puts the right one first more often.
- **Before you upgrade:** the `mcp` extra now needs `mcp>=1.19`.

## 0.12: one source of truth for a model's fields

- **Schema and engine agree.** The published JSON schema is generated from the same field table
  the engine validates and flattens with, so an editor or an agent checking a model against the
  schema sees what `naga validate` sees.

```console
naga validate berth_shore_power
```

- **Out-of-range numbers caught at validation.** A number outside its field's bounds, such as a
  zero fleet speed or a negative level inflow, is reported when the model is checked instead of
  failing or crashing the run.
- **Expanded assets save cleanly.** A library asset expanded in place saves a model that
  validates against the schema, with its variables in the same order every time.
- **Before you upgrade:** a model with a number outside its field's bounds is now refused;
  `naga state observe` is removed (a plant's state comes from `naga twin`); and the Python names
  `costs.COST_KINDS`, `SimSession.take_events`, `ModelDocument.set_description_text` and
  `api.run_replication` are gone.

## 0.11: shore power at a berth

- **Shore power at a berth.** A new bundled model feeds ships' hotel loads from the grid up to
  the shore connection and leaves the rest on their auxiliary engines, priced and emitting as
  marine fuel. Four like-for-like scenarios (no shore power, 2 MW, 6 MW, every ship ready) end in
  an investment case that says who pays (the port) and who saves (the shipowners).

```console
naga run berth_shore_power
```

- **Misspelt names caught earlier.** A name passed into a submodel through a parameter, such as
  `POWER(source)` or `TS(profile)`, is now checked when the model is validated.
- **Before you upgrade:** a model whose submodel parameter names an equipment, series or level
  that does not exist is now refused at validation; it failed when run before.

## 0.10: from an event log to a model, energy on every fleet

- **Draft a model from an event log.** `naga discover` reads a CSV or XES log and writes a model
  with arrivals, activity times, routing and resources, and a report that says how far to trust
  it. `--check` tells you first whether the log is good enough. See
  [Event log to model](event-log-to-model.md).

```console
naga discover job_shop_log --check
naga discover job_shop_log -o draft.json --idle-waits
```

- **Energy on every fleet.** `POWER("name")` reads the kW a resource, fleet or charger draws, so an
  energy flow can price, peak-bill and emit equipment power, and any vehicle, worker or gantry
  fleet can carry a battery. Four new bundled models show it on a container terminal and an
  airport apron.
- **A debugger that steps back.** An agent's `debug_run` stops on a condition or one entity,
  steps back exactly to the previous point and steps inside one submodel instance.
- **Before you upgrade:** where a flow's `rate_time_unit` differs from the model's time unit, its
  rates, thresholds and demand charge are now read per the flow's own unit, so those numbers
  change (validation warns with `W_RATE_UNIT_CHANGED`), and flows sharing a tag in two units are
  refused. A battery fleet with an idle draw now charges while idle.

## 0.9: a twin that follows the plant's orders

- **The plant's orders in a forecast.** A plant mapping's `order` signal reads one row per order
  (product, quantity, due date, priority, release, status) from any MES or ERP, and links each job
  on the floor to its order. A forecast then releases the plant's own orders, each once, and never
  one that is held. See [Plant timeline](plant-timeline.md).
- **Advice on orders.** A twin compares `hold`, `release`, `expedite` and `resequence` on the
  forecast, as it does `reroute`, and refuses by name a verb the model cannot answer, for example
  `expedite` where nothing in the model reads a job's priority.
- **Live dashboards.** A model's `dashboard` section can describe a Live page (status, the
  plant's view, the forecast with its accuracy, and the recommendations) for a viewer that reads
  the results of a separately started twin.
- **Before you upgrade:** a state now refuses a key the engine does not know, instead of ignoring
  it. A model file that stores a Live page, or a state that carries an order book, needs 0.9:
  0.8 refuses the first and silently ignores the book in the second.

## 0.8: write a model without an editor

- **Build a model in Python.** `nagasim.build` has one method per block and one constructor per
  distribution, and your editor completes every built-in parameter and unit and flags a
  misspelt one before the model runs:

```python
from nagasim import build as nb

m = nb.Model(time_limit=1000, warmup=100, replications=5)
m.add_resource(name="Server")
arrive = m.create(distribution=nb.Exponential(rate=1.0))
serve = m.process(resource_name="Server", distribution=nb.Exponential(rate=1.25))
arrive >> serve >> m.dispose()
print(m.run().kpis().head())
```

- **Turn any model into that code.** `naga export --python model.json` writes the Python that
  builds it again, the bundled models included, so you can start from an example.
- **Short, readable model files.** `naga fmt` rewrites a file in its shortest form (defaults
  left out) without changing what it does; the bundled models ship that way. Add
  `"$schema": "https://thematthub.github.io/naga/schema/model-v34.json"` and an editor completes
  the keys of a JSON model too.
- **A twin from plant data on more lines.** A state read from a live plant now covers conveyors,
  batches, transfers and robot and cobot cycles, so a twin forecasts the warehouse and
  automation models from what the plant reports; every bundled model a state carries now
  restarts from it exactly.
- **Before you upgrade:** a block parameter left out of a model file now takes its published
  default, and a deterministic Schedule arrival no longer depends on the seed. A file that left
  parameters out may give other results, and a state saved for it must be taken again.

## 0.7: a twin that starts where the plant is

- **Restart a run from any moment.** A state taken from a run carries finite buffers, fleets and
  vehicles, conveyors and formed batches, so a twin starts from where the line stands.
- **An agent writes a whole model in one call** (`write_model`). In the LLM case study this made
  Claude Code more often right through Naga than writing SimPy.
- **Act on a forecast.** A twin recommends actions, `reroute` among them, and can publish its
  advice to an MQTT topic of yours.

## 0.6: the first public release

- **A simulation engine built on SimPy:** a model is a data file of blocks, resources and
  expressions, run from the command line, from Python or by an agent over MCP.
- **Live data and a twin:** readers for files, SQL, REST, MQTT and OPC UA; a twin cycle that
  follows a plant, forecasts, scores each forecast and compares candidate actions.
- **Share a model:** `--player` writes a recorded run as one HTML file; `naga viewer` writes one
  in which the engine runs in the browser.
