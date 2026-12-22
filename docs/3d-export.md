# The animated 3D file

A run can be written as one `.glb` file: the model's scene, the items and vehicles that moved through it, the agents that lived in it, and the run's clock, KPIs and block states, all in the one file. Any glTF viewer plays the motion, and a program reads the numbers from the file's `extras` without a viewer. The file's format is named `nagasim-scene/1`.

## What the file is

The file holds the scene (blocks, assets, belts, robots), an animation of the recorded run, and the run's data. Animation time 0 is the clock's `start`, and one animation second is one model second, whatever the model's time unit is. `clock.seconds_per_unit` says how many seconds one model time unit lasts, so a model in minutes shows `60.0`.

- A rotation is stored as 16-bit integer keys.
- A pick cell's grips (PICKCELL) are not animated; the cell's own jointed parts are.
- A window in which nothing appears or moves, and in which no agent stands, writes the scene alone: no motion, no `extras` and no embedded floor plan.
- A colour the file cannot hold stops the writer with one sentence, never a traceback.

## Agents

Every recorded agent that has a place on the floor is one node of the file, at the place and heading the playback gives it. An agent type's `look_3d` sets the altitude, the scale and the mesh, and an agent whose type never moves gets a small turn and size of its own, so a planted forest does not look stamped. The floor grows to cover the agents' spaces, in the colour the building's `ground_3d` names. A viewer therefore shows the run's agents with no other file.

**Mesh or marker.** The engine alone has no mesh library, so it draws each agent as a 1 m cube in the colour of its state. An installed package that provides meshes (the entry point group `nagasim.scene`) draws the look's own mesh, and an agent type with no look keeps the cube. Agents that look the same share one mesh, so a thousand trees cost a thousand small nodes and one tree.

**State changes.** An agent that changes its look during the window has one child node for each look, and all but one are scaled to zero. The swap falls on the first sample at or after the change, as an item's does. A look with `tint` is written once for each colour. A still agent that keeps one look has no animation at all.

**Fire.** With a mesh library, a state with the effect `"fire"` puts flames over a scorched mesh. The flames rise and thin on four flickers that all burning agents share, so their size in the file depends on the window's length and hardly on how many agents burn. The file has no smoke and no light on the ground, and the engine alone shows a burning agent by its state's colour.

**Large populations.** A run records at most `simulation.agents.trace_agents` agents of a population (2,000 unless the model says otherwise), spread over the whole of a larger one. The file holds the recorded agents only, and a WARNING names each population that was cut. Raise `trace_agents` to record more of them.

## What is in `extras`

The run's data is in `scenes[0].extras.nagasim`; the names below are fixed. Every text in it is printable and at most 120 characters, and a block name is cut to fit.

- `format`: `nagasim-scene/1`; `title`: the model's title.
- `clock`: `unit`, `start`, `end`, `warmup`, `seconds_per_unit` and `rate`. `start` and `end` are the first and last sample written, in model time; `rate` is samples per model second.
- `kpis`: a list of `{name, unit, times, values}`, with `unit` `entities`, for `wip`, `created` and `completed`.
- `states`: `{block: {times, states}}`, the state name of each block that has one.
- `fills`: `{block: {times, permille}}`, a block's fill in thousandths.

Every series keeps its changes only (the first sample, then each sample that differs from the one before), in model time. A series that never changed has one entry.

The nodes carry their own `extras`, not under `nagasim`. A block's root node holds `{block, type, kind}`, where `kind` is one of:

- `tile`: a placed block drawn as tiles, or an asset whose mesh did not load;
- `belt`: a belt, a deck or a kit piece;
- `robot`: a robot;
- `mesh`: an asset whose mesh loaded.

An agent's node holds `{kind: "agent", population, index}`, the population's name and the agent's number in it, and is named `agent:<population>#<index>`. An item node holds `{kind: "item", form}`: `form` is the generated form, else the template's kind. A spec form such as `carrier:{...}` is cut to its kind, and several forms are joined with `+`.

## Make one from the command line

`naga run` writes the file when it is given `--export gltf:PATH`. `--from T` and `--to T2` (model time, in the model's base unit) choose the window; by default the window starts at the warm-up's end and lasts 10 minutes of real playback (600 model seconds), cut to the run's end. A window longer than 60 minutes of playback is cut to 60. `--max-events N` records more events for a longer window; a recording cut at its cap is named in the output.

A file over 25 MB is written again at a lower sample rate, then over a shorter window, and one WARNING says which. `naga` says it in that WARNING and the `study_animation` tool in a sentence of its answer, so a program that needs the whole window reads `clock.start` and `clock.end`.

The example below writes the file for a bundled model and reads it back with the standard library alone: the 12-byte header, then the JSON chunk.

```console
naga run model.json --export gltf:out.glb
```

```python
import json
import struct

data = open("out.glb", "rb").read()
magic, version, length = struct.unpack("<4sII", data[:12])
assert magic == b"glTF" and length == len(data)
chunk_length, chunk_type = struct.unpack("<I4s", data[12:20])
assert chunk_type == b"JSON"
document = json.loads(data[20:20 + chunk_length])
nagasim = document["scenes"][0]["extras"]["nagasim"]
print(version, nagasim["format"])
print(nagasim["clock"])
```

The `clock` line tells how long the window is and how many samples a second it holds.

## From an agent

The `study_animation` tool takes a study, a version and a scenario, and writes `animation.glb` next to `animation.gif` in the study's `versions/<id>/` folder. The `.glb` needs no extra package; the GIF needs `nagasim[plot]`. The file is the one `naga run` writes, so an agent reads it the same way.
