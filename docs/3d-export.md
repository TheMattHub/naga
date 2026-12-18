# The animated 3D file

A run can be written as one `.glb` file: the model's scene, the items and vehicles that moved through it, and the run's clock, KPIs and block states, all in the one file. Any glTF viewer plays the motion, and a program reads the numbers from the file's `extras` without a viewer. The file's format is named `nagasim-scene/1`.

## What the file is

The file holds the scene (blocks, assets, belts, robots), an animation of the recorded run, and the run's data. Animation time 0 is the clock's `start`, and one animation second is one model second, whatever the model's time unit is. `clock.seconds_per_unit` says how many seconds one model time unit lasts, so a model in minutes shows `60.0`.

- A rotation is stored as 16-bit integer keys.
- A pick cell's grips (PICKCELL) are not animated; the cell's own jointed parts are.
- A window in which nothing appears or moves writes the scene alone: no motion, no `extras` and no embedded floor plan.
- A colour the file cannot hold stops the writer with one sentence, never a traceback.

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

An item node holds `{kind: "item", form}`: `form` is the generated form, else the template's kind. A spec form such as `carrier:{...}` is cut to its kind, and several forms are joined with `+`.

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
