# Lay out a model people can read

A model is read by people as well as run, so its process canvas must stay readable however large it grows. The rule is short:

- Group blocks into frames by department, area or work centre.
- A block is 120 x 60 and grows to 200 wide with its name; keep 20 units between things.
- Run auto_layout once, then move what check_layout still names (notes and counters by hand) until no W_LAYOUT_OVERLAP is left.

A model that follows it opens readable in the editor and in a player, whoever built it.

## Groups are frames

A frame annotation is a group: the blocks drawn inside its rectangle belong to it, with no list of members to keep. Give each department, area or work centre one titled frame and place its blocks inside, at least 20 units from the frame's edges and below its title. Frames sit side by side, never one inside another. A text note or a counter may sit anywhere inside a frame, so a note in a frame's corner can head it.

## The layout check

The layout check reports **W_LAYOUT_OVERLAP** for any two things on the top-level canvas that overlap or sit closer than 20 canvas units: blocks, frames, frame titles, text notes and counters. The engine has no fonts, so it estimates each block's width from its name and rounds up, never narrower than the editor draws it. Blocks with no position, or several stacked at exactly (0, 0), count as not placed yet and are skipped. The check is always a warning and runs only when asked, so opening or running a model never reports it:

```console
naga validate model.json --layout
```

A model with two blocks on one spot answers:

```text
WARNING W_LAYOUT_OVERLAP /blocks/1: block cutter and block grinder overlap
    hint: move one of them, or run auto_layout
```

The agent tool `check_layout` reports the same pairs, and `naga generate`, `naga discover` and the player exports (`naga run --player`, `naga scenarios --player`) print what is left. Fix the pairs it names, then check again until it is quiet.

## Auto-layout keeps the groups

The agent tool `auto_layout` lays out each frame's blocks left to right inside the frame, below its title or heading note, and grows the frame to fit; it never shrinks one. Frames keep their reading order and are pushed apart so they stay 20 units clear, and blocks in no frame go below the frames. Notes and counters inside a frame move with it; free notes stay where they are, so a warning between a free note and a block can remain for you to move by hand. Run the check after auto-layout to see what is left.
