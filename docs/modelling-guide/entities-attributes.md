# Entities and attributes

## Entities

An entity is the thing flowing through the model: a customer, a job, a part. Every entity has:

| Field | Meaning |
|---|---|
| `id` | Auto-assigned identity counter, unique within a replication. |
| `e_type` | Its entity type, upper-cased automatically. Names its row in `entities` and can drive an entity type's `holding_cost` (see [Costing](costing.md)). |
| `creation_time` / `deletion_time` / `throughput_time` | Set by CREATE / DISPOSE; `None` until set. |
| arbitrary attributes | Anything an ASSIGN block sets, e.g. `entity.priority = 3`. Not declared anywhere, not type-checked. |

CREATE's `e_type` parameter sets the type for everything that block creates; a model can have
several CREATE blocks producing different types feeding into the same downstream blocks.

### How a type is drawn

A row in `entities` names the type and how it is drawn: `color`, `shape`, an `icon` and a `size`
(`length`, `width`, `height` in the model's length unit). The 2D shapes are `circle`, `square` and
`triangle`. A solid shape is drawn as that solid in the 3D view, on the hosted 3D page and in a
parts film, and in 2D as the solid seen from the side:

| `shape` | 3D | Made from the size |
|---|---|---|
| `cube` | a box | length x width x height; equal sides make a cube |
| `sphere` | a ball | unequal sides make an ellipsoid |
| `hemisphere` | a dome, flat side down | its height is the dome's |
| `cylinder` | an upright cylinder | a low height makes a puck or a disc |
| `cone` | an upright cone | |
| `capsule` | a pill lying along the length | round across the width and height |
| `torus` | a flat ring | its height is the tube's thickness |

```json
{"name": "PRODUCT", "shape": "hemisphere", "color": "#E8A33D",
 "size": {"length": 0.07, "width": 0.07, "height": 0.03}}
```

A solid with no size takes the default carton size. The shape changes the drawing only: a run's
results are the same with any shape. The Automation library offers each solid as a ready-made type
to drag in and resize: Auto Ball, Auto Dome, Auto Puck, Auto Cylinder, Auto Cone, Auto Cube, Auto
Capsule and Auto Ring.

## Attributes

An attribute is any name you assign with ASSIGN: `entity.<name> = <expression>`. There is no
attribute schema to declare up front -- the first ASSIGN that sets `entity.priority` is what makes
`priority` exist on that entity from then on. Reading an attribute that was never assigned raises
an expression error at run time (fails loud rather than silently returning `None` or 0).

```jsonc
{"type": "ASSIGN", "params": {"assignments": [
  {"target": "entity.priority", "expr": "DISC(1, 0.2, 2, 0.5, 3, 0.3)"},
  {"target": "entity.cost_class", "expr": "'premium' if entity.priority == 3 else 'standard'"}
]}}
```

Assignments in one ASSIGN block run in order, so a later one can read what an earlier one just
wrote (as `cost_class` does above, reading `priority`).

## Reading attributes elsewhere

Any expression -- a DECIDE condition, a distribution parameter, a RECORD's `expr`, a resource's
`ranking_expr` -- can read `entity.<name>` the same way. See
[Expressions and variables](expressions-variables.md) for the full grammar.

## Batch and duplicate entities

BATCH/MATCH wrap several entities into one batch entity (`batch_elems`); the members leave
`live_entities` and carry `in_batch` until SEPARATE splits the batch again. DUPLICATE makes shallow
copies of an entity, each with its own id. See
[Batching and matching](batching-matching.md).
