# How do I build a manual task time from its elements?

A manual task is a sum of short elements: scan an order, pick an item, place it, label the box. Keep each element's time in one lookup table, so a time study later changes one number instead of every formula. The script packs orders whose time is the elements of the order plus the elements of each of its lines.

```python
--8<-- "docs/snippets/recipe-labour-elements.py"
```

Save it as `recipe-labour-elements.py` and run it with `python`. The script seeds itself, so the numbers below are the same on your machine.

```text
--8<-- "docs/snippets/recipe-labour-elements-output.txt"
```

## How it works

1. The `labour` table holds seconds per element and `TABLE("labour", "pick")` reads one in any expression; the task time is the per-order elements plus the per-line elements times the lines, over 60 because the model counts in minutes.
2. Rest allowances stay out of the task time when the model simulates breaks and queues, or they count twice; walking is a MOTION move over the model's own distances, not an element.
3. The table's `meta` mark `assumed` makes the trust card count it until a time study replaces the values; published predetermined-time systems are licensed, so measure your own elements.

## Elements used

- Functions: [TABLE](../../reference/functions/model-state.md#table), [DISC](../../reference/functions/random.md).
- Distributions: [CustomExpression](../../reference/distributions/custom-expression.md), [Exponential](../../reference/distributions/exponential.md).
- Blocks: [CREATE](../../reference/blocks/create.md), [PROCESS](../../reference/blocks/process.md), [DISPOSE](../../reference/blocks/dispose.md).
- Python: [`Model`](../../reference/api/Model.md).

Back to all [recipes](index.md).
