from nagasim import build as nb

# Packing one order is a sum of manual elements: scan the order, then for each line pick, scan and
# place the item, then label the box. The element times (seconds) live in one table, marked as
# assumed until a time study replaces them; the task time reads it with TABLE().
m = nb.Model(time_limit=4000, warmup=0)
m.add_table(name="labour", keys=["order scan", "pick", "item scan", "place", "label"],
            values=[4, 6, 3, 4, 8], meta={"status": "assumed", "source": "estimate, replace by a time study"})
m.add_resource(name="Packer")

# Lines per order: 2, 4 or 6 with probabilities 0.3, 0.5, 0.2 (mean 3.8). Rest allowances stay out:
# the packer's breaks and the queue are simulated, so adding them here would count them twice.
lines = "DISC(2, 0.3, 4, 0.5, 6, 0.2)"
seconds = (f'TABLE("labour", "order scan") + TABLE("labour", "label") + {lines} * '
           f'(TABLE("labour", "pick") + TABLE("labour", "item scan") + TABLE("labour", "place"))')
task = nb.CustomExpression(expression=f"({seconds}) / 60")    # the model's unit is minutes

orders = m.create(distribution=nb.Exponential(rate=1 / 2))
orders >> m.process(resource_name="Packer", distribution=task) >> m.dispose()

results = m.run(replications=10, seed=1)
by_hand = (4 + 8 + 3.8 * (6 + 3 + 4)) / 60
print(f"task time by hand: 4 + 8 + 3.8 x (6 + 3 + 4) = 61.4 s = {by_hand:.3f} minutes")
print(f"packer busy {results.kpi('resource/Packer/Usage % (snapshot)'):.1f}% "
      f"(one order every 2 minutes: {100 * by_hand / 2:.1f}% by hand)")
