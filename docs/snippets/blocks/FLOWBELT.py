from nagasim import build as nb

m = nb.Model(time_limit=20, time_unit="seconds")
lanes = [{"lateral": -0.1, "intervals": [0.9, 1.3], "end": 10},
         {"lateral": 0.1, "intervals": [1.5], "start": 0.4, "end": 10, "missing": 0.2,
          "jitter": {"along": 0.01, "lateral": 0.01, "yaw": 5}}]
products = m.create(arrival_mode="Lanes", lanes=lanes)
infeed = m.flowbelt(length=2.0, speed=0.25)
missed = m.dispose()
products >> infeed >> missed

results = m.run(seed=1)
log = results["entity_log"]
print(f"{len(log)} products, each fell off the belt {2.0 / 0.25:g} s after it came")
