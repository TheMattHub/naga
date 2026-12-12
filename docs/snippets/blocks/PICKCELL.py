from nagasim import build as nb

m = nb.Model(time_limit=45, time_unit="seconds")
m.add_entity(name="TRAY", carrier={"slots": {"row": {"count": 2, "pitch": 0.08}}})
table = {"name": "synthetic", "rows": [
    ["ptp", "empty", 1, 0.002], ["ptp", "empty", 2000, 4.0],
    ["ptp", "loaded", 1, 0.003], ["ptp", "loaded", 2000, 6.0],
    ["lift", "empty", 10, 0.05], ["lift", "empty", 100, 0.5],
    ["lift", "loaded", 10, 0.1], ["lift", "loaded", 100, 1.0]]}
products = m.create(arrival_mode="Lanes", lanes=[{"lateral": 0.0, "intervals": [1.5], "end": 20}])
infeed = m.flowbelt(length=2.0, speed=0.1)
missed = m.dispose()
products >> infeed >> missed
trays = m.flowbelt(length=2.0, speed=0.05, pitch=0.3, pitch_type="TRAY", layout_position=[0, -0.5])
trays >> m.dispose()
m.pickcell(home=[0.5, 0.0, 0.05], timing={"table": table},
           pick_areas=[{"belt": infeed.name, "from": 0.0, "length": 1.0, "width": 0.3}],
           place_areas=[{"belt": trays.name, "from": 0.0, "length": 1.0, "width": 0.3}])

results = m.run(seed=1)
log = results["entity_log"]
products = log[log["Type"] == "DEFAULT"]
missed = products["Exited At"].notna().sum()     # fell off the infeed's end
print(f"{len(products) - missed} of {len(products)} products placed, {missed} missed")
