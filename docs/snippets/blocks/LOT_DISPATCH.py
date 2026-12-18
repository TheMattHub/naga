from nagasim import build as nb

m = nb.Model(time_limit=100)
m.add_resource(name="M1")
m.add_resource(name="M2")
m.add_resource(name="Scope")
m.add_resource_set(name="Bay", members=["M1", "M2"])
arrive = m.create(distribution=nb.Constant(value=1000), entities_per_arrival=12, max_arrivals=1)
tag = m.assign(assignments=[{"target": "entity.phase", "expr": '"Test"'}])
lots = m.lot_dispatch(phases=["Test"], areas=[{"name": "bay", "stations": "Bay"}],
                      variants=[{"phase": "Test", "area": "bay", "equipment": ["Scope"],
                                 "lot_size": 4, "time": 10}])
test = m.process(action="Delay", distribution=nb.CustomExpression(expression="entity.lot_time"))
arrive >> tag >> lots >> test >> m.release(resource_name="Bay") >> m.separate() >> m.dispose()

results = m.run(seed=1)
print(int(results.kpi("resource/Scope/Total Seizes")), "lots of 4 share one Scope, one after the other;",
      int(results.kpi("resource/M1/Total Seizes")), "ran on M1 and", int(results.kpi("resource/M2/Total Seizes")), "on M2")
