(* Scaffolded by add-part --scaffold (src/core/lineScaffold.ts). A scene program is bare VAR blocks and statements,
   no PROGRAM wrapper, so these names ARE the tags the parts are wired to. Replace the logic with your own. *)
VAR_INPUT
  DischargeEye : BOOL;  (* diffuse-sensor-1.tag *)
  SinkCount : INT;  (* despawner-1.countTag *)
  SpawnCount : DINT;  (* box-spawner-1.countTag *)
  Start : BOOL;  (* no start button in the scene: a test (or a watch) presses it *)
  Stop : BOOL;  (* no stop button in the scene: a test (or a watch) sets it *)
END_VAR
VAR_OUTPUT
  Belt1Run : BOOL;  (* belt-conveyor-1.runTag *)
  SpawnerRun : BOOL;  (* box-spawner-1.runTag *)
END_VAR
VAR
  Running : BOOL;  (* starts stopped: Start latches it, Stop drops it *)
END_VAR

Running := (Start OR Running) AND NOT Stop;
Belt1Run := Running;
SpawnerRun := Running;
