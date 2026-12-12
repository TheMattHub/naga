Use FLOWBELT for a wide belt whose products keep their own place. It is the infeed or collector belt of a pick-and-place line, where a robot needs to know where each product is. Products never queue on it, and one that nobody takes falls off the end. For a belt where parts accumulate behind each other, a [CONVEYOR](conveyor.md) is the right block.

## Behaviour and rules

A product enters at the belt's entry with the `along`, `lateral` and `yaw` it carries. A [CREATE](create.md) in arrival mode `Lanes` stamps them on it. The product keeps its lateral offset and its angle. Its place along the belt is its place at entry plus the belt's travel since then, so a stop and a restart move every product by exactly the travel. It leaves by the outgoing link when it reaches the end; the belt never waits for room there.

The `pitch` brings a `pitch_type` entity (a carrier) to the entry every pitch of belt travel, the first at the start of the run. The spacing is a length of travel, not a time, so a belt that slows keeps its carriers the same distance apart. A model with a flow belt always needs a run length. A pitch never stops on its own, and a needless wake-up left by a speed change or a pick must not end the run.

A `path` lays the belt out in straight and arc pieces, as a CONVEYOR's, and sets its length. The speed is the one the run starts with; a later block may change it.
