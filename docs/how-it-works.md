# How it works

```mermaid
flowchart LR
  A["exercise.json<br/>text and timing"] --> B["build.py<br/>poses 80 frames"]
  B --> C["sources/*.blend<br/>checked, editable"]
  C --> D["render<br/>loops and posters"]
  C --> E["export<br/>GLB"]
  F["brand.json<br/>logos and colours"] --> D
  F --> E
  D --> G["library/ or out/BRAND/"]
  E --> G
  G --> H["index.json<br/>your app reads this"]
```

**The body.** Both athletes start from the CC0 MakeHuman mesh, with extra shaping for the muscles, hands and shoulders.
They share one skeleton, so the same script makes both.

**The movement.** A script sets each frame's joints from real constraints: feet on the floor, hands round a bar, back on
a pad. Nothing is motion captured.

**The checks.** Every saved frame is tested for hands leaving the bar, arms through the body, feet off the floor and
equipment through skin. Frame 81 has to match frame 1.

**Muscles.** Each vertex carries a primary and a supporting value. Renders tint them red and teal. In the GLB they are in
the vertex colours, so an app can switch them on and off or use its own colours. They show which muscles a lift trains.
They are not a measurement of muscle activity.

**Clothing in 3D.** Blender corrects the skin and cloth for each pose with modifiers that GLB files can't store. The
exporter turns those corrections into morph targets, so the model in an app matches the render.
