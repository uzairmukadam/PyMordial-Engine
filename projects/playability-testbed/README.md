# PyMordial Playability Testbed

The testbed now submits ECS geometry, camera and lights to
`pymordial-renderer`. It no longer contains a project-local draw loop.

Launch with:

```bash
uv run --package pymordial-playability-testbed python -m playability_testbed.main
```

The project starts the standard Pymordial distribution, Pygame Input, Rapier
Physics, Pygame Audio and OpenGL Graphics. It does not import provider implementations.

## Test controls

| Control | Action |
|---|---|
| W/A/S/D | Move |
| Space | Jump |
| Mouse | Orbit camera |
| R | Reset/respawn |
| C | Select `checkpoint_01`; fall back to `start` in Level B |
| F5 | Reload Level A |
| F6 | Transition A/B |
| F7 | Start bounded async preparation |
| K | Lock KeyboardMouse |
| G | Lock Gamepad |
| F8 | Restore automatic switching |
| H | Snap camera to target |
| Escape | Quit |
| F1 | Cycle dev performance overlay (`off` -> `basic` -> `detailed`) when `PYMORDIAL_DEV_TOOLS=1` |
| F2 | Toggle dev graphics/display panel when `PYMORDIAL_DEV_TOOLS=1` |
| F3 | Toggle dev module/game panel when `PYMORDIAL_DEV_TOOLS=1` |

Developer panels are enabled automatically by the `Debug PyMordial Graphics` VS Code launch config, or from the shell with:

```powershell
$env:PYMORDIAL_DEV_TOOLS = "1"
uv run --package pymordial-playability-testbed python -m playability_testbed.main
```

Gamepad: left stick moves, right stick orbits, South jumps.

Window title reports the active level, control scheme and checkpoint.

## Level A — Test Hub

A single arena with feature zones arranged around the playability area:

- **Movement (south)**: flat ground, shallow/medium ramps, raised platform, gaps,
  narrow walkway, stairs, head-on wall, `start` and `checkpoint_01` spawns.
- **Camera (south-east)**: pillars and corners for obstruction / orbit tests.
- **Shadow (east)**: casters at near/mid/far distances, an elevated caster and a
  receiver wall for cascade / PCSS inspection.
- **SSRT (north)**: metallic reflective floor strip, rectangular glass panel and
  glass sphere with coloured geometry behind them (refraction), warm/cool
  emissive blocks (GI light) and neutral bounce receivers.
- **Materials (west)**: metallic x roughness cube grid, emissive, unlit, glass
  cube and a POM test plane.
- **Volumetric (north-east)**: fog box + pillars.
- **Particle (north-west)**: emitter on a pedestal.
- **Physics (south-west)**: dynamic crates and a ramp.

SSRT debug views: number keys `0-9` select a view, `TAB` toggles the two pages,
`[`/`]` cycle the active Hi-Z mip, and `N` toggles the static / random sampling
noise mode.

## Level B

- Blue flat ground
- Purple platform
- Orange wall
- Yellow marker
- `start` spawn

## Manual scenarios

Record every scenario using the template at the end of this document.

### 1. Startup / Level activation
Observe the window, Level A, player, green ground and colored geometry.
Expected: no first-frame crash or missing player/camera.

### 2. Keyboard / Mouse
Move, stop, reverse, jump and orbit. Verify scheme title shows
`KeyboardMouse`.

### 3. Gamepad switch
With hardware, press/move the gamepad. Verify one switch to `Gamepad`,
then move, orbit and jump. Restore it by meaningful keyboard/mouse input.

### 4. Input noise / locking
Observe drift and tiny mouse movement. Press K for KeyboardMouse lock,
G for Gamepad lock and F8 for AUTO.

### 5. Basic locomotion
Test forward, stop, reverse, strafe and diagonals. Record sliding,
jitter, overspeed or input latency.

### 6. Jump / landing
Test standing/moving jumps, midair repeat attempts, landing and edge falls.

### 7. Slopes
Walk the shallow and medium ramps. Observe grounding, flicker and stability.

### 8. Collision
Test wall, corner, narrow passage and platform edges.

### 9. Camera follow
Move without camera input. Verify tracking, smoothing and stability.

### 10. Camera orbit
Orbit yaw/pitch with mouse/gamepad. Verify pitch limits and no flip.

### 11. Camera obstruction
Pass the camera/pillar alignment. Camera collision is intentionally absent;
only verify that position remains mathematically stable and recovers.

### 12. Checkpoint / respawn
Move to Level A checkpoint, press C and R. Verify one player at the correct
spawn and valid camera target.

### 13. Level reload
Press F5 repeatedly. Verify Level A is cleaned and recreated with one player
and no duplicate Physics bodies.

### 14. Level transition
Press F6 repeatedly to move A -> B -> A. Verify visual distinction,
cleanup and `start` spawn.

### 15. Async preparation under activity
Press F7 while moving and orbiting. The terminal should report completion;
movement should continue without blocking.

### 16. Shutdown
Quit with Escape or the window close control after transitions and async work.
Verify no visible crash or process hang.

### 17. Frame-rate variation
Test frame behavior if the runtime environment permits a bounded variation.
Character/camera stability is the owner of this observation.

### 18. Controlled failure
Test gamepad disconnect and a destroyed/missing camera target if reproducible.
Record safe recovery or a clean error.

## Result template

```text
Scenario:
Pass / Fail / Partial / Not Tested:
Observation:
Expected behavior:
Suspected owner:
Severity:
Notes:
```

Issue classes: CORRECTNESS, INTEGRATION, FEEL / TUNING, EXPECTED LIMITATION,
FUTURE CAPABILITY, HARDWARE NOT AVAILABLE.
