# Quadrotor identification profiles

These six native `Quadrotor.Config` JSON profiles are adapted from VisFly
(MIT); see [attribution](../../../../licenses/VisFly-LICENSE.txt).
They require no source-project runtime, importer or file access.

Load a profile with `Quadrotor.Config.from_json(path)` or pass it to the drone
experiment CLI with `--drone-config path`. Each adjacent `.identification.json`
preserves provenance and declared parameters that do not participate in the
reference flight equations. Identification records are not runtime config files.

| Profile | Mass (kg) | Max rate (rad/s) | Declared acceleration ceiling |
|---|---:|---:|---:|
| `drone_state.json` | 0.46 | 2 | 3g |
| `drone_state_fast.json` | 0.46 | 3 | 2g |
| `drone_d435i_jetson_orin_nx.json` | 0.671 | 3 | 2g |
| `drone_d435i.json` | 0.46 | 1 | Not specified |
| `drone_d435i_n100.json` | 0.77 | 1 | Not specified |
| `example.json` | 0.46 | 1 | Not specified |

All numeric values are preserved without retuning. Full 3x3 rate P/D matrices
are retained. `max_spd` and `max_pos` become `max_speed` and `max_position`.
The reference `max_acc` is a multiple of gravity, not an SI acceleration: its
max/min action mapping becomes `(max_acc * 9.81 / 2, max_acc * 9.81 / 2)`
for both `action_bodyrate` and `action_thrust`. The thrust action mapping is
per rotor; it must not be silently divided by four during conversion.

For the three profiles lacking `max_acc`, these two action fields are omitted.
They therefore inherit Newton's documented defaults when loaded. Their full
source action normalization cannot be established from these files, and they
must not be described as fully specified source-equivalent flight profiles.
`example.json` also lacks the thrust PID declaration. No missing identification
value is fabricated.

The reference records a 200 rad/s motor minimum but does not clamp rotor speed
to it in its motor-response calculation; desired thrust is clamped at zero.
Accordingly the declared minimum is preserved in identification metadata and
does not introduce a new rotor-speed clamp. Rate integral gains, velocity I,
position P/I and all thrust PID gains are likewise retained as declarations:
the reference flight equations do not apply these terms. Nonzero velocity I
and position I values must not be mistaken for active integrators. Native
position control intentionally uses position D and velocity D, matching those
equations rather than renaming them to more conventional controller gains.

The current navigation recipe is distinct from the unmodified state profile:
it uses the state physical parameters, max rate 3 and total-thrust range 0–2g.
The unmodified state profile has max rate 2 and range 0–3g. Existing checkpoints
and running experiments retain their explicit saved configuration.

These are JSON authoring assets for the existing runtime config interface;
they do not add a USD schema or change the solver's parameter contract.
