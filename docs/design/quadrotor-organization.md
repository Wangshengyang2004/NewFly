# Quadrotor ownership

Flight mechanics belong in `newton/_src/quadrotor`, exposed through
`newton.quadrotor`, `newton.solvers`, and `newton.controllers`. The core does not
import Torch or the checkout's experiment package at import time.

Research tasks and learning code live in `experiments/quadrotor`. One serialized
configuration resolver owns constructor, CLI, checkpoint and resume semantics.
Environment lifecycle owns masks, terminal data and selective reset. Task modules
own observations, rewards and recurrent task memory. Scene sensing owns USD
geometry, native camera worlds and static mesh queries. Policy and checkpoint
code own only native tensor exports. Trainer code owns optimization and recovery.

Scene generation starts from Newton geometry and authors USD directly. Each row
selects a native camera world and the matching collision mesh. GPU physics sees
independent free bodies. Training, validation and evaluation record their scene
lists and hashes. Rendering a video selects a single scene.

The numerical model keeps explicit motor response, command delay and solver
substeps. Full coupled RK4 and physical contact response remain separate work.
Actor activation recomputation is a training-memory choice, not a physics mode.

See the [experiment guide](../../experiments/quadrotor/README.md) for installation
and run commands, and [attribution](../../experiments/quadrotor/CITATION.md) for
adapted equations and task recipes. Source-project loaders and environment
bridges are outside the active implementation.
