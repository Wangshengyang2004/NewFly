# Attribution

Flight equations, control laws, and navigation reward and observation equations
are adapted from [VisFly](https://github.com/SJTU-ViSYS-team/VisFly), released
under the MIT license. The original copyright notice is retained in adapted
files and in [the license](../../newton/licenses/VisFly-LICENSE.txt).

Please cite Fanxing Li, Fangyu Sun, Tianbao Zhang, and Danping Zou,
[*VisFly: An Efficient and Versatile Simulator for Training Vision-based
Flight*](https://arxiv.org/abs/2407.14783), 2024.

The mixed navigation scene recipe is adapted from the same project. Native
procedural USD layouts use independent random seeds. The experiment package
has no dependency on the source project, its Python environment, scene format,
or policy checkpoint format.

The native SHAC trainer adapts the source project's short-horizon rollout
recipe and uses the state-value formulation of Jie Xu, Viktor Makoviychuk,
Yashraj Narang, Fabio Ramos, and Wojciech Matusik,
[*Accelerated Policy Learning with Parallel Differentiable Simulation*](https://arxiv.org/abs/2204.07137),
ICLR 2022. Target values retain input gradients and TD(lambda) targets stop at
episode resets. The implementation is independent of the reference simulator,
training libraries and checkpoint formats.

The separate Q-critic training path adapts the cited flight project's
BPTT-derived recipe: online actor/critic features are shared, target actions
are sampled, and terminal Q contributions stop gradients. Critic optimization
also trains the shared actor features. This differs from the state-value path.

The optional drone display meshes are adapted from the source project's
DJI Mavic dataset models and converted offline to native USD. Their source
notices and license discrepancy are documented separately in the
[asset attribution](../../newton/examples/assets/quadrotor/mini_quadrotor/README.md).
The MIT code attribution above does not license these meshes.

The `shac_q` trainer adapts the deterministic BPTT-derived twin-Q recipe from
the cited project's navigation training entry point, including its stopped
end-value term, sign-dependent Q reduction and finite-window TD(lambda) return
recursion. It is separate from the earlier `shac` state-value implementation.

The `abpt` objective and visited-state initialization are adapted from Fanxing
Li et al., [*VisFly-Lab: Unified Differentiable Framework for First-Order
Reinforcement Learning of Quadrotor Control*](https://arxiv.org/abs/2603.21123),
2026, equations 13-18 and Algorithm 1. This native adaptation retains the
navigation twin-Q architecture and shared online features, uses minimum Q,
and stores a bounded FIFO history partitioned by native scene assignment.
The online Q weights are fixed during the actor objective; the target Q is
used only for detached critic targets. Stochastic tanh actions, both return
terms, and full-state initialization are enabled in the complete variant.

The `sapo` algorithm is adapted from Eliot Xing, Vernon Luk, and Jean Oh,
[*Stabilizing Reinforcement Learning in Differentiable Multiphysics
Simulation*](https://arxiv.org/abs/2412.12089), ICLR 2025, Section 4 and
Appendix B.2. It implements normalized entropy, automatic temperature tuning
with target entropy -dim(A)/2, a double soft-value critic without target
networks, mean actor bootstraps, and minimum TD(lambda) targets. This
adaptation keeps the native flight actor/CNN and uses SiLU/LayerNorm value
heads, AdamW with zero weight decay, and the existing gradient clip 0.5;
it is not a reproduction of the paper's complete architecture or tuning.
