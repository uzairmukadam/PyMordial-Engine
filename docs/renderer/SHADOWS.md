# ShadowSystem

W3-1 provides a bounded ShadowSystem with:

- directional allocation
- spot allocation
- point allocation
- cache reuse
- invalidation
- rendered/cached diagnostics

A real depth render target and depth texture attachment are used for directional
shadow depth. Local shadow allocations retain architecture seams for spot/point
atlas and cubemap implementations.

Future virtualized/page-based shadow maps may replace allocation internals
without changing games or materials.
