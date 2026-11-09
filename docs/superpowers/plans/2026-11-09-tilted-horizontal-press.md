# Tilted Tool, Horizontal Contact Path

User correction: permit tilted tool orientation; constrain the contact point to horizontal translation. Continue implementation in the existing checkout and branch; no physical motion or deployment.

- [x] Add failing tests for a high target requiring a tilt, horizontal tip paths on tilted walls, malformed Cartesian endpoints, MoveL fixed-orientation motion and measured-joint holding on guard failure.
- [x] Search fixed tool tilts, use the wall normal's horizontal projection for the contact line, and collision-check every accepted candidate in both directions. Record tilt and fixed Cartesian endpoints in the existing switch plan.
- [x] Extend the shared contract to enforce a horizontal bounded path and constant tool orientation; reject old/inconsistent endpoints. Use native MoveL for press/retract, preserve MoveJ approach/return and current calibration/feedback gates.
- [x] Update confirmation/viewer labels and operating instructions. Verify targeted regressions and full offline suite, then request a focused safety review and commit the correction.

Keep the orientation-independent height bound separate from the now-removed horizontal-tool constraint. A software plan cannot prove the 1.4 m installation reachable.

Execution record:

- PC search now accepts tilted tool frames while all ideal contact samples share exactly one base-frame Z. Both contact endpoints carry identical RPY. Candidate failures retain collision and IK rejection reasons; a later successful candidate clears the failed-stage timing flag.
- Contact phases use SDK-native MoveL; immutable tool orientation makes the offset contact point translate along the same horizontal line as the flange. Approach and return remain MoveJ.
- Board checks calibrated endpoint correspondence, expected tool axis, horizontal deviation, feedback age and the sampled IK branch. A failed MoveL switches to J mode and holds fresh measured joints or the last valid joints when the current stream has stalled.
- Synthetic high-target regression uses a declared offset contact pad and succeeds at 30 degrees. It is a software fixture, not calibration evidence for the current hardware.
- Independent reviewer found no important findings; seven focused regressions passed. Full offline suite is verified separately in the final execution log. No hardware/network/deployment was used.

Final verification: 171 offline tests passed in 39.195 s. JavaScript and shell syntax, Python compilation and git diff whitespace checks passed. Physical MoveL/contact remains unverified; calibrated=false preserved.
