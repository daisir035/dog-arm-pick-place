# Rocker Switch Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task-by-task. The user explicitly requested implementation in this chat.

**Goal:** Add upper/lower rocker pressing alongside grab/place, with fresh geometry, preview, confirmation and guarded execution.

**Architecture:** Reuse the existing PC planner, board workflow, task queue and viewer. Keep switch-specific geometry and execution separate from tabletop planners. Share only the switch configuration/plan validation between deployment sides.

**Tech Stack:** Existing Python, NumPy/SciPy, PyBullet, SAM3, PiPER SDK and vanilla HTML/JS; no new production dependencies.

**Spec:** `docs/superpowers/specs/2026-11-09-rocker-switch-design.md`

## Global Constraints

- Default calibrated=false; no physical motion in development or tests.
- Select upper/lower, never infer on/off. One press; no automatic retry/home.
- New RGB-D, current pose, closed empty jaws, PRESS confirmation and <=120 s observation age before motion.
- Server imports no PC planner or SciPy; control imports no hardware SDK.

## Review Focus

- Invalid part, mismatched capture/configuration or expired confirmation must not move the arm.
- Tilted/rotated image must retain physical upper/lower; missing depth or multiple components must fail.
- Contact must stay inside the selected half; all return segments must be checked independently.
- Preview must never connect motion SDKs; uncalibrated execution must fail before any motion.
- Cancel/repeated confirmation must preserve existing PLACE behavior and never trigger a second press.

### Task 1: Switch geometry and contract

Files: create `shared/arm_only_switch_contract.py`, `shared/switch_press.json`, `control/arm_only_plan_switch.py`, `tests/test_switch_press.py`; extend PC plan server and board client.

- [x] RED: synthetic vertical rocker yields upper/lower targets separated along base Z; reject invalid/missing depth, unsafe region, wrong plan/config, nonfinite/stale data.
- [x] GREEN: implement geometry and collision-checked small-step IK paths, shared validation, and plan round trip. Run `scripts/control.sh test` with the existing SDK path.

### Task 2: Board workflow and motion guard

Files: create `server/arm_only_switch.py`; extend workflow and `follow_joint_segment` for stricter switch tolerance and feedback checks.

- [x] RED: preview is driver-free; execution refuses uncalibrated settings before capture/motion; cancel sends no arm commands; simulated feedback excursions stop the outstanding target.
- [x] GREEN: implement observation, planning, PRESS confirmation, one guarded press/retract, after image and explicit unverified light status.

### Task 3: Console and viewer

Files: extend console backend, trajectory builder/viewer, HTML/JS/CSS, console and trajectory tests, README/operations.

- [x] RED: selected part reaches command/planner/confirmation; PRESS cannot confirm PLACE; preview does not execute; viewer preserves contact geometry.
- [x] GREEN: add upper/lower selector, plan-only preview, live target overlay, shared confirmation UI and history replay. Verify JS syntax, HTTP/UI behavior and full offline suite.

### Completion

- [x] Review diff, test deployment boundaries, run full suite and diff checks; commit feature on `codex/rocker-switch`.
- [x] Report baseline push separately from feature implementation; do not claim physical or lamp-state validation.

## Execution record

- Baseline: existing changes committed as `711254c` and pushed to `origin/main`, after 146 offline tests passed.
- Implementation stays on `codex/rocker-switch`; reused the clean checkout, without another worktree. User explicitly requested execution, so no additional plan approval round.
- Ruling: use current measured observation pose and return to it; no guessed wall observation angles or automatic home. Preview needs camera/CAN read access but sends no motion commands.
- RED/GREEN coverage includes upper/lower gravity orientation, missing/unknown depth, raised pad rim and opposite-half protrusions, contact footprint size, plan provenance/settings/age, tighter IK tip accuracy, preview/cancel without motion, stale feedback and measured-joint hold.
- Independent review identified full-mask obstacle exclusion and cached flange feedback. Both addressed with regressions: keep raised non-contact material in the collision scene and require <=250 ms joint/flange/gripper timestamps throughout execution.
- Browser checks used only a temporary offline simulator on 18610 and the display-only viewer on 18611: lower preview, upper PRESS confirmation, cross-mode PLACE rejection and PRESS completion. No real SSH, camera or CAN.
- New logic adds no production dependency. Existing test-only SDK dependencies were made available in the local test venv.
- Hardware calibration/contact forces, real SAM3 switch recognition and actual lamp state remain unverified. Default calibrated=false is preserved.

Final verification: 166 offline tests passed in 35.534 s; JavaScript and shell syntax checks and `git diff --check` passed. Independent reviewer verified the four safety regressions and found no remaining important issues in those fixes.
