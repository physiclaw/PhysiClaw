---
name: pcb-design
description: Design, revise or review a PCB from schematic through fabrication, assembly and first-board testing.
---

# PCB design

For new boards, follow steps 1–9. For revisions, save the original design
and exports, then repeat checks from the first affected step.

| Task | Start here |
| --- | --- |
| New board | [Set limits](#circuit-design), then [set up `pcb/PCW-MC-XX/` for the shared build](README.md#adding-a-controller). |
| Replace a part | [Verify the replacement](#2-select-parts-and-draw-the-schematic) and [update the catalog](README.md#changing-parts). |
| Swap GPIOs | [Check candidate pins](#3-verify-pins-startup-and-footprints) before changing the pin map. |
| Improve layout | [Iterate through steps 4–6](#layout-and-routing), then [review designators](#7-finalize-designators-silkscreen-and-probe-access). |
| Change shared tools | [Save baseline exports](README.md#changing-shared-tools) before editing. |
| Manufacturing review | [Check labels, probe access and exports](#manufacturing-and-bring-up). |

**Review only** — Leave files unchanged and skip uploads. Run
[`--check`](README.md#shared-build) on the design and use
[step 8](#8-verify-manufacturing-files) to verify existing exports.

Follow the schematic, naming and silkscreen conventions of [existing boards](README.md).
Before reusing a design, compare part numbers, pad nets, loads and stackup.

## Circuit design

### 1. Set electrical and mechanical limits

- Record supply, load, interface and environmental limits with sources and tests.
- Mark mounting holes, connector faces, cable bends, height limits and keepouts.
- Check that the shared build supports the outline and layer count.
  Set fabrication rules for the stackup, copper weights, drills and clearances.

| Four-layer board | Routing rule |
| --- | --- |
| L1 · Signals | Route critical signals directly over L2. |
| L2 · Ground | Keep GND continuous without splits or routed traces. |
| L3 · Power | Use broad regions with smooth boundaries. Preserve GND beneath L4 signals. |
| L4 · Signals | Keep runs short over L3 ground. |

### 2. Select parts and draw the schematic

- Compare part count, pin restrictions, startup and firmware impact.
  Verify the variant, package and supplier code of each part and substitute.
- For **every IC**, read the manufacturer’s datasheet, errata and layout
  guidance. Check operating limits, pin connections, decoupling, external
  component values and thermal requirements. Cite the revision and section
  for any deviation.
- Check the power tree for inrush, peak loads, losses and capacitance under DC bias.
- Group circuits by function. Draw bypass, bias and protection parts at their pins.

### 3. Verify pins, startup and footprints

Read the **MCU datasheet** and the module datasheet where applicable.
Check pin tables and footnotes for the exact memory variant.

| Check | What to verify per pin |
| --- | --- |
| GPIO assignment | Map each GPIO number to its physical pad, net, direction, voltage domain and firmware function. Check peripheral routing, memory and debug reservations, and unused pins. |
| Startup | Trace states at reset, after reset, during ROM boot and in firmware. Check power-up glitches and strapping pin setup and hold times. |
| Pull-ups and pull-downs | Record internal pulls at each stage. Include each external resistor’s value and rail, even on connected devices. |
| Resistor sizing | Compare worst-case voltage at sampling time with input thresholds. Include leakage, tolerances, RC delay and drive current. |

- Verify safe load states during reset, brownout and firmware stalls.
  Check each supply alone and each startup order for backfeeding and
  premature USB attachment.
- Before removing boot controls or pulls, verify programming and recovery
  with blank or faulty firmware.
- Run the electrical rules check (ERC) and update the PCB from the schematic.
  Match symbol pins, library pads and placed footprints to package drawings.
  Check pin 1, drills, slots, pegs, exposed pads and paste windows.

## Layout and routing

**Run steps 4–6 at least twice.** Prioritize electrical performance and
mechanical fit over symmetry, trace length and via count.

### 4. Place components and refine pin assignments

- Place fixed hardware first. Reserve space for bypass capacitors, return
  vias, tools and probes. Check enclosure and plug clearance in 3D.
- Try 90° and 180° rotations. To reverse a buck layout, rearrange the input
  loop, switch path, inductor and output capacitors around the IC.
- Try assigning flexible GPIOs in destination pad order. Update the schematic,
  notes, board README, affected firmware and pin-map tests after each swap.
  Repeat [step 3](#3-verify-pins-startup-and-footprints) before rerouting.

### 5. Route one functional block at a time

Route constrained nets first. Use straight runs and 45° bends. Hide pours
to spot detours, then adjust placement or pin order. Place test pads on
runs or junctions where loading permits, with local ground access.

| Path | Routing rule |
| --- | --- |
| Input and switching | Clamp at the protected node. Trace surge returns, minimize pulsed current loops and isolate feedback from switching nodes. |
| Crowded pins | Run straight before turning. Move the less constrained net to another layer only for the crossing. |
| Controlled impedance | Set target and tolerance. Derive width and gap from the fabricator’s stackup. Check breakouts, transitions, nearby pours and pair skew. |
| USB 2.0 D+/D− | Target [90 Ω differential](README.md#usb-impedance). Keep the pair together over continuous ground. Flank unavoidable layer changes with two GND vias. |
| Analog and sense | Avoid switching currents. Take Kelvin connections at the specified terminals. |
| RF | Check feed, ground and antenna keepouts across layers and inside the enclosure. |
| Loads and connectors | Trace turn-on and discharge paths. Verify mating pin order, route back toward the driver and arrange vias in pad order. |

### 6. Verify power, returns and clearances

Refill pours, run the design rule check (DRC) and inspect the copper.

- **Power** — Check voltage drop and heating at peak combined load.
  Widen bottlenecks at pad exits, thermal spokes and via groups.
- **Returns** — Overlay signals, reference planes and drills. Look for
  detours around splits and rows of holes. If a rail blocks a return,
  try a wide outer-layer power pour between bulk capacitors.
- **Signal vias** — Check every layer change. Between GND planes, place
  or reuse a nearby GND stitching via with short paths on both planes.
  For different reference nets, verify the return path or reroute.
- **Clearances** — Check via lands and drill edges separately against
  other nets on every layer. Include holes, slots and board edges.

### Review and repeat

- **First pass** — Save the checked schematic, PCB and firmware pin map.
- **Second pass** — Return to [step 4](#4-place-components-and-refine-pin-assignments).
  Try an alternative for each bottleneck, even if DRC passes.
- **Each trial** — Repeat step 6, including after pour or ground via changes.
  Compare loop area, returns and fit on routing maps, filled layers and
  3D views at the same scale.
- **Decision** — Revert changes that cause violations or move congestion
  elsewhere. After each improvement, review the whole board again.

Proceed to step 7 when the board meets its limits and a full pass finds
no further improvement. Report unresolved constraints and alternatives tried.

## Manufacturing and bring-up

### 7. Finalize designators, silkscreen and probe access

- After placing or moving parts, renumber once the layout settles.
  For each prefix, number by functional group, left to right and top to
  bottom on the component side. Renumber released boards only on request.
- Use an old-to-new map to update the schematic, PCB, labels, board README,
  build rules and tests. Verify that each symbol retains its footprint and pad nets.
- Mark pin 1 and polarity. Label controls, probes and connectors by function.
  Verify connector labels from the mating side.
- Inspect text at actual size for consistent height, stroke and orientation.
  Keep ink clear of mask openings and fitted parts.
- Verify clearance for both probe tips in 3D. Repeat steps 5–7 if a test pad moves.

### 8. Verify manufacturing files

- After design edits, [run design tests and rebuild affected boards](README.md#shared-build).
- Compare source and [export](README.md#outputs) checksums with
  `output/review/manifest.json`. Report missing, stale or unverified files.
- Run the [manufacturing tests](README.md#manufacturing-tests) once all
  boards have current exports from the same tool version.

| Files | What to verify |
| --- | --- |
| Copper and drills | Check outline, slots, annular rings, via fill and connectivity. Repeat the [return checks](#6-verify-power-returns-and-clearances) on exported layers. |
| Impedance | Use exported geometry and the final stackup to check each distinct cross-section against its [routing target](#5-route-one-functional-block-at-a-time). |
| Mask, paste and silkscreen | Overlay pads to check mask webs, paste apertures and ink clearance. |
| Schematic, PCB, routing views and probe map | Match designators and pad nets, including equal-value parts. |
| Bill of materials (BOM) and assembly drawing | Match fitted parts, final designators and quantities. Count BOM lines per board. |
| Placement file (CPL) | Match designators, sides and placement counts. Verify rotation from the [ordered pad pair](README.md#changing-parts) and center from the rotated offset. |

#### JLC SMT trial order

Run a trial only when authorized to upload. **Stop at the placement preview.**
Do not submit, pay or approve production.

1. Apply the [order settings](README.md#order-at-jlcpcb). Confirm board,
   revision, quantity, assembly side and panel clearances.
2. Match every BOM line by LCSC code, manufacturer part number, package,
   quantity per board and designators. Flag omissions, duplicates and substitutions.
3. Inspect every placement, including repeated parts. Check centers against
   pads and drills. Verify rotation by pin 1, polarity and connector openings.
   Catalog and preview may use different 0° orientations.
4. For apparent USB offsets, match terminals, pegs and shell tabs to pads,
   holes and slots. Never adjust the CPL from the housing outline alone.
5. Report expected and verified counts. List mismatches and unverified
   placements by designator. After source corrections, rebuild and recheck.

### 9. Hand off and test the first board

Share the routing map with designators and a 3D assembly view. Report failed,
skipped and pending checks. Distinguish estimates from measurements.

When hardware is available, inspect assembly and check for shorts before
power-up. Verify rails, startup, recovery and protection before enabling
loads. Test supply sequences and load extremes against the limits in step 1.
