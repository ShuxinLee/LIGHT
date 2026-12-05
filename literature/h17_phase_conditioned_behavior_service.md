# H17 Literature and Design Note

## Purpose

This note records the external design motivation for H17 before implementation.
It is not evidence that H17 will improve control performance.

## Source-grounded observations

1. SUMO vehicle types expose driver/vehicle parameters including acceleration,
   deceleration, desired headway (`tau`), imperfection (`sigma`), speed factor,
   and minimum gap. The official documentation also makes clear that a vehicle
   can retain its fixed route while its type determines car-following behavior.
   Source: https://sumo.dlr.de/docs/Definition_of_Vehicles%2C_Vehicle_Types%2C_and_Routes.html

2. SUMO's read-only TraCI vehicle-type retrieval interface exposes these type
   properties without requiring route mutation. H17 nevertheless uses only the
   frozen type label and current lane membership so that it does not introduce
   a post hoc physical weighting formula.
   Source: https://sumo.dlr.de/docs/TraCI/VehicleType_Value_Retrieval.html

3. Recent phase-state traffic-signal work argues that action-aligned lane and
   phase representations can be more useful than unstructured intersection
   features. This motivates testing action alignment, not importing a different
   reward or controller.
   Source: https://arxiv.org/abs/2503.20205

4. Earlier pressure-state work likewise emphasizes movement/phase structure,
   while diagnostic work cautions that more complex RL-TSC state does not
   automatically improve performance. These observations support a minimal,
   zero-initialized test with strict falsification rather than another broad
   state expansion.
   Sources: https://arxiv.org/abs/2112.10107 and
   https://arxiv.org/abs/1905.04716

## Design implication

H9 tested synchronized behavior support but represented it globally. H10 tested
phase structure without behavior. H17 combines only the unresolved structural
interaction: current type-specific counts are grouped by the incoming lanes
served by each phase, then passed through a shared zero-initialized residual.
The baseline, reward, action space, OD, departures, route edges, and demand stay
frozen.

## Scope boundary

The controlled type labels are an oracle upper bound and the profiles are not
real-driver calibration. Any positive result would require later validation with
external causal behavior estimates before a deployable DBH-DRL claim.

