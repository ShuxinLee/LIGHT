# Exhaustive collector engineering verification

Before pilot seeds831-833/841-843, use engineering seed834, not a fitting seed.
Run all13 branches at ranks0/5/10/15, offsets1/2/3 plus shared baseline;600s each,
decision300s,10s override then frozen feedback. No policy updates or model fits.
Two-worker maximum inherited; branches within this one seed are sequential to
permit prefix verification. Timeout900s/run; no automatic retries.
Compare all four pre-action records against capture; enforce four green actions,
exact1200steps, identical first600steps, timestamps<=300, regenerated features,
only prescribed target/window overrides, unchanged hashes/checkpoints,3s yellow,
zero recorded collision/teleport. Any failed gate blocks pilot collection.
All13 branches remain recorded even if a physical gate fails; engineering process
errors stop this seed, preserve logs, and require bounded recovery registration.
Costs are diagnostics, never selection outcomes. Pilot protocol and amendmentv2
remain unchanged. A passing smoke authorizes the78-run collector, not training.
