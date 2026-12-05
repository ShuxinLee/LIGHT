# H29C Read-Only Attribution Semantics Audit

Registered after H29B recovery1 completed but failed its unchanged95% exact
attribution gate. Does not authorize simulation, optimization or gate relaxation.
Use only seed1810 engineering records and the same static net topology.
No retired or formal seeds, performance selection, future route reading or fit.

Question: do observed next-TLS pair disagreements point to a legal movement from
the SAME incoming edge and nearest currently approached intersection, or an
unrelated future movement? The former supports revisiting a physical-lane-equality
engineering assumption, not relabeling uncertain vehicles as exact retrospectively.
H29B outcome remains failed even if this audit answers the question.

Independently parse lane-to-edge topology from the unchanged SUMO net XML and
native controlled pairs from the saved runtime map. For every disagreement
vehicle-snapshot (deduplicate fractional copies), retain whether the reported
pair is in the same node's native controllable union, whether incoming edges
match, and whether outgoing edge belongs to that node. Count all failures and
list examples. Verify per-vehicle feature mass still sums to one.

Audit PASS requires all disagreements have one same-edge native controlled pair,
no cross-edge movement, full input availability and duplicate-copy consistency.
This answers a source/engineering compatibility question only. It does NOT prove
the future executed turning movement, field availability or control benefit.
PASS can justify a separately versioned intended-next-movement representation,
with current physical kinematics retained and identical inputs in both arms;
fresh paired engineering seed1811 must then be registered and pass original gates.
No coefficient, architecture, optimizer, reward, action, net/route/vType or gate
changes. If this audit fails, stop integration and report missing attribution;
do not infer whole routes or blind-sweep another representation.
