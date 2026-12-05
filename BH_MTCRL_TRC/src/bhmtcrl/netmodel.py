"""Static network model: edge graph, movements, signal phases and path primitives.

Everything here is simulation-independent (derived from the SUMO ``.net.xml``),
so it can be shared by the environment, the baselines and the offline analysis.
"""
from __future__ import annotations

import heapq
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

SUMO_HOME = os.environ.get("SUMO_HOME", r"D:\SUMO\sumo-1.23.1")
if os.path.join(SUMO_HOME, "tools") not in sys.path:
    sys.path.insert(0, os.path.join(SUMO_HOME, "tools"))

import sumolib  # noqa: E402


@dataclass
class TLSInfo:
    tls_id: str
    link_index: Dict[int, Tuple[str, str]]          # linkIndex -> (from_edge, to_edge)
    phases: List[str]                                # green phase state strings
    phase_movements: List[List[Tuple[str, str]]]     # movement list per green phase
    incoming: List[str]
    outgoing: List[str]
    cycle: float
    yellow: float = 3.0
    yellow_states: List[str] = field(default_factory=list)
    phase_durations: List[float] = field(default_factory=list)


@dataclass
class NetModel:
    net_file: str
    net: object
    edges: List[str] = field(default_factory=list)
    edge_idx: Dict[str, int] = field(default_factory=dict)
    length: Dict[str, float] = field(default_factory=dict)
    speed: Dict[str, float] = field(default_factory=dict)
    lanes: Dict[str, int] = field(default_factory=dict)
    from_node: Dict[str, str] = field(default_factory=dict)
    to_node: Dict[str, str] = field(default_factory=dict)
    succ: Dict[str, List[str]] = field(default_factory=dict)
    pred: Dict[str, List[str]] = field(default_factory=dict)
    tls_ids: List[str] = field(default_factory=list)
    tls: Dict[str, TLSInfo] = field(default_factory=dict)
    edge_tls: Dict[str, List[str]] = field(default_factory=dict)   # incoming edge -> tls ids

    # ------------------------------------------------------------------ build
    @classmethod
    def load(cls, net_file: str) -> "NetModel":
        net = sumolib.net.readNet(net_file, withInternal=False, withPrograms=True)
        m = cls(net_file=net_file, net=net)
        for e in net.getEdges():
            eid = e.getID()
            if eid.startswith(":"):
                continue
            m.edges.append(eid)
            m.length[eid] = float(e.getLength())
            m.speed[eid] = float(e.getSpeed())
            m.lanes[eid] = len(e.getLanes())
            m.from_node[eid] = e.getFromNode().getID()
            m.to_node[eid] = e.getToNode().getID()
        m.edge_idx = {e: i for i, e in enumerate(m.edges)}
        m._build_adjacency()
        m._build_tls()
        return m

    def _build_adjacency(self) -> None:
        for e in self.edges:
            self.succ[e] = []
            self.pred[e] = []
        for e in self.edges:
            edge = self.net.getEdge(e)
            for to_edge, conns in edge.getOutgoing().items():
                nxt = to_edge.getID()
                if nxt.startswith(":") or nxt not in self.edge_idx:
                    continue
                if nxt == e:
                    continue
                if nxt not in self.succ[e]:
                    self.succ[e].append(nxt)
                    self.pred[nxt].append(e)

    def _build_tls(self) -> None:
        for tls_obj in self.net.getTrafficLights():
            tid = tls_obj.getID()
            node = self.net.getNode(tid)
            conns = [c for c in node.getConnections() if c.getTLSID() == tid]
            link_index: Dict[int, Tuple[str, str]] = {}
            for c in conns:
                idx = c.getTLLinkIndex()
                fr = c.getFrom().getID()
                to = c.getTo().getID()
                if fr.startswith(":") or to.startswith(":"):
                    continue
                link_index[idx] = (fr, to)
            progs = tls_obj.getPrograms()
            phases: List[str] = []
            cycle = 0.0
            yellow = 3.0
            yellow_states: List[str] = []
            durations: List[float] = []
            if progs:
                prog = progs[sorted(progs.keys())[0]]
                cycle = float(sum(p.duration for p in prog.getPhases()))
                raw = [(p.state, float(p.duration)) for p in prog.getPhases()]
                last_green = None
                for st, dur in raw:
                    if "y" in st or "Y" in st:
                        yellow = dur
                        if last_green is not None:
                            while len(yellow_states) <= last_green:
                                yellow_states.append(st)
                            yellow_states[last_green] = st
                        continue
                    if st not in phases:
                        phases.append(st)
                        durations.append(dur)
                    last_green = len(phases) - 1
            while len(yellow_states) < len(phases):
                yellow_states.append(phases[len(yellow_states)].replace("G", "y").replace("g", "y"))
            phase_mov: List[List[Tuple[str, str]]] = []
            for st in phases:
                movs = [mv for idx, mv in link_index.items()
                        if idx < len(st) and st[idx] in ("G", "g")]
                phase_mov.append(movs)
            incoming = sorted({mv[0] for mv in link_index.values()})
            outgoing = sorted({mv[1] for mv in link_index.values()})
            self.tls[tid] = TLSInfo(tid, link_index, phases, phase_mov, incoming, outgoing,
                                    cycle, yellow, yellow_states, durations)
            for e in incoming:
                self.edge_tls.setdefault(e, []).append(tid)
        self.tls_ids = sorted(self.tls.keys())

    # ------------------------------------------------------------- properties
    def reverse(self, edge: str) -> Optional[str]:
        """Return the opposite-direction edge between the same node pair, if any."""
        for e in self.succ.get(edge, []):
            if self.from_node[e] == self.to_node[edge] and self.to_node[e] == self.from_node[edge]:
                return e
        for e in self.edges:
            if self.from_node[e] == self.to_node[edge] and self.to_node[e] == self.from_node[edge]:
                return e
        return None

    def free_flow_time(self, edge: str) -> float:
        return self.length[edge] / max(self.speed[edge], 1e-3)

    def is_boundary_edge(self, edge: str) -> bool:
        return len(self.pred.get(edge, [])) == 0 or len(self.succ.get(edge, [])) == 0

    # --------------------------------------------------------------- shortest
    def shortest_path(self, origin: str, dest: str, weight: Dict[str, float],
                      blocked_nodes: Optional[Iterable[str]] = None,
                      blocked_edges: Optional[Iterable[str]] = None) -> Optional[List[str]]:
        if origin not in self.edge_idx or dest not in self.edge_idx:
            return None
        blocked_nodes = set(blocked_nodes or ())
        blocked_edges = set(blocked_edges or ())
        dist: Dict[str, float] = {origin: 0.0}
        prev: Dict[str, str] = {}
        pq: List[Tuple[float, str]] = [(0.0, origin)]
        visited = set()
        while pq:
            d, u = heapq.heappop(pq)
            if u in visited:
                continue
            visited.add(u)
            if u == dest:
                break
            for v in self.succ.get(u, []):
                if v in blocked_edges:
                    continue
                if self.to_node[v] in blocked_nodes and v != dest:
                    continue
                nd = d + weight.get(v, 1.0)
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))
        if dest not in dist:
            return None
        path = [dest]
        while path[-1] != origin:
            path.append(prev[path[-1]])
        return list(reversed(path))

    def k_shortest_paths(self, origin: str, dest: str, weight: Dict[str, float], k: int = 4,
                         max_detour: float = 1.8) -> List[List[str]]:
        """Yen's algorithm on the edge graph (loopless paths)."""
        first = self.shortest_path(origin, dest, weight)
        if first is None:
            return []
        base_cost = sum(weight.get(e, 1.0) for e in first)
        A: List[List[str]] = [first]
        B: List[Tuple[float, List[str]]] = []
        seen = {tuple(first)}
        for _ in range(k - 1):
            prev_path = A[-1]
            for i in range(len(prev_path) - 1):
                spur = prev_path[i]
                root = prev_path[: i + 1]
                removed_edges = set()
                for p in A:
                    if len(p) > i and p[: i + 1] == root:
                        removed_edges.add(p[i + 1])
                spur_path = self.shortest_path(spur, dest, weight, blocked_edges=removed_edges)
                if spur_path is None:
                    continue
                total = root[:-1] + spur_path
                if len(set(total)) != len(total):
                    continue
                key = tuple(total)
                if key in seen:
                    continue
                cost = sum(weight.get(e, 1.0) for e in total)
                if cost > base_cost * max_detour:
                    continue
                heapq.heappush(B, (cost, total))
                seen.add(key)
            if not B:
                break
            _, nxt = heapq.heappop(B)
            A.append(nxt)
        return A

    # -------------------------------------------------------------- movements
    def phase_green_movements(self, tls_id: str, phase: int) -> List[Tuple[str, str]]:
        return self.tls[tls_id].phase_movements[phase]

    def edge_downstream_capacity(self, edge: str, lane_flow: float = 0.5) -> float:
        """Rough storage capacity (vehicles) of an edge."""
        return self.length[edge] * self.lanes[edge] / max(lane_flow * 7.0, 1.0)

    def describe(self) -> Dict[str, object]:
        return {
            "net_file": self.net_file,
            "n_edges": len(self.edges),
            "n_nodes": len(self.net.getNodes()),
            "n_tls": len(self.tls_ids),
            "n_lanes": int(sum(self.lanes.values())),
            "cycle_times": {t: self.tls[t].cycle for t in self.tls_ids},
            "n_green_phases": {t: len(self.tls[t].phases) for t in self.tls_ids},
            "edge_length_m": {"min": min(self.length.values()), "max": max(self.length.values())},
        }
