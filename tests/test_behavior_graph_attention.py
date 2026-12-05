import unittest

import torch

from agent.behavior_modules import DenseBehaviorGraphAttention
from utils.behavior_graph import adjacency_from_edges


class BehaviorGraphAttentionTest(unittest.TestCase):
    def test_dense_attention_runs_without_torch_scatter(self):
        layer = DenseBehaviorGraphAttention(hidden_dim=12)
        nodes = torch.randn(3, 12)
        adjacency = torch.eye(3)
        adjacency[0, 1] = 1
        adjacency[1, 2] = 1

        out = layer(nodes, adjacency)

        self.assertEqual(out.shape, (3, 12))
        self.assertGreaterEqual(layer.last_attention_entropy, 0.0)

    def test_adjacency_self_loops(self):
        edges = __import__("pandas").DataFrame(
            [{"source_index": 0, "target_index": 1}, {"source_index": 1, "target_index": 0}]
        )
        adjacency = adjacency_from_edges(edges, num_nodes=2)

        self.assertEqual(adjacency[0, 0], 1.0)
        self.assertEqual(adjacency[1, 1], 1.0)


if __name__ == "__main__":
    unittest.main()

