import unittest

import torch

from agent.bcg_ppo import BCGPPOActor, BCGPPOCritic


class BCGGraphForwardIntegrationTest(unittest.TestCase):
    def test_graph_actor_uses_adjacency_for_node_batch(self):
        torch.manual_seed(4)
        actor = BCGPPOActor(input_dim=10, act_dim=4, behavior_dim=4, use_graph=True)
        obs = torch.randn(4, 10)
        eye_adj = torch.eye(4)
        full_adj = torch.ones(4, 4)

        logits_eye = actor(obs, adjacency=eye_adj)
        logits_full = actor(obs, adjacency=full_adj)

        self.assertEqual(logits_eye.shape, (4, 4))
        self.assertEqual(logits_full.shape, (4, 4))
        self.assertFalse(torch.allclose(logits_eye, logits_full))
        self.assertIsNotNone(actor.backbone.graph_attention.last_attention)
        self.assertEqual(actor.backbone.graph_attention.last_attention.shape, (4, 4))

    def test_graph_critic_supports_training_batch_forward(self):
        torch.manual_seed(5)
        critic = BCGPPOCritic(input_dim=10, behavior_dim=4, use_graph=True)
        obs = torch.randn(3, 4, 10)
        adjacency = torch.ones(4, 4)

        values = critic(obs, adjacency=adjacency)

        self.assertEqual(values.shape, (3, 4, 1))
        attention = critic.backbone.graph_attention.last_attention
        self.assertIsNotNone(attention)
        self.assertEqual(attention.shape, (3, 4, 4))
        self.assertGreater(critic.last_diagnostics["attention_entropy"], 0.0)


if __name__ == "__main__":
    unittest.main()
