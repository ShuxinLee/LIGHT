"""New bounded trace/software fixtures only, never old traffic or simulator use."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from utils.traffic.h32_on_policy_interface import segmented_gae
from utils.traffic.h32_update_recording import (PhaseClock, RecordedNativePPO, TransactionObserver,
    explicit_targets, record_candidate_updates, state_digest, training_budget)
from utils.traffic.pareto_asymmetric_ppo import LocalParetoModel, guarded_transaction

ROOT=Path(__file__).resolve().parents[1]


def transaction_fixture() -> tuple:
    torch.manual_seed(32106); torch.set_num_threads(1)
    model=LocalParetoModel(3,hidden=8)
    actor=torch.optim.Adam(model.actor_parameters(),lr=.0003)
    critic=torch.optim.Adam(model.critic_parameters(),lr=.0003)
    x=torch.tensor([[.2,.4,.6],[.3,.8,.2]])
    def closures(opposed: bool=False) -> tuple:
        def policy() -> tuple:
            logits=model(x)[0]; loss=logits.square().mean()+logits.mean()
            return torch.stack((-loss if opposed else loss,loss,loss)),logits
        def value() -> torch.Tensor: return model(x)[1].square().mean()
        return policy,value
    return model,actor,critic,closures


class RecordingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg=json.loads((ROOT/"experiments/h32-pareto-asymmetric-ppo/settings_genuine_update_probe_v1.json").read_text())

    def test_budget_one_round(self) -> None:
        b=training_budget(self.cfg); self.assertEqual(b["residual_rows"],56); self.assertEqual(b["maximum_batch_ticks"],88800)

    def test_budget_no_new_seed(self) -> None:
        self.cfg["seed"]=32101
        with self.assertRaises(ValueError): training_budget(self.cfg)

    def test_budget_no_short_rollout(self) -> None:
        self.cfg["training_episodes"]=5
        with self.assertRaises(ValueError): training_budget(self.cfg)

    def test_budget_no_parallel_expansion(self) -> None:
        self.cfg["max_parallel"]=3
        with self.assertRaises(ValueError): training_budget(self.cfg)

    def test_budget_no_screen(self) -> None:
        self.cfg["screen_authorized"]=True
        with self.assertRaises(ValueError): training_budget(self.cfg)

    def test_digest_dict_order(self) -> None:
        self.assertEqual(state_digest({"a":torch.ones(2),"b":1}),state_digest({"b":1,"a":torch.ones(2)}))

    def test_digest_tensor_dtype(self) -> None:
        self.assertNotEqual(state_digest(torch.ones(2)),state_digest(torch.ones(2,dtype=torch.float64)))

    def test_digest_tensor_change(self) -> None:
        self.assertNotEqual(state_digest(torch.ones(2)),state_digest(torch.zeros(2)))

    def test_digest_nonempty_optimizer(self) -> None:
        m,a,c,f=transaction_fixture(); old=state_digest(a.state_dict())
        guarded_transaction(m,a,c,*f()); self.assertNotEqual(old,state_digest(a.state_dict()))

    def test_explicit_signed_reset(self) -> None:
        s=np.array([[-1,2,-.3],[-2,3,-.4],[-3,4,-.5]],np.float64)
        v=np.ones_like(s); n=v*2; terminal=[False,False,True]; reset=[False,True,True]
        adv,target=explicit_targets(s,v,n,terminal,reset)
        self.assertTrue(np.allclose(adv[1],s[1]+.99*n[1]-v[1]))
        self.assertTrue(np.allclose(target[2],s[2]))

    def test_explicit_matches_segmented(self) -> None:
        rng=np.random.default_rng(32106); s=rng.normal(size=(18,16,3)); s[:,:,1]=abs(s[:,:,1])
        v=rng.normal(size=s.shape); nxt=rng.normal(size=s.shape); terminal=[False]*18; terminal[8]=True
        reset=[(i+1)%9==0 for i in range(18)]
        expected=explicit_targets(s,v,nxt,terminal,reset)
        got=segmented_gae(torch.tensor(s),torch.tensor(v),torch.tensor(nxt),torch.tensor(terminal),torch.tensor(reset))
        for x,y in zip(expected,got): np.testing.assert_allclose(x,y.numpy(),atol=1e-12,rtol=0)

    def test_recorded_native_actual_targets(self) -> None:
        a=object.__new__(RecordedNativePPO); a.device=torch.device("cpu"); a.gamma=.99; a.gae_lambda=.95
        a.reset_after=[False,True,False]; a.actual_targets=None
        r=torch.tensor([-1.,-2.,-3.]); v=torch.tensor([.1,.2,.3]); n=torch.tensor([.2,.3,.4])
        a._compute_gae(r,torch.zeros(3),v,n)
        _,expected=explicit_targets(r.numpy(),v.numpy(),n.numpy(),[False]*3,a.reset_after)
        np.testing.assert_allclose(a.actual_targets["targets"],expected,atol=1e-6,rtol=0)

    def test_observer_commit_actual_two_steps(self) -> None:
        m,a,c,f=transaction_fixture(); rows=[]; o=TransactionObserver(rows.append)
        r=o.wrap(guarded_transaction)(m,a,c,*f()); self.assertTrue(r["committed"])
        self.assertEqual(rows[0]["attempted_steps"],[1,1]); self.assertEqual(o.critic_backward_calls,1)

    def test_observer_matches_unobserved(self) -> None:
        m,a,c,f=transaction_fixture(); guarded_transaction(m,a,c,*f()); expected=state_digest(m.state_dict())
        m,a,c,f=transaction_fixture(); TransactionObserver(lambda r:None).wrap(guarded_transaction)(m,a,c,*f())
        self.assertEqual(expected,state_digest(m.state_dict()))

    def test_nonempty_opposed_rollback(self) -> None:
        m,a,c,f=transaction_fixture(); rows=[]; o=TransactionObserver(rows.append)
        wrapped=o.wrap(guarded_transaction); wrapped(m,a,c,*f())
        r=wrapped(m,a,c,*f(True)); self.assertFalse(r["committed"])
        row=rows[-1]; self.assertTrue(min(row["before_optimizer_entries"])>0)
        self.assertEqual(row["before_model_sha"],row["after_model_sha"])
        self.assertEqual(row["before_optimizer_sha"],row["after_optimizer_sha"])

    def test_context_restores_frozen_functions(self) -> None:
        from utils.traffic import h32_on_policy_interface as source
        transaction,update=source.guarded_transaction,source.update_rollout
        with record_candidate_updates(lambda r:None,lambda rows:None): self.assertIsNot(source.update_rollout,update)
        self.assertIs(source.guarded_transaction,transaction); self.assertIs(source.update_rollout,update)

    def test_context_restores_on_error(self) -> None:
        from utils.traffic import h32_on_policy_interface as source
        transaction=source.guarded_transaction
        with self.assertRaises(RuntimeError):
            with record_candidate_updates(lambda r:None,lambda rows:None): raise RuntimeError("fixture")
        self.assertIs(source.guarded_transaction,transaction)

    def test_valid_native_yellow(self) -> None:
        clock=PhaseClock(); original={"n":["Gr","rG"]}
        clock.observe({"n":{"state":"Gr","green":0,"target":None,"age":.5}},original)
        for i in range(6): clock.observe({"n":{"state":"yr","green":0,"target":1,"age":.5*(i+1)}},original)
        clock.observe({"n":{"state":"rG","green":1,"target":None,"age":.5}},original)

    def test_short_yellow_rejected(self) -> None:
        clock=PhaseClock(); original={"n":["Gr","rG"]}
        clock.observe({"n":{"state":"yr","green":0,"target":1,"age":.5}},original)
        with self.assertRaises(RuntimeError): clock.observe({"n":{"state":"rG","green":1,"target":None,"age":.5}},original)

    def test_green_jump_rejected(self) -> None:
        clock=PhaseClock(); original={"n":["Gr","rG"]}
        clock.observe({"n":{"state":"Gr","green":0,"target":None,"age":.5}},original)
        with self.assertRaises(RuntimeError): clock.observe({"n":{"state":"rG","green":1,"target":None,"age":.5}},original)

    def test_bad_clock_rejected(self) -> None:
        clock=PhaseClock(); original={"n":["Gr"]}
        clock.observe({"n":{"state":"Gr","green":0,"target":None,"age":.5}},original)
        with self.assertRaises(RuntimeError): clock.observe({"n":{"state":"Gr","green":0,"target":None,"age":2.}},original)


if __name__=="__main__": unittest.main()
