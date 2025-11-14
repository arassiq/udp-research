# -*- coding: utf-8 -*-
"""
Direction 4: Neuro-Symbolic Hybrid for Dynamic Rule Evolution

Combines neural networks with symbolic reasoning for interpretable, evolving design rules.
Rules are not static but adapt based on context and feedback.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass
from enum import Enum


class LogicOperator(Enum):
    """Logical operators for rule composition"""
    AND = "AND"
    OR = "OR"
    NOT = "NOT"
    IMPLIES = "IMPLIES"
    XOR = "XOR"


@dataclass
class SymbolicRule:
    """
    Represents a symbolic design rule.
    
    Example: IF distance(lane1, lane2) < threshold AND flow(lane1) == continuous
             THEN adjacency_valid = True
    """
    name: str
    conditions: List[Tuple[str, str, float]]  # (predicate, operator, value)
    conclusion: Tuple[str, bool]
    confidence: float = 1.0
    context: Optional[str] = None
    
    def __str__(self):
        cond_str = " AND ".join([f"{p} {op} {v}" for p, op, v in self.conditions])
        return f"IF {cond_str} THEN {self.conclusion[0]} = {self.conclusion[1]} (conf: {self.confidence:.2f})"


class DifferentiableLogicEngine(nn.Module):
    """
    Makes symbolic logic differentiable for end-to-end training.
    
    Uses fuzzy logic where predicates have continuous truth values [0, 1].
    """
    def __init__(self):
        super().__init__()
        
        # Learnable logic parameters
        self.and_sharpness = nn.Parameter(torch.tensor(10.0))  # How sharp is AND?
        self.or_sharpness = nn.Parameter(torch.tensor(10.0))
        
    def fuzzy_and(self, a, b):
        """
        Differentiable AND operator.
        Uses product t-norm with learnable sharpness.
        
        Args:
            a, b: [B, ...] truth values in [0, 1]
            
        Returns:
            result: [B, ...] AND result
        """
        # Product: a * b
        # Lukasiewicz: max(0, a + b - 1)
        # Gödel: min(a, b)
        # Use soft min for differentiability
        return self._soft_min(a, b, self.and_sharpness)
    
    def fuzzy_or(self, a, b):
        """Differentiable OR operator"""
        return self._soft_max(a, b, self.or_sharpness)
    
    def fuzzy_not(self, a):
        """Differentiable NOT operator"""
        return 1.0 - a
    
    def fuzzy_implies(self, a, b):
        """
        Differentiable IMPLIES operator.
        a -> b = NOT(a) OR b
        """
        return self.fuzzy_or(self.fuzzy_not(a), b)
    
    def _soft_min(self, a, b, sharpness):
        """Differentiable minimum using LogSumExp"""
        stacked = torch.stack([a, b], dim=-1)
        return -torch.logsumexp(-sharpness * stacked, dim=-1) / sharpness
    
    def _soft_max(self, a, b, sharpness):
        """Differentiable maximum using LogSumExp"""
        stacked = torch.stack([a, b], dim=-1)
        return torch.logsumexp(sharpness * stacked, dim=-1) / sharpness
    
    def evaluate_rule(self, rule: SymbolicRule, scene_state: Dict[str, torch.Tensor]):
        """
        Evaluate a symbolic rule in fuzzy logic.
        
        Args:
            rule: SymbolicRule to evaluate
            scene_state: dict mapping predicates to their truth values [B]
            
        Returns:
            truth_value: [B] fuzzy truth value of rule
        """
        # Evaluate all conditions
        condition_values = []
        for predicate, operator, threshold in rule.conditions:
            if predicate in scene_state:
                pred_value = scene_state[predicate]
                
                # Apply operator
                if operator == ">":
                    value = torch.sigmoid(10 * (pred_value - threshold))
                elif operator == "<":
                    value = torch.sigmoid(10 * (threshold - pred_value))
                elif operator == "==":
                    value = torch.exp(-((pred_value - threshold) ** 2) / 0.1)
                else:
                    value = pred_value
                
                condition_values.append(value)
        
        # Combine with AND
        result = condition_values[0]
        for val in condition_values[1:]:
            result = self.fuzzy_and(result, val)
        
        return result * rule.confidence


class RuleEvolutionModule(nn.Module):
    """
    Learns to modify rules based on experience.
    
    Key idea: Rules are not fixed. They evolve when:
    1. Environment changes (e.g., weather affects visibility thresholds)
    2. New violations are observed
    3. Domain transfer occurs
    """
    def __init__(self, n_rules=10, rule_dim=64):
        super().__init__()
        self.n_rules = n_rules
        self.rule_dim = rule_dim
        
        # Rule embeddings (learnable representations)
        self.rule_embeddings = nn.Parameter(torch.randn(n_rules, rule_dim))
        
        # Context encoder: maps environmental context to rule modifications
        self.context_encoder = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, rule_dim)
        )
        
        # Rule modifier: adapts rule parameters
        self.rule_modifier = nn.Sequential(
            nn.Linear(rule_dim * 2, 128),  # rule + context
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, rule_dim)  # modified rule
        )
        
        # Confidence predictor: how confident are we in each rule?
        self.confidence_head = nn.Sequential(
            nn.Linear(rule_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        # Rule activation: which rules are relevant for this scene?
        self.activation_head = nn.Sequential(
            nn.Linear(rule_dim + 256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
    def forward(self, scene_features, context=None):
        """
        Adapt rules to current scene and context.
        
        Args:
            scene_features: [B, 256] features describing the scene
            context: [B, 256] optional environmental context (weather, time, etc.)
            
        Returns:
            adapted_rules: [B, n_rules, rule_dim] context-adapted rule representations
            confidences: [B, n_rules] confidence in each rule
            activations: [B, n_rules] which rules are active
        """
        B = scene_features.shape[0]
        
        # Get base rules
        base_rules = self.rule_embeddings.unsqueeze(0).expand(B, -1, -1)  # [B, n_rules, rule_dim]
        
        # Encode context if provided
        if context is not None:
            context_vec = self.context_encoder(context)  # [B, rule_dim]
        else:
            context_vec = torch.zeros(B, self.rule_dim, device=scene_features.device)
        
        # Adapt each rule
        adapted_rules = []
        for i in range(self.n_rules):
            rule = base_rules[:, i, :]  # [B, rule_dim]
            
            # Combine rule with context
            combined = torch.cat([rule, context_vec], dim=-1)  # [B, rule_dim * 2]
            
            # Modify rule
            modified = self.rule_modifier(combined)  # [B, rule_dim]
            adapted_rules.append(modified)
        
        adapted_rules = torch.stack(adapted_rules, dim=1)  # [B, n_rules, rule_dim]
        
        # Compute confidences
        confidences = self.confidence_head(adapted_rules).squeeze(-1)  # [B, n_rules]
        
        # Compute activations (which rules apply to this scene?)
        activations = []
        for i in range(self.n_rules):
            rule = adapted_rules[:, i, :]
            combined = torch.cat([rule, scene_features], dim=-1)
            activation = self.activation_head(combined)
            activations.append(activation)
        activations = torch.cat(activations, dim=-1)  # [B, n_rules]
        
        return adapted_rules, confidences, activations


class NeuralSymbolicBridge(nn.Module):
    """
    Bridges neural perception with symbolic reasoning.
    
    Flow:
    1. Neural network extracts features from raw images
    2. Features are converted to symbolic predicates (e.g., "distance > 10")
    3. Symbolic rules reason over predicates
    4. Conclusions are converted back to neural space for action
    """
    def __init__(self, d_features=256, n_predicates=20):
        super().__init__()
        self.n_predicates = n_predicates
        
        # Predicate names (examples for infrastructure)
        self.predicate_names = [
            "lane_distance_adequate",
            "flow_continuous",
            "alignment_parallel",
            "visibility_clear",
            "spacing_uniform",
            "hierarchy_preserved",
            "safety_margin_ok",
            "accessibility_compliant",
            "symmetry_maintained",
            "curvature_safe",
            # Add more as needed
        ] + [f"predicate_{i}" for i in range(n_predicates - 10)]
        
        # Neural -> Symbolic: feature extraction to predicate grounding
        self.predicate_grounders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_features, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
                nn.Sigmoid()  # Truth value [0, 1]
            ) for _ in range(n_predicates)
        ])
        
        # Symbolic logic engine
        self.logic_engine = DifferentiableLogicEngine()
        
        # Rule evolution
        self.rule_evolution = RuleEvolutionModule(n_rules=10, rule_dim=64)
        
        # Symbolic -> Neural: convert logical conclusions back to actions
        self.action_decoder = nn.Sequential(
            nn.Linear(n_predicates, 128),
            nn.ReLU(),
            nn.Linear(128, d_features)
        )
        
    def ground_predicates(self, features):
        """
        Convert neural features to symbolic predicates.
        
        Args:
            features: [B, d_features] neural features
            
        Returns:
            predicates: [B, n_predicates] truth values of predicates
        """
        predicates = []
        for grounder in self.predicate_grounders:
            pred = grounder(features).squeeze(-1)
            predicates.append(pred)
        return torch.stack(predicates, dim=-1)  # [B, n_predicates]
    
    def reason_with_rules(self, predicates, adapted_rules, confidences, activations):
        """
        Apply symbolic rules to predicates.
        
        Args:
            predicates: [B, n_predicates] grounded truth values
            adapted_rules: [B, n_rules, rule_dim] adapted rules
            confidences: [B, n_rules] rule confidences
            activations: [B, n_rules] rule activations
            
        Returns:
            conclusions: [B, n_predicates] updated belief state after reasoning
        """
        # Simple reasoning: weighted combination based on activations
        # In practice, this would use actual logical inference
        
        # For now, use attention mechanism over predicates
        weighted_preds = predicates.unsqueeze(1) * activations.unsqueeze(-1)  # [B, n_rules, n_predicates]
        weighted_preds = weighted_preds * confidences.unsqueeze(-1)
        
        # Aggregate
        conclusions = weighted_preds.sum(dim=1)  # [B, n_predicates]
        conclusions = torch.clamp(conclusions, 0, 1)
        
        return conclusions
    
    def forward(self, features, context=None):
        """
        Full neuro-symbolic forward pass.
        
        Args:
            features: [B, d_features] neural features from scene
            context: optional context for rule adaptation
            
        Returns:
            outputs: dict with symbolic reasoning results
        """
        # 1. Ground neural features to symbolic predicates
        predicates = self.ground_predicates(features)
        
        # 2. Adapt rules to context
        adapted_rules, confidences, activations = self.rule_evolution(features, context)
        
        # 3. Symbolic reasoning
        conclusions = self.reason_with_rules(predicates, adapted_rules, confidences, activations)
        
        # 4. Convert back to neural space
        actions = self.action_decoder(conclusions)
        
        return {
            "predicates": predicates,
            "adapted_rules": adapted_rules,
            "confidences": confidences,
            "activations": activations,
            "conclusions": conclusions,
            "actions": actions
        }


class ExplainableViolationDetector(nn.Module):
    """
    Detects violations and provides symbolic explanations.
    
    Output: "Violation detected because lane_distance < 12px AND flow_continuous = False"
    """
    def __init__(self, bridge: NeuralSymbolicBridge):
        super().__init__()
        self.bridge = bridge
        
        # Violation classifier
        self.violation_head = nn.Sequential(
            nn.Linear(bridge.n_predicates, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
    def forward(self, features, context=None):
        """
        Detect violations with explanations.
        
        Returns:
            violation_score: [B] probability of violation
            explanation: dict mapping predicate names to their contributions
        """
        # Get symbolic reasoning
        symbolic_output = self.bridge(features, context)
        predicates = symbolic_output["predicates"]
        
        # Predict violation
        violation_score = self.violation_head(predicates).squeeze(-1)
        
        # Compute explanation via gradient
        with torch.enable_grad():
            predicates_grad = predicates.detach().requires_grad_(True)
            v_score = self.violation_head(predicates_grad).squeeze(-1)
            
            # Gradient of violation w.r.t. each predicate
            grads = []
            for i in range(predicates_grad.shape[0]):
                grad = torch.autograd.grad(v_score[i], predicates_grad, retain_graph=True)[0][i]
                grads.append(grad)
            grads = torch.stack(grads)  # [B, n_predicates]
        
        # Most influential predicates = explanation
        explanation = {
            "predicate_values": predicates,
            "predicate_importance": grads.abs(),
            "predicate_names": self.bridge.predicate_names
        }
        
        return violation_score, explanation
    
    def generate_text_explanation(self, explanation, threshold=0.1):
        """
        Generate human-readable explanation.
        
        Returns:
            text: str explanation
        """
        pred_vals = explanation["predicate_values"][0]  # First sample
        importance = explanation["predicate_importance"][0]
        names = explanation["predicate_names"]
        
        # Get top influential predicates
        top_k = 5
        top_indices = importance.argsort(descending=True)[:top_k]
        
        parts = []
        for idx in top_indices:
            if importance[idx] > threshold:
                name = names[idx]
                value = pred_vals[idx].item()
                status = "TRUE" if value > 0.5 else "FALSE"
                parts.append(f"{name} = {status} (value: {value:.2f}, importance: {importance[idx]:.2f})")
        
        if parts:
            return "Violation because:\n" + "\n".join(f"  - {p}" for p in parts)
        else:
            return "No clear violation detected"


class MetaRuleLearner(nn.Module):
    """
    Learns to generate new rules from experience.
    
    Uses a sequence model to propose rule templates.
    """
    def __init__(self, n_predicates=20, max_rule_length=5):
        super().__init__()
        self.n_predicates = n_predicates
        self.max_rule_length = max_rule_length
        
        # Rule template generator (sequence model)
        self.template_lstm = nn.LSTM(
            input_size=n_predicates + 1,  # predicates + operation token
            hidden_size=128,
            num_layers=2,
            batch_first=True
        )
        
        # Output heads
        self.predicate_selector = nn.Linear(128, n_predicates)
        self.operator_selector = nn.Linear(128, 5)  # >, <, ==, AND, OR
        self.value_predictor = nn.Linear(128, 1)
        
    def forward(self, violation_examples, max_rules=3):
        """
        Propose new rules based on violation examples.
        
        Args:
            violation_examples: [B, n_predicates] examples of scenes with violations
            max_rules: how many rules to propose
            
        Returns:
            proposed_rules: List[SymbolicRule]
        """
        # Analyze patterns in violations
        # Use clustering or association rule mining
        
        # For now, simple heuristic: find predicates that correlate with violations
        # In practice, use LSTM to generate rule sequences
        
        proposed_rules = []
        # Placeholder for actual implementation
        
        return proposed_rules


# Integration with UDP model
class UDPModelWithNeurosymbolic(nn.Module):
    """
    Extended UDP model with neuro-symbolic reasoning.
    """
    def __init__(self, base_udp_model):
        super().__init__()
        self.base_model = base_udp_model
        
        # Neuro-symbolic bridge
        self.bridge = NeuralSymbolicBridge(d_features=256, n_predicates=20)
        
        # Explainable detector
        self.explainer = ExplainableViolationDetector(self.bridge)
        
        # Rule learner
        self.rule_learner = MetaRuleLearner(n_predicates=20)
        
    def forward(self, img, H, context=None, explain=True):
        """
        Forward with neuro-symbolic reasoning.
        
        Args:
            img: [B, 3, H, W]
            H: [B, 3, 3] homography
            context: optional environmental context
            explain: whether to generate explanations
            
        Returns:
            dict with predictions and symbolic reasoning
        """
        # Original UDP forward
        scene_logits, node_scores, edit_mask, coords_bev = self.base_model(img, H)
        
        # Extract features for symbolic reasoning
        tokens, coords = self.base_model.backbone(img)
        X, E, _ = self.base_model.rel(tokens, coords, H)
        H_nodes, H_scene, attn = self.base_model.udp(X)
        
        # Neuro-symbolic reasoning
        symbolic_output = self.bridge(H_scene, context)
        
        outputs = {
            "scene_logits": scene_logits,
            "node_scores": node_scores,
            "edit_mask": edit_mask,
            "coords_bev": coords_bev,
            "symbolic": symbolic_output
        }
        
        # Optional: get explanations
        if explain:
            violation_score, explanation = self.explainer(H_scene, context)
            text_explanation = self.explainer.generate_text_explanation(explanation)
            
            outputs["violation_score"] = violation_score
            outputs["explanation"] = explanation
            outputs["text_explanation"] = text_explanation
        
        return outputs


if __name__ == "__main__":
    """Demo usage"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("=" * 50)
    print("Direction 4: Neuro-Symbolic Hybrid")
    print("=" * 50)
    
    # Create neuro-symbolic bridge
    bridge = NeuralSymbolicBridge(d_features=256, n_predicates=20).to(device)
    
    # Dummy scene features
    B = 2
    features = torch.randn(B, 256).to(device)
    context = torch.randn(B, 256).to(device)
    
    print("\nSymbolic reasoning...")
    outputs = bridge(features, context)
    print(f"Predicates: {outputs['predicates'].shape}")
    print(f"Sample predicate values: {outputs['predicates'][0, :5]}")
    print(f"Rule confidences: {outputs['confidences'][0]}")
    print(f"Rule activations: {outputs['activations'][0]}")
    
    # Explainable detection
    print("\nExplainable violation detection...")
    explainer = ExplainableViolationDetector(bridge).to(device)
    violation_score, explanation = explainer(features, context)
    print(f"Violation scores: {violation_score}")
    print(f"\n{explainer.generate_text_explanation(explanation)}")
    
    # Logic engine demo
    print("\nDifferentiable logic operations...")
    logic = DifferentiableLogicEngine()
    a = torch.tensor([0.8, 0.3, 0.9])
    b = torch.tensor([0.7, 0.6, 0.2])
    print(f"a = {a}")
    print(f"b = {b}")
    print(f"a AND b = {logic.fuzzy_and(a, b)}")
    print(f"a OR b = {logic.fuzzy_or(a, b)}")
    print(f"NOT a = {logic.fuzzy_not(a)}")
    print(f"a IMPLIES b = {logic.fuzzy_implies(a, b)}")

