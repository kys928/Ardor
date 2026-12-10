"""Fresh, frozen post-v14a14 qualification panel. Evaluation only.

Authored before inspecting v14a15 outputs, by the research assistant.
Not independently human-authored; no claim about pretraining exposure.
No panel answer may be used for training or checkpoint selection.
"""
from collections import Counter
import json
import math
from Erratum.v14a14_signal_dataset import build_pairs, digest, normalize
from Erratum.v14a14_blind_panel import build_holdout
from Erratum.build_v14a4_family_data import build_train_rows, build_holdout_rows

TARGET = {
    "definition_mechanism": [
        ("A hook records the same parameter values immediately before and immediately after an operation, but a stored derivative vector becomes shorter. What training operation is consistent with that observation?", "Gradient norm clipping can shorten a computed gradient vector without directly modifying parameter values. It acts before the optimizer uses the gradient.", ["Identify gradient clipping", "It modifies the computed gradient, not parameters directly"]),
        ("A researcher calls the norm cap a weight constraint. Is the cap applied to parameters or the vector of their loss derivatives?", "Gradient clipping applies a cap to the norm of the computed loss derivatives, not a direct constraint on the parameter vector.", ["Differentiate gradient norm from parameter norm"]),
        ("An engineer wants to leave small gradients exactly as calculated but reduce occasional unusually large gradients. Name a suitable operation and where to put it.", "Use gradient-norm clipping after backward and before the optimizer step. It leaves gradients under the maximum norm unchanged.", ["Name norm clipping", "Conditional reduction", "After backward before step"]),
        ("The loss is unchanged because no new forward pass was run. Nevertheless the stored gradient is rescaled. Explain why this can matter for training.", "Gradient clipping changes the input to the optimizer without recomputing the current loss. The subsequent parameter update can therefore be less affected by an oversized gradient.", ["Differentiate loss and gradient", "Explain subsequent update effect"]),
    ],
    "exploding_gradients": [
        ("For ordinary gradient descent with learning rate 0.02, a gradient component rises from 1 to 100. How does that change the corresponding unclipped update magnitude?", "The magnitude rises from 0.02 to 2, one hundredfold, because delta theta equals minus learning rate times the gradient. Clipping can reduce the large gradient before the update.", ["Correct numerical magnitudes or factor", "Link gradient to update through fixed learning rate"]),
        ("Several local derivatives in a deep composition amplify a reverse-mode signal. Why can this be dangerous even if the current scalar loss is finite?", "Chain-rule products can create very large parameter gradients even for a finite loss. They can drive excessive parameter changes; clipping finite oversized gradients can reduce that risk.", ["Chain-rule amplification", "Finite loss does not imply bounded gradient", "Update danger"]),
        ("Two training batches have similar losses but one has a much larger gradient norm. Why is the loss comparison insufficient to assess the next update?", "Loss values need not imply similar derivatives. At fixed learning rate in gradient descent, a larger gradient norm can produce a larger parameter step and risk overshooting.", ["Loss and gradient are distinct", "Gradient magnitude affects step size"]),
        ("A large reverse-mode gradient is finite and the optimizer has not yet stepped. What can still be done to reduce its potential effect?", "Apply gradient clipping to reduce the oversized finite gradient before the optimizer uses it. This mitigates its potential to drive an unstable parameter update.", ["Finite gradient can be clipped", "Before step", "Update risk"]),
    ],
    "norm_threshold": [
        ("An implementation observes a total norm of 12 and a maximum norm of 3. Ignoring epsilon, what multiplier should global norm clipping apply?", "It should multiply all components by 3/12 = 0.25, reducing the combined norm to 3 while preserving direction.", ["0.25", "Uniform rescaling"]),
        ("The global norm equals 4, and max_norm is 4. Ignoring epsilon, is any reduction required?", "No. At the maximum, the ideal scaling factor is one. The cap only requires reduction when the norm exceeds it.", ["No reduction required", "Cap is an upper bound"]),
        ("For a gradient vector (3, 4), the L2 norm cap is 2.5. What vector results under exact global norm clipping?", "Its L2 norm is 5, so the scale is 0.5 and the resulting vector is (1.5, 2).", ["Norm 5", "Scale 0.5", "Result (1.5, 2)"]),
        ("Two gradients have a combined L2 norm of 0.2. The cap is 1.0. Should global clipping multiply them by five?", "No. The norm is below the cap, so the gradients remain unchanged; clipping never amplifies subthreshold gradients.", ["Reject amplification", "Unchanged below cap"]),
    ],
    "optimizer_stability": [
        ("In ordinary SGD without momentum, compare the largest possible gradient-driven step norm when the gradient cap is C and learning rate is eta.", "The clipped gradient norm is at most C, so the SGD step norm is at most eta times C for nonnegative eta. This does not guarantee convergence.", ["Correct bound eta C", "Specific to ordinary SGD"]),
        ("AdamW clips the computed gradient before updating its moment estimates. Does that prove that every coordinate of the final parameter update is less than max_norm?", "No. Max_norm bounds the incoming gradient norm, not the final AdamW parameter step, which also depends on adaptive moments, learning rate and weight decay.", ["No", "Gradient cap is not AdamW update cap"]),
        ("A finite outlier gradient is clipped but the next training loss still rises. Is this evidence that clipping is mathematically broken?", "Not by itself. Clipping bounds the gradient input but cannot guarantee a lower loss after every optimizer step.", ["Not necessarily", "No guaranteed descent"]),
        ("An optimizer has momentum from earlier batches. Why might bounding the current gradient fail to bound its entire parameter update?", "Momentum incorporates earlier gradient history. Clipping the current computed gradient does not directly bound the optimizer's complete momentum-dependent update.", ["Prior momentum matters", "Current gradient versus complete update"]),
    ],
    "backprop_stability": [
        ("A debugger finds infinity in an intermediate reverse-mode derivative before the parameter gradients are finished. Can a later norm cap undo this calculation?", "No. Ordinary gradient clipping acts on completed parameter gradients before the optimizer step, so it cannot undo earlier overflow or repair a failed backward computation.", ["No retroactive repair", "After computation before step"]),
        ("A framework accumulates gradients over four microbatches to approximate one larger batch. At what point should it apply the usual global clipping operation for the accumulated update?", "Compute and accumulate the four microbatch gradients first. Then clip the accumulated gradient before the single optimizer step.", ["After accumulation", "Before optimizer"]),
        ("An unrolled recurrent model has products of Jacobians with amplifying directions. Explain the origin of a gradient spike and where ordinary clipping intervenes.", "Repeated chain-rule products can amplify backward derivatives, producing large parameter gradients. Ordinary clipping acts on the computed gradients before the optimizer updates weights.", ["Chain-rule/Jacobian amplification", "Post-backward intervention"]),
        ("A mixed-precision training loop stores scaled gradients after backward. Should a norm cap intended for actual gradient magnitude be applied before or after unscaling?", "Unscale the accumulated gradients first, then apply the norm cap before the optimizer step. Clipping scaled gradients would measure the wrong magnitude.", ["Unscale first", "Clip before optimizer"]),
    ],
    "learning_rate_comparison": [
        ("For SGD, consider a gradient below the clipping cap. Which would change its gradient-driven update, decreasing the learning rate or enabling the inactive cap?", "Decreasing the learning rate changes the SGD step. An inactive cap leaves the gradient unchanged and therefore does not change that step.", ["LR changes update", "Inactive clipping does nothing"]),
        ("A training configuration keeps eta fixed but lowers max_norm. Has it necessarily changed the learning rate?", "No. Lowering max_norm changes the threshold for conditional gradient rescaling, not the configured learning rate.", ["No", "Distinct quantities"]),
        ("A team wants all SGD steps scaled by one half, including steps with tiny gradient norms. Is lowering a norm cap equivalent to halving the learning rate?", "No. Halving the learning rate halves the gradient-driven SGD step for every gradient. Lowering the cap affects only gradients exceeding that cap.", ["Conditional versus universal scaling"]),
        ("Two equal-norm gradients point in different directions. Both exceed the same global cap. Compare how norm clipping and changing the learning rate act.", "Global clipping rescales each gradient by the cap-to-norm ratio, preserving direction. The learning rate scales the optimizer step separately, regardless of whether a gradient exceeds a cap.", ["Norm-based conditional scaling", "Separate learning rate"]),
    ],
    "false_premise_correction": [
        ("Correct this statement: a norm ceiling deliberately enlarges weak derivatives so all batches have identical gradient norms.", "False. A norm ceiling reduces gradients above the maximum and leaves smaller ones unchanged. It does not normalize every batch to the same norm.", ["Reject", "No amplification"]),
        ("A colleague says gradient clipping is a method for shrinking the parameter vector after every weight update. What is wrong?", "Gradient clipping changes computed gradients before the optimizer step, not the parameter vector after it. A weight constraint is a different operation.", ["Reject", "Correct object and timing"]),
        ("A report claims the sole purpose of clipping is to erase any overflow that occurred inside backward computation. Correct the report.", "Post-backward clipping bounds finite oversized computed gradients before optimization. It cannot retroactively erase overflow or failed computations in backpropagation.", ["Reject retroactive repair", "Correct intervention"]),
        ("A student insists max_norm is exactly the optimizer learning rate expressed in different units. Explain why not.", "Max_norm is a bound on computed gradient magnitude; the learning rate is an optimizer update-scale hyperparameter. Changing one does not necessarily change the other.", ["Reject equivalence", "Distinguish both quantities"]),
    ],
}

BROAD = [
    ("dropout", "train_vs_eval", "A validation run produces a different random activation mask on every pass because ordinary dropout was left in training mode. What should the engineer change?", "Switch the model to evaluation mode so ordinary dropout is disabled during evaluation.", ["Disable ordinary dropout in evaluation"]),
    ("dropout", "dropout_probability", "A layer uses dropout probability 0.2 during training. What is the probability that a particular activation is retained?", "The retention probability is 0.8.", ["0.8"]),
    ("rag", "external_grounding", "The model has no facts about today's internal policy, but a retrieval system finds the relevant policy page. Where should the answer's new factual content come from?", "Use the retrieved page as external context and ground the answer in its contents rather than inventing the policy.", ["Ground answer in retrieved evidence"]),
    ("rag", "limitations", "A retrieval system returns documents about the wrong project. Does retrieval itself guarantee a factual answer?", "No. Retrieval can return irrelevant or incorrect evidence, so the answer must evaluate whether the retrieved material actually supports its claims.", ["No guarantee", "Relevance/evidence"]),
    ("tokenizer", "text_to_ids", "Before the first embedding lookup, what operation maps a raw sentence to the integer sequence that the model consumes?", "The tokenizer encodes the sentence into token IDs using its vocabulary and tokenization rules.", ["Tokenizer", "Text to token IDs"]),
    ("tokenizer", "vocabulary_version_mismatch", "Two tokenizer vocabularies have equal sizes but assign different meanings to index 700. Why could swapping them break inference?", "Equal vocabulary sizes do not ensure matching token-ID meanings. The checkpoint's embeddings were trained for particular IDs, so swapping mappings can corrupt the inputs and outputs.", ["ID semantics", "Equal size insufficient"]),
    ("checkpoint", "optimizer_state", "A team restores trained weights but resets Adam's first and second moment estimates. Have they resumed exactly the same optimizer trajectory?", "No. An exact training resume also requires the optimizer state, including Adam's moment estimates; resetting them changes subsequent updates.", ["No", "Optimizer moments"]),
    ("checkpoint", "evaluation_snapshot", "Why save the weights from a specific training update before running a benchmark?", "A checkpoint preserves that exact model state so the same snapshot can be reloaded and evaluated reproducibly.", ["Reproducible saved snapshot"]),
    ("correlation", "confounding", "Ice-cream sales and air-conditioner use rise together in summer. Give a plausible explanation that does not require either causing the other.", "Hot weather can increase both ice-cream sales and air-conditioner use. It is a possible common cause, so their correlation does not establish direct causation.", ["Temperature confounder", "Not direct causation"]),
    ("correlation", "positive_negative", "As outdoor temperature rises, heating demand generally falls. What direction of association does that illustrate?", "A negative association: one variable tends to decrease as the other increases.", ["Negative association"]),
    ("direct_answer", "point_first", "When asked whether a file exists, should a direct answer start with a history of the filesystem or with whether it exists?", "Start with whether the file exists, then add relevant context if needed.", ["Answer first"]),
    ("direct_answer", "concise_structure", "A user asks for the capital of Italy. Give the direct answer without a preamble.", "Rome.", ["Rome"]),
    ("overfitting", "train_validation_gap", "Training error keeps decreasing, while error on independently held-out examples increases. What failure is suggested?", "This suggests overfitting: training performance improves but generalization to held-out data worsens.", ["Overfitting", "Train/holdout distinction"]),
    ("overfitting", "memorization", "A model reproduces memorized training examples perfectly but fails slightly reworded unseen examples. Why is low training loss insufficient?", "Low training loss can reflect memorization rather than learned generalization. Performance on unseen examples is needed to evaluate that distinction.", ["Memorization versus generalization"]),
]

PANEL_SHA256 = "f4a198a74e6033f7e348efc8600c3ab9efe854e93555581851c65260c63167f0"

GATES = {
    "target_minimum_gain_vs_parent": 6,
    "target_minimum_adequate": 14,
    "weak_families": ["backprop_stability", "learning_rate_comparison", "false_premise_correction"],
    "each_weak_family_minimum_gain": 1,
    "false_premise_minimum": 2,
    "target_high_repetition_maximum": 2,
    "target_reference_boundary_eos_minimum": 0.80,
    "broad_adequacy_no_net_regression": True,
    "broad_no_new_route_failures": True,
    "review_provenance_required": True,
}

def build_panel():
    original, corrected, _ = build_pairs()
    prior, _ = build_holdout()
    sources = original + corrected + prior + build_train_rows() + build_holdout_rows()
    seen = {normalize(r["prompt"].removesuffix("\n-")) for r in sources}
    rows = []
    for family, entries in TARGET.items():
        if len(entries) != 4:
            raise RuntimeError("Need four cases in each target family")
        for i, (q,a,requirements) in enumerate(entries,1):
            rows.append({"id":f"v14a15_fresh_{family}_{i:02d}", "route":"gradient_clipping", "semantic_family":family, "question_class":"false_premise_correction" if family=="false_premise_correction" else "normal", "prompt_style":"fresh_scenario", "answer_style":"fresh_reference", "prompt":q+"\n-", "chosen":a, "required_facts":requirements, "panel":"target"})
    for i, (route,family,q,a,requirements) in enumerate(BROAD,1):
        rows.append({"id":f"v14a15_broad_{i:02d}", "route":route, "semantic_family":family, "question_class":"normal", "prompt_style":"fresh_scenario", "answer_style":"fresh_reference", "prompt":q+"\n-", "chosen":a, "required_facts":requirements, "panel":"broad"})
    for row in rows:
        key=normalize(row["prompt"].removesuffix("\n-"))
        if key in seen:
            raise RuntimeError("Exact question leakage: "+row["id"])
        seen.add(key)
    if len(rows)!=42 or Counter(r["panel"] for r in rows)!={"target":28,"broad":14}:
        raise RuntimeError("Qualification panel cardinality changed")
    if len({r["id"] for r in rows})!=42:
        raise RuntimeError("Duplicate qualification ID")
    if digest(rows) != PANEL_SHA256:
        raise RuntimeError("Frozen qualification question/reference bytes changed")
    return rows

def assess_blind_grades(panel, grades, metrics):
    """Pure evidence gate, not checkpoint promotion. Grades must be adjudicated
    before revealing model labels; caller records reviewer provenance separately."""
    if digest(panel) != PANEL_SHA256:
        raise ValueError("Only the frozen panel is eligible for qualification")
    expected={r["id"] for r in panel}
    if set(grades)!={"parent","candidate"}:
        raise ValueError("Both model arms required")
    for arm in grades:
        if set(grades[arm])!=expected or any(v not in {"adequate","inadequate","uncertain"} for v in grades[arm].values()):
            raise ValueError("Incomplete or invalid grade ledger")
    def count(arm, group):
        return sum(grades[arm][r["id"]]=="adequate" for r in group)
    target=[r for r in panel if r["panel"]=="target"]
    broad=[r for r in panel if r["panel"]=="broad"]
    weak=GATES["weak_families"]
    metric_valid = set(metrics) == {"parent", "candidate"} and all(
        type(m.get("high_repetition_count")) is int and 0 <= m["high_repetition_count"] <= 28
        and type(m.get("reference_boundary_eos")) in (int, float)
        and math.isfinite(m["reference_boundary_eos"]) and 0 <= m["reference_boundary_eos"] <= 1
        for m in metrics.values()
    )
    target_counts={a:count(a,target) for a in grades}
    broad_counts={a:count(a,broad) for a in grades}
    checks={
        "minimum_target_gain":target_counts["candidate"]-target_counts["parent"]>=GATES["target_minimum_gain_vs_parent"],
        "absolute_target_adequacy":target_counts["candidate"]>=GATES["target_minimum_adequate"],
        "all_weak_families_improve":all(count("candidate",[r for r in target if r["semantic_family"]==f])>count("parent",[r for r in target if r["semantic_family"]==f]) for f in weak),
        "false_premise_minimum":count("candidate",[r for r in target if r["semantic_family"]=="false_premise_correction"])>=2,
        "metrics_valid":metric_valid,
        "repetition":metric_valid and metrics["candidate"]["high_repetition_count"]<=min(2,metrics["parent"]["high_repetition_count"]),
        "reference_boundary_eos":metric_valid and metrics["candidate"]["reference_boundary_eos"]>=0.8,
        "broad_total_no_regression":broad_counts["candidate"]>=broad_counts["parent"],
        "broad_route_no_regression":all(count("candidate",[r for r in broad if r["route"]==route])>=count("parent",[r for r in broad if r["route"]==route]) for route in {r["route"] for r in broad}),
    }
    return {"checks":checks,"all_pass":all(checks.values()),"target_counts":target_counts,"broad_counts":broad_counts,"checkpoint_promotion_performed":False,"review_provenance_verified":False,"status":"SCIENTIFIC_SCREEN_ONLY_NOT_PROMOTION_AUTHORIZATION"}

if __name__=="__main__":
    rows=build_panel()
    print(json.dumps({"panel_sha256":digest(rows),"rows":len(rows),"gates":GATES},sort_keys=True))
