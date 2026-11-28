"""Likelihood, Fast-DetectGPT and Binoculars over one aligned distribution."""

import torch
import torch.nn.functional as F


@torch.inference_mode()
def score_distributions(scorer, datastore, text, reference=None, prompt="", k=1024,
                        temperature=1.0, knn_weight=0.2, adaptive=False,
                        clip=-8.0, fast_source="aligned", bino_denominator="aligned",
                        max_length=1024):
    """Return three scores, where larger values mean more likely machine generated.

    `knn_weight` is kNN mass, so the paper's proxy weight is 1 - knn_weight.
    With `adaptive=True`, `knn_weight` is the maximum token weight and
    lambda_t = maximum * sigmoid(U_t - median_document(U)), with
    U = weighted mean sqrt(L2 distance) + 1/sqrt(effective neighbor count).
    """
    if not text:
        raise ValueError("Cannot score empty text")
    if temperature <= 0 or not 0 <= knn_weight <= 1:
        raise ValueError("temperature must be positive and kNN weight in [0, 1]")
    if fast_source not in {"aligned", "proxy"} or bino_denominator not in {"aligned", "proxy"}:
        raise ValueError("fast_source and bino_denominator must be aligned or proxy")
    tokenizer = scorer.tokenizer
    ids = tokenizer(prompt + text, truncation=True, max_length=max_length)["input_ids"]
    prefix = len(tokenizer(prompt)["input_ids"]) if prompt else 0
    # Match the source evaluation: the first token after the prompt is context;
    # targets start one position later.
    if len(ids) - prefix < 2:
        raise ValueError("Text has fewer than two scored tokens after truncation")
    logits, hidden = scorer.forward_ids(ids)
    start = prefix
    proxy_logp = F.log_softmax(logits[start:], dim=-1)
    distances, values, valid = datastore.search(hidden[start:].cpu().numpy(), k)
    d = torch.as_tensor(distances, device=scorer.device)
    v = torch.as_tensor(values, dtype=torch.long, device=scorer.device)
    keep = torch.as_tensor(valid, device=scorer.device)
    weights = torch.softmax((-d / temperature).masked_fill(~keep, -torch.inf), dim=-1)
    if not torch.isfinite(weights).all():
        raise ValueError("FAISS returned no neighbors for a token; raise nprobe or reduce k")
    knn_prob = torch.zeros_like(proxy_logp).scatter_add_(1, v, weights)
    if adaptive:
        r_eff = (weights * d.masked_fill(~keep, 0).clamp_min(0).sqrt()).sum(-1)
        inv_k_eff = weights.square().sum(-1).sqrt()
        cost = r_eff + inv_k_eff
        lam = knn_weight * torch.sigmoid(cost - cost.median())
    else:
        lam = torch.full((len(proxy_logp),), knn_weight, device=scorer.device)
    q = (1 - lam[:, None]) * proxy_logp.exp() + lam[:, None] * knn_prob
    logq = q.clamp_min(1e-30).log()
    observed = torch.as_tensor(ids[start+1:], dtype=torch.long, device=scorer.device)
    observed_logp = logq[:-1].gather(1, observed[:, None]).squeeze(1)
    if clip is not None:
        observed_logp = observed_logp.clamp_min(clip)
    likelihood = observed_logp.mean()
    result = {"likelihood": float(likelihood)}
    if reference is None:
        return result
    ref_device = next(reference.parameters()).device
    ref_ids = torch.as_tensor(ids, dtype=torch.long, device=ref_device).unsqueeze(0)
    ref_logits = reference(input_ids=ref_ids).logits[0, start:].float()
    if ref_logits.shape[-1] != logq.shape[-1]:
        raise ValueError("Reference and scorer must use the same tokenizer and vocabulary")
    ref_prob = F.softmax(ref_logits.to(scorer.device), dim=-1)
    fast_logp = logq if fast_source == "aligned" else proxy_logp
    if clip is not None:
        fast_logp = fast_logp.clamp_min(clip)
    mean = (ref_prob * fast_logp).sum(-1)[:-1]
    variance = ((ref_prob * fast_logp.square()).sum(-1)[:-1] - mean.square()).clamp_min(0)
    fast = (observed_logp - mean).sum() / variance.sum().clamp_min(1e-12).sqrt()
    denominator_logp = logq if bino_denominator == "aligned" else proxy_logp
    cross_entropy = -(ref_prob * denominator_logp).sum(-1).mean()
    binoculars = likelihood / cross_entropy.clamp_min(1e-12)
    result.update(fast_detectgpt=float(fast), binoculars=float(binoculars))
    return result
