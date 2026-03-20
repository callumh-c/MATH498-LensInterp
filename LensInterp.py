from transformer_lens import HookedTransformer
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import torch.nn as nn
import torch.optim as optim
from datasets import load_dataset
from tqdm import tqdm


model: HookedTransformer = HookedTransformer.from_pretrained('pythia-14m')


logits, cache = model.run_with_cache('The sky is blue and the grass is green.')


def logit_lens(model: HookedTransformer, text: str, layers=None):
    tokens = model.to_tokens(text)                        # (1, seq_len)
    token_strs = model.to_str_tokens(text)

    _, cache = model.run_with_cache(tokens)

    if layers is None:
        layers = range(model.cfg.n_layers + 1)            # +1 for embedding layer

    results = {}
    for layer_idx in layers:
        if layer_idx == 0:
            h = cache["embed"]                            # embedding layer
        else:
            h = cache[f"blocks.{layer_idx - 1}.hook_resid_post"]  # post-layer residual

        # Apply final layernorm + unembed (exactly what the model does at the end)
        h_normed = model.ln_final(h)                      # (1, seq_len, d_model)
        logits = model.unembed(h_normed)                  # (1, seq_len, vocab_size)
        top_ids = logits[0].argmax(-1)                    # (seq_len,)
        results[layer_idx] = model.to_str_tokens(top_ids)

    return token_strs, results

def display_logit_lens(model, text):
    token_strs, results = logit_lens(model, text)
    df = pd.DataFrame(results, index=token_strs)
    df.columns = [f"L{i}" for i in df.columns]
    return df

# Run it
text = 'The sky is blue and the grass is green.'
df = display_logit_lens(model, text)


output = model.generate("The sky is blue and the grass", max_new_tokens=10)


def logit_lens_grid(model: HookedTransformer, text: str):
    tokens = model.to_tokens(text)
    token_strs = model.to_str_tokens(text)
    _, cache = model.run_with_cache(tokens)

    checkpoints = {"embed": cache["embed"]}
    for layer in range(model.cfg.n_layers):
        checkpoints[f"L{layer}"] = cache[f"blocks.{layer}.hook_resid_post"]

    pred_tokens = {}
    relative_probs = {}  # P(correct) / P(top token)

    correct_ids = tokens[0][1:].tolist() + [-1]

    for name, h in checkpoints.items():
        h_normed = model.ln_final(h)
        logits = model.unembed(h_normed)[0]        # (seq_len, vocab)
        probs = torch.softmax(logits, dim=-1)
        top_ids = logits.argmax(-1)
        top_probs = probs.max(-1).values            # P of the top token at each position

        pred_tokens[name] = model.to_str_tokens(top_ids)

        rp = []
        for pos, correct_id in enumerate(correct_ids):
            if correct_id == -1:
                rp.append(0.0)
            else:
                p_correct = float(probs[pos, correct_id].item())
                p_top     = float(top_probs[pos].item())
                rp.append(p_correct / p_top if p_top > 0 else 0.0)
        relative_probs[name] = rp

    label_df = pd.DataFrame(pred_tokens, index=token_strs)
    rel_df    = pd.DataFrame(relative_probs, index=token_strs)

    # Drop the <|endoftext|> BOS row — it's always position 0
    label_df = label_df.iloc[1:]
    rel_df   = rel_df.iloc[1:]

    correct_next = token_strs[2:] + ["?"]
    _plot_grid(label_df, rel_df, correct_next, f'Logit Lens — "{text}"', filename="figures/logit_lens.png")


def _plot_grid(label_df, rel_df, correct_next, title, filename="figures/logit_lens.png"):
    import os
    os.makedirs("figures", exist_ok=True)

    rows, cols = label_df.shape
    fig, ax = plt.subplots(figsize=(cols * 1.5 + 2, rows * 0.6 + 2))
    ax.set_xlim(0, cols)
    ax.set_ylim(-0.5, rows)   # extra space at bottom so title sits above col headers
    ax.axis("off")
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    # 0 = dark red (correct token has no probability relative to top)
    # 1 = bright green (correct token IS the top token)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "prob", ["#1a0a0a", "#8b1a1a", "#cc6600", "#cccc00", "#00cc44", "#00ff88"]
    )
    norm = mcolors.Normalize(vmin=0, vmax=1)

    col_labels = list(label_df.columns)
    row_labels = list(label_df.index)

    # Title — drawn in axes coords above the column headers
    fig.text(0.02, 0.98, title, ha="left", va="top",
             fontsize=11, color="#e6edf3", fontfamily="monospace",
             transform=fig.transFigure)

    # Column headers
    for j, col in enumerate(col_labels):
        ax.text(j + 0.5, rows + 0.15, col, ha="center", va="bottom",
                fontsize=9, color="#8b949e", fontfamily="monospace", fontweight="bold")

    # Row labels
    for i, tok in enumerate(row_labels):
        y = rows - i - 0.5
        ax.text(-0.1, y, repr(tok), ha="right", va="center",
                fontsize=8.5, color="#e6edf3", fontfamily="monospace")

    # Cells
    for i in range(rows):
        y = rows - i - 1
        for j, col in enumerate(col_labels):
            pred = label_df.iloc[i, j]
            rel  = float(rel_df.iloc[i, j])

            color = cmap(norm(rel))
            text_color = "#ffffff" if rel > 0.15 else "#6e7681"

            rect = plt.Rectangle((j, y), 1, 1,
                                  facecolor=color,
                                  edgecolor="#0d1117", linewidth=0.8)
            ax.add_patch(rect)

            display = repr(pred)[:8]
            ax.text(j + 0.5, y + 0.5, display, ha="center", va="center",
                    fontsize=7.5, color=text_color, fontfamily="monospace")

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation="horizontal",
                        fraction=0.03, pad=0.02, aspect=40)
    cbar.set_label("P(correct) / P(top token)  —  1.0 = correct token is top prediction",
                   color="#8b949e", fontsize=8, fontfamily="monospace")
    cbar.ax.xaxis.set_tick_params(color="#8b949e")
    plt.setp(cbar.ax.xaxis.get_ticklabels(), color="#8b949e", fontsize=7)

    plt.tight_layout(rect=[0, 0, 1, 0.95])  # leave room at top for the title
    plt.savefig(filename, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.show()
    print(f"Saved to {filename}")


logit_lens_grid(model, "The sky is blue and the grass is green.")


model.eval()
for p in model.parameters():
    p.requires_grad_(False)

d_model  = model.cfg.d_model
n_layers = model.cfg.n_layers

# ── Tuned Lens probes ─────────────────────────────────────────────────────────
# One affine translator T_l per layer, mapping h_l → approximation of h_final,
# trained to minimise KL( unembed(ln(T_l(h_l))) || unembed(ln(h_final)) ).
# Identity init means each probe starts as a plain logit lens and learns from there.
# Ref: Belrose et al. 2023 "Eliciting Latent Predictions from Transformers".

class TunedLensProbe(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.linear = nn.Linear(d_model, d_model, bias=True)
        nn.init.eye_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, h):
        return self.linear(h)


probes = nn.ModuleList([TunedLensProbe(d_model) for _ in range(n_layers)])

# ── Training ──────────────────────────────────────────────────────────────────

def get_hiddens_and_target(model, tokens):
    with torch.no_grad():
        _, cache = model.run_with_cache(tokens)
        final_h         = cache[f"blocks.{n_layers - 1}.hook_resid_post"]
        final_logits    = model.unembed(model.ln_final(final_h))
        target_logprobs = torch.log_softmax(final_logits, dim=-1)  # (B, T, V)
        hiddens = [cache[f"blocks.{l}.hook_resid_post"] for l in range(n_layers)]
    return hiddens, target_logprobs


def train_tuned_lens(model, probes, steps=500, batch_tokens=128, lr=1e-3):
    # One optimizer per probe: each layer's job differs in difficulty
    # (layer 0 must simulate ~12 layers; layer 11 must simulate ~1), so their
    # loss scales are incompatible in a single shared optimizer.
    optimizers = [optim.Adam(probe.parameters(), lr=lr) for probe in probes]

    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    texts   = [row["text"] for row in dataset if len(row["text"]) > 50][:200]

    print(f"Training tuned lens for {steps} steps...")
    step = 0
    pbar = tqdm(total=steps)
    loss_history = [[] for _ in range(n_layers)]

    while step < steps:
        for text in texts:
            if step >= steps:
                break
            tokens = model.to_tokens(text)
            if tokens.shape[1] < 4:
                continue
            tokens = tokens[:, :batch_tokens]

            hiddens, target_logprobs = get_hiddens_and_target(model, tokens)

            layer_losses = []
            for l, (probe, opt) in enumerate(zip(probes, optimizers)):
                opt.zero_grad()

                pred_logprobs = torch.log_softmax(
                    model.unembed(model.ln_final(probe(hiddens[l]))), dim=-1)

                # kl_div expects (log Q, P) with log_target=False
                loss = torch.nn.functional.kl_div(
                    pred_logprobs,
                    target_logprobs.exp(),
                    reduction="batchmean",
                    log_target=False,
                )
                loss.backward()
                opt.step()
                layer_losses.append(loss.item())
                loss_history[l].append(loss.item())

            avg = sum(layer_losses) / len(layer_losses)
            pbar.set_postfix(avg_kl=f"{avg:.4f}",
                             L0=f"{layer_losses[0]:.3f}",
                             Lmid=f"{layer_losses[n_layers//2]:.3f}",
                             Llast=f"{layer_losses[-1]:.4f}")
            step += 1
            pbar.update(1)

    pbar.close()
    print("Training complete.")

    # Sanity check: KL should decrease monotonically toward ~0 at the last layer
    avg_final = [sum(h[-50:]) / 50 for h in loss_history]
    for l, kl in enumerate(avg_final):
        print(f"  Layer {l:2d}: avg KL (last 50 steps) = {kl:.4f}")

    return probes, loss_history


probes, loss_history = train_tuned_lens(model, probes, steps=500)

# ── Inference ─────────────────────────────────────────────────────────────────

def tuned_lens_grid(model, probes, text: str):
    tokens     = model.to_tokens(text)
    token_strs = model.to_str_tokens(text)
    _, cache   = model.run_with_cache(tokens)

    correct_ids = tokens[0][1:].tolist() + [-1]

    # embedding uses raw logit lens (no probe); all other layers use their probe
    checkpoints = {"embed": cache["embed"]}
    for l in range(n_layers):
        checkpoints[f"L{l}"] = cache[f"blocks.{l}.hook_resid_post"]

    pred_tokens    = {}
    relative_probs = {}

    for name, h in checkpoints.items():
        h_input = probes[int(name[1:])](h) if name != "embed" else h

        logits    = model.unembed(model.ln_final(h_input))[0]  # (T, V)
        probs     = torch.softmax(logits, dim=-1)
        top_ids   = logits.argmax(-1)
        top_probs = probs.max(-1).values

        pred_tokens[name] = model.to_str_tokens(top_ids)

        rp = []
        for pos, correct_id in enumerate(correct_ids):
            if correct_id == -1:
                rp.append(0.0)
            else:
                p_correct = float(probs[pos, correct_id].detach())
                p_top     = float(top_probs[pos].detach())
                rp.append(p_correct / p_top if p_top > 0 else 0.0)
        relative_probs[name] = rp

    label_df = pd.DataFrame(pred_tokens, index=token_strs)
    rel_df   = pd.DataFrame(relative_probs, index=token_strs)

    # Drop the <|endoftext|> BOS row — it's always position 0
    label_df = label_df.iloc[1:]
    rel_df   = rel_df.iloc[1:]

    correct_next = token_strs[2:] + ["?"]
    _plot_grid(label_df, rel_df, correct_next, f'Tuned Lens — "{text}"', filename="figures/tuned_lens.png")


tuned_lens_grid(model, probes, "The sky is blue and the grass is green.")

