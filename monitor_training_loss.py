# monitor_training_loss.py - compare training and validation loss curves.
import json
import os
import pandas as pd

CLINICAL_THRESHOLD = 0.3


def load_history(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["log_history"]


def plot_curve(train_df, eval_df, out_path="loss_curve.png"):
    """Plot training vs validation loss and save a loss-curve image.

    Uses matplotlib when available; otherwise writes a self-contained SVG so a
    plot always exists even on hosts without matplotlib.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        plt.plot(train_df["step"], train_df["train_loss"], label="train loss", marker="o")
        plt.plot(eval_df["step"], eval_df["eval_loss"], label="validation loss", marker="s")
        plt.xlabel("Step")
        plt.ylabel("Loss")
        plt.title("AfyaPlus QLoRA — Training vs Validation Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_path, dpi=120)
        plt.close()
        print(f"Loss curve saved to {out_path}")
        return
    except Exception as exc:  # noqa: BLE001
        print(f"[info] matplotlib unavailable ({type(exc).__name__}); writing SVG plot instead.")

    # ---- Pure-Python SVG fallback ----
    svg_path = out_path.rsplit(".", 1)[0] + ".svg"
    W, H, PAD = 640, 400, 50
    xs = list(train_df["step"]) + list(eval_df["step"])
    ys = list(train_df["train_loss"]) + list(eval_df["eval_loss"])
    x_min, x_max = min(xs), max(xs) or 1
    y_min, y_max = min(ys), max(ys)
    x_span = (x_max - x_min) or 1
    y_span = (y_max - y_min) or 1

    def _pt(step, loss):
        px = PAD + (step - x_min) / x_span * (W - 2 * PAD)
        py = H - PAD - (loss - y_min) / y_span * (H - 2 * PAD)
        return f"{px:.1f},{py:.1f}"

    train_pts = " ".join(_pt(s, l) for s, l in zip(train_df["step"], train_df["train_loss"]))
    eval_pts = " ".join(_pt(s, l) for s, l in zip(eval_df["step"], eval_df["eval_loss"]))
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'font-family="Arial">'
        f'<rect width="{W}" height="{H}" fill="white"/>'
        f'<text x="{W/2}" y="24" text-anchor="middle" font-size="16">'
        f'AfyaPlus QLoRA - Training vs Validation Loss</text>'
        f'<line x1="{PAD}" y1="{H-PAD}" x2="{W-PAD}" y2="{H-PAD}" stroke="#333"/>'
        f'<line x1="{PAD}" y1="{PAD}" x2="{PAD}" y2="{H-PAD}" stroke="#333"/>'
        f'<polyline points="{train_pts}" fill="none" stroke="#1565c0" stroke-width="2"/>'
        f'<polyline points="{eval_pts}" fill="none" stroke="#c62828" stroke-width="2"/>'
        f'<text x="{PAD}" y="{H-20}" font-size="12">step {x_min}..{x_max}</text>'
        f'<text x="{W-160}" y="50" font-size="12" fill="#1565c0">train loss</text>'
        f'<text x="{W-160}" y="70" font-size="12" fill="#c62828">validation loss</text>'
        f'</svg>')
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"Loss curve saved to {svg_path}")


def diagnose(history):
    """Print training/eval loss tables, diagnose model health, and save the loss curve."""
    train_steps = [h for h in history if "loss" in h and "eval_loss" not in h]
    eval_steps = [h for h in history if "eval_loss" in h]
    if not train_steps or not eval_steps:
        raise SystemExit("No training/eval rows found. Check eval_strategy='steps'.")

    train_df = pd.DataFrame(train_steps)[["step", "loss", "epoch"]].rename(columns={"loss": "train_loss"})
    eval_df = pd.DataFrame(eval_steps)[["step", "eval_loss", "epoch"]]

    print("=== TRAINING LOSS ===")
    print(train_df.to_string(index=False))
    print("\n=== VALIDATION LOSS ===")
    print(eval_df.to_string(index=False))

    # Save the loss-curve plot for the deliverable.
    plot_curve(train_df, eval_df)

    final_train = train_df["train_loss"].iloc[-1]
    final_eval = eval_df["eval_loss"].iloc[-1]
    best_eval = eval_df["eval_loss"].min()
    best_step = int(eval_df.loc[eval_df["eval_loss"].idxmin(), "step"])
    gap = final_eval - final_train

    print("\n=== SUMMARY ===")
    print(f"Final training loss:   {final_train:.4f}")
    print(f"Final validation loss: {final_eval:.4f}")
    print(f"Best validation loss:  {best_eval:.4f} (at step {best_step})")
    print(f"Overfitting gap:       {gap:.4f}")

    if final_eval > eval_df["eval_loss"].iloc[0]:
        print("\nDIAGNOSIS: Validation loss increased overall. The model has overfit.")
        print(f"ACTION: Load the checkpoint at step {best_step} and stop there.")
    elif gap > CLINICAL_THRESHOLD:
        print(f"\n[CLINICAL CAUTION] Gap {gap:.4f} exceeds threshold {CLINICAL_THRESHOLD}.")
    else:
        print("\nDIAGNOSIS: Training looks healthy. Proceed to merge and evaluation.")


if __name__ == "__main__":
    path = "afyaplus-llama-adapter/trainer_state.json"
    if not os.path.exists(path):
        path = "sample_trainer_state.json"
        print(f"(Using sample: {path})\n")
    diagnose(load_history(path))
