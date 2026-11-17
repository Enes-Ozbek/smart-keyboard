"""Smart Keyboard: next-word suggestions from every model of the ladder, side by side.

    python app.py                     # open http://127.0.0.1:7860
    python app.py --share             # public link (e.g. from Google Colab)
    python app.py --models-repo USER/NAME   # weights from another Hugging Face repo

The keyboard itself runs the INT8-quantized GPT-2 (R5): its three suggestions are
the big buttons under the text box.  Below, every model of the ladder shows its
top-3 next words side by side with its response time; clicking any word inserts it.
"""
from __future__ import annotations

import argparse
import html
import inspect
import time

import gradio as gr

from keyboard.config import Config
from keyboard.hub import ensure_artifacts
from keyboard.models import load_models
from keyboard.predict import predict_next_words
from keyboard.text import split_partial

KEYBOARD_MODEL = "gpt2-int8"       # the quantized Transformer: the keyboard's model
ORDER = ["gpt2-int8", "gpt2-fp32", "ffnn", "ngram-kn", "ngram-addone"]
TITLES = {
    "gpt2-int8": ("GPT-2 small", "INT8 · keyboard model"),
    "gpt2-fp32": ("GPT-2 small", "FP32"),
    "ffnn": ("Feedforward NN", "FP32"),
    "ngram-kn": ("4-gram Kneser-Ney", "counts"),
    "ngram-addone": ("4-gram add-one", "counts"),
}
EXAMPLES = [
    "the history of the city ",
    "during the second world war, the ",
    "the album was released in ",
    "he was born in a small vill",
]

CSS = """
.kb-wrap {max-width: 1280px; margin: 0 auto;}
.kb-header h1 {font-size: 2.1rem; margin: 0 0 4px 0;}
.kb-header p {margin: 0; opacity: .8; font-size: 1.05rem;}
.kb-card {border: 1px solid var(--border-color-primary); border-radius: 16px; padding: 18px;
          background: var(--block-background-fill);}
.kb-input textarea {font-size: 1.25rem !important; line-height: 1.5 !important;}
.kb-chips {gap: 12px;}
.kb-chips button {font-size: 1.25rem !important; min-height: 56px; border-radius: 999px !important;}
.kb-meta {font-size: .95rem; opacity: .9; margin-top: 2px;}
.kb-meta b {font-variant-numeric: tabular-nums;}
.kb-section h3 {margin: 18px 0 4px 0;}
.kb-model {border: 1px solid var(--border-color-primary); border-radius: 14px; padding: 12px;
           gap: 8px; background: var(--block-background-fill);}
.kb-model.kb-main {border: 2px solid var(--color-accent);}
.kb-model button {border-radius: 999px !important; flex: none !important; min-height: 38px;}
.kb-model {justify-content: flex-start !important;}
.kb-model > * {flex-grow: 0 !important;}
.kb-info {margin-top: auto !important;}
.kb-name {font-weight: 600; font-size: 1.05rem; display: flex; flex-direction: column;
          align-items: flex-start; gap: 4px;}
.kb-badge {font-size: .8rem; font-weight: 500; padding: 1px 8px; border-radius: 999px;
           border: 1px solid var(--border-color-primary); opacity: .85;}
.kb-track {height: 6px; border-radius: 3px; background: var(--border-color-primary); margin-top: 6px;}
.kb-bar {height: 6px; border-radius: 3px; background: var(--color-accent);}
.kb-foot {opacity: .7; font-size: .9rem;}
"""


def insert_word(text: str, word: str) -> str:
    """Replace the word being typed (if any) with the clicked suggestion."""
    if not word:
        return text
    context, _ = split_partial(text)
    if context and not context[-1].isspace():
        context += " "
    return context + word + " "


def _theme():
    return gr.themes.Soft(primary_hue="orange", secondary_hue="blue", neutral_hue="slate",
                          font=[gr.themes.GoogleFont("IBM Plex Sans"), "Arial", "sans-serif"])


def _header(key: str) -> str:
    name, badge = TITLES.get(key, (key, ""))
    return f'<div class="kb-name">{html.escape(name)}<span class="kb-badge">{html.escape(badge)}</span></div>'


def _meta(ms: float, pred: list[tuple[str, float]], max_ms: float) -> str:
    probs = " · ".join(f"{html.escape(w)} {p:.1%}" for w, p in pred) or "no suggestion"
    width = max(2.0, 100 * ms / max_ms) if max_ms > 0 else 2.0
    return (f'<div class="kb-meta"><b>{ms:.0f} ms</b> · {probs}</div>'
            f'<div class="kb-track"><div class="kb-bar" style="width:{width:.1f}%"></div></div>')


def build(cfg: Config, keys: list[str], **blocks_kwargs) -> gr.Blocks:
    models = load_models(cfg, keys)
    main_key = KEYBOARD_MODEL if KEYBOARD_MODEL in models else next(iter(models))
    k = cfg.suggestions

    def suggest(text: str):
        text = text or ""
        preds, times = {}, {}
        for key, lm in models.items():
            t0 = time.perf_counter()
            preds[key] = predict_next_words(lm, text, k, cfg.beam_size, cfg.max_word_pieces)
            times[key] = (time.perf_counter() - t0) * 1000
        max_ms = max(times.values())

        def buttons(pred):
            return [gr.update(value=pred[i][0], visible=True) if i < len(pred)
                    else gr.update(value="", visible=False) for i in range(k)]

        _, partial = split_partial(text)
        doing = f"completing “{html.escape(partial)}…”" if partial else "next word"
        main = preds[main_key]
        probs = " · ".join(f"{html.escape(w)} {p:.1%}" for w, p in main) or "no suggestion"
        updates = buttons(main)
        updates.append(f'<div class="kb-meta">{TITLES[main_key][0]} '
                       f'{TITLES[main_key][1].split(" ·")[0]} on the CPU · {doing} · '
                       f'<b>{times[main_key]:.0f} ms</b> · {probs}</div>')
        for key in models:
            updates += buttons(preds[key])
            updates.append(_meta(times[key], preds[key], max_ms))
        return updates

    with gr.Blocks(title="Smart Keyboard", **blocks_kwargs) as demo:
        with gr.Column(elem_classes="kb-wrap"):
            gr.HTML('<div class="kb-header"><h1>Smart Keyboard</h1><p>Type English text; the keyboard '
                    'suggests the next three words. It runs GPT-2 small, fine-tuned on WikiText-2 '
                    'and quantized to INT8, on the CPU.</p></div>')
            with gr.Column(elem_classes="kb-card"):
                box = gr.Textbox(show_label=False, lines=3, autofocus=True,
                                 placeholder="Start typing, e.g. “the history of the city”",
                                 elem_classes="kb-input")
                main_buttons, outputs = [], []
                with gr.Row(elem_classes="kb-chips"):
                    for _ in range(k):
                        b = gr.Button("", variant="primary", size="lg", visible=False, min_width=60)
                        main_buttons.append(b)
                        outputs.append(b)
                main_info = gr.HTML("")
                outputs.append(main_info)
            gr.Examples(EXAMPLES, inputs=box, label="Try one of these")
            gr.HTML('<div class="kb-section"><h3>Compare the model ladder</h3>'
                    '<p class="kb-foot">Every model sees the same text. The bar shows its response '
                    'time on this machine, relative to the slowest model.</p></div>')
            model_buttons = []
            with gr.Row(equal_height=True):
                for key in models:
                    classes = ["kb-model", "kb-main"] if key == main_key else ["kb-model"]
                    with gr.Column(min_width=200, elem_classes=classes):
                        gr.HTML(_header(key))
                        for _ in range(k):
                            b = gr.Button("", size="sm", visible=False,
                                          variant="primary" if key == main_key else "secondary")
                            model_buttons.append(b)
                            outputs.append(b)
                        info = gr.HTML("", elem_classes="kb-info")
                        outputs.append(info)
            gr.HTML('<p class="kb-foot">Weights: Hugging Face Hub '
                    f'({html.escape(cfg.models_repo)}). Results on the WikiText-2 test split: '
                    'results/results.md in the repository.</p>')

        # every change of the text (typing, a clicked word, an example) refreshes the suggestions
        box.change(suggest, box, outputs, trigger_mode="always_last", show_progress="hidden")
        for b in main_buttons + model_buttons:
            b.click(insert_word, [box, b], box, show_progress="hidden")
        demo.load(suggest, box, outputs, show_progress="hidden")
    return demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="create a public Gradio link")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--models", nargs="+", default=None, help=f"subset of {ORDER}")
    parser.add_argument("--models-repo", default=None, help="Hugging Face repo with the weights")
    parser.add_argument("--artifacts-dir", default=None)
    args = parser.parse_args()

    cfg = Config.load(args.artifacts_dir, models_repo=args.models_repo)
    ensure_artifacts(cfg)
    keys = args.models or ORDER
    # Gradio 6 takes the theme and CSS in launch(); older versions in Blocks()
    style = {"theme": _theme(), "css": CSS}
    new_api = "css" in inspect.signature(gr.Blocks.launch).parameters
    demo = build(cfg, keys, **({} if new_api else style))
    demo.queue().launch(share=args.share, server_port=args.port, **(style if new_api else {}))


if __name__ == "__main__":
    main()
