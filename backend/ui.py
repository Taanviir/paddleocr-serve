import os

import gradio as gr

from ocr import run_ocr_on_document


def _extract(file_path: str | None, languages_str: str) -> tuple:
    if file_path is None:
        raise gr.Error("Please upload a file first.")

    languages = [lang.strip() for lang in languages_str.split(",") if lang.strip()]

    with open(file_path, "rb") as f:
        content = f.read()

    result = run_ocr_on_document(
        filename=os.path.basename(file_path),
        content=content,
        languages=languages,
    )

    if result["status"] == "failed":
        raise gr.Error(result.get("error_message") or "OCR produced no results.")

    stats = (
        f"**{result['page_count']}** pages · "
        f"**{result['token_count']}** tokens · "
        f"**{result['elapsed_ms']} ms** · "
        f"device: `{result['device']}` · "
        f"languages: `{', '.join(result['languages_used'])}`"
    )

    tokens_rows = [
        [t["page"] + 1, t["text"], round(t["score"] * 100, 1), t["engine"]]
        for t in result.get("tokens", [])
    ]

    return stats, result.get("raw_text", ""), tokens_rows


with gr.Blocks(title="PaddleOCR") as demo:
    gr.Markdown("## PaddleOCR\nExtract text from PDFs and images.")

    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(
                label="File",
                file_types=[".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tiff", ".bmp"],
                type="filepath",
            )
            langs_input = gr.Textbox(label="Languages", value="en, ar", placeholder="defaults to en, ar")
            submit_btn = gr.Button("Extract", variant="primary")

        with gr.Column(scale=2):
            stats_out = gr.Markdown()
            text_out = gr.Textbox(label="Extracted text", lines=16, buttons=["copy"], interactive=False)
            tokens_out = gr.Dataframe(
                label="Tokens",
                headers=["Page", "Text", "Score %", "Engine"],
                interactive=False,
                wrap=True,
            )

    submit_btn.click(
        fn=_extract,
        inputs=[file_input, langs_input],
        outputs=[stats_out, text_out, tokens_out],
    )

demo.queue()
